# 조각 3 허리 IMU 판정(agent/ble_imu_link.py)의 테스트. 보드 없이 가짜 패킷(20 Hz)으로 본다.
# 기준 자세는 "허리에 세워 찬 보드"(중력이 -Y 방향)로 잡는다. 누우면 중력이 Z 방향으로 바뀐다.
import struct

import pytest

from agent import ble_imu_link as m
from agent.ble_imu_link import ImuState, angle_deg, decode_imu, replay_csv

DT = 0.05                       # 20 Hz (ble_imu.ino 기본 주기)
STAND = (0.0, -1.0, 0.0)        # 선 자세: 허리 벨트에 세워 찬 보드
LIE = (0.0, 0.0, 1.0)           # 누운 자세: 기준에서 90°
STILL = (0.0, 0.0, 0.0)


class Feeder:
    """seq와 시간을 이어 가며 같은 값을 n개 넣는다."""

    def __init__(self, state: ImuState):
        self.s, self.seq, self.t = state, 0, 0.0

    def push(self, accel, gyro=STILL, n=1):
        for _ in range(n):
            self.s.feed(self.seq % 65536, accel, gyro, self.t)
            self.seq += 1
            self.t += DT
        return self.s.snapshot(self.t - DT)

    def secs(self, accel, s, gyro=STILL):
        return self.push(accel, gyro, round(s / DT))


@pytest.fixture
def f():
    return Feeder(ImuState(upright=STAND))


def test_decode_matches_board_scaling():
    pkt = struct.pack("<H9h", 7, 1000, -250, 2500, 1905, 0, -10, 320, 0, -5)
    seq, a, g, mag = decode_imu(pkt)
    assert seq == 7 and a == (1.0, -0.25, 2.5) and g == (190.5, 0.0, -1.0) and mag == (32.0, 0.0, -0.5)


def test_angle_deg():
    assert angle_deg(STAND, LIE) == pytest.approx(90)
    assert angle_deg(STAND, STAND) == pytest.approx(0)
    assert angle_deg((0, 0, 0), LIE) == 0.0


def test_standing_still_is_quiet(f):
    snap = f.secs(STAND, 3)
    assert snap == {"impact": False, "imu_lying": False, "ack": False,
                    "wearable_ok": True, "rate_hz": 20.0, "lost": 0}


def test_fall_impact_still_true_when_lying_confirms(f):
    """impact 유지 시간 > 누움 확정 시간: 누움이 확정되는 순간 impact가 남아 있어야 fall_offscreen이 맞는다."""
    f.secs(STAND, 1)
    snap = f.push((0.0, -2.0, 2.5))                  # 쿵: |a| ≈ 3.2 g
    assert snap["impact"] and not snap["imu_lying"]  # 직후에는 아직 누움 미확정
    snap = f.secs(LIE, m.LYING_CONFIRM_S - 0.5)
    assert snap["impact"] and not snap["imu_lying"]
    snap = f.secs(LIE, 0.6)
    assert snap["impact"] and snap["imu_lying"]      # 둘이 동시에 true인 구간이 있다
    snap = f.secs(LIE, m.IMPACT_HOLD_S)
    assert not snap["impact"] and snap["imu_lying"]  # 충격 표시는 끝나도 누움은 유지


def test_impact_without_lying_is_not_lying(f):
    """털썩 앉기·부딪힘: 충격만 있고 눕지 않음 → normal로 갈 장면"""
    f.secs(STAND, 1)
    f.push((0.0, -3.0, 0.0))
    snap = f.secs(STAND, 3)
    assert snap["impact"] and not snap["imu_lying"]
    snap = f.secs(STAND, m.IMPACT_HOLD_S)
    assert not snap["impact"]


def test_slow_lie_down_has_no_impact(f):
    """천천히 눕기(쉬는 중): 누움만 true"""
    f.secs(STAND, 1)
    snap = f.secs(LIE, 3)
    assert snap["imu_lying"] and not snap["impact"] and not snap["ack"]


def test_short_tilt_is_not_lying(f):
    """허리 숙이기처럼 확정 시간보다 짧게 기울면 누움이 아님"""
    f.secs(STAND, 1)
    f.secs(LIE, m.LYING_CONFIRM_S - 0.5)
    snap = f.secs(STAND, 1)
    assert not snap["imu_lying"]


def test_lying_hysteresis(f):
    f.secs(LIE, 3)
    half = (0.0, -0.64, 0.77)                        # 기준에서 약 50°: 켜짐 60°와 꺼짐 40° 사이
    assert f.secs(half, 1)["imu_lying"]
    assert not f.secs(STAND, 0.1)["imu_lying"]


def test_ack_ignores_fall_rotation_and_needs_two_shakes(f):
    f.secs(STAND, 1)
    f.push((0.0, -2.0, 2.5), gyro=(400.0, 0.0, 0.0))  # 넘어지는 회전 자체
    f.push(LIE, gyro=(300.0, 0.0, 0.0))
    snap = f.secs(LIE, m.ACK_IGNORE_S)
    assert not snap["ack"]                           # 무시 구간의 회전은 응답이 아님
    f.push(LIE, gyro=(250.0, 0.0, 0.0), n=3)         # 흔들기 1번
    assert not f.secs(LIE, 0.3)["ack"]
    f.push(LIE, gyro=(0.0, 250.0, 0.0), n=3)         # 흔들기 2번
    assert f.push(LIE)["ack"]


def test_shake_without_impact_is_not_ack(f):
    for _ in range(3):
        f.push(STAND, gyro=(300.0, 0.0, 0.0), n=3)
        f.secs(STAND, 0.3)
    assert not f.push(STAND)["ack"]


def test_new_impact_resets_ack(f):
    f.push((0.0, -3.0, 0.0))
    f.secs(STAND, m.ACK_IGNORE_S)
    for _ in range(2):
        f.push(STAND, gyro=(300.0, 0.0, 0.0), n=3)
        f.secs(STAND, 0.3)
    assert f.push(STAND)["ack"]
    f.secs(STAND, m.IMPACT_HOLD_S + 0.5)
    assert not f.push((0.0, -3.0, 0.0))["ack"]       # 다음 낙상은 다시 응답을 받아야 함


def test_wearable_timeout_clears_sensor_fields(f):
    f.secs(STAND, 1)
    f.push((0.0, -2.0, 2.5))
    f.secs(LIE, 3)
    snap = f.s.snapshot(f.t + m.WEARABLE_TIMEOUT_S + 0.1)
    assert snap["wearable_ok"] is False
    assert not (snap["impact"] or snap["imu_lying"] or snap["ack"])
    assert snap["rate_hz"] == 0.0


def test_lost_counts_gaps_and_wraps():
    s = ImuState()
    for seq in (65533, 65534, 1, 2, 5):               # 65535·0 빠짐(2개), 3·4 빠짐(2개)
        s.feed(seq, STAND, STILL, 0.0)
    assert s.snapshot(0.0)["lost"] == 4


def test_calibrate_uses_mean_of_standing():
    s = ImuState()
    s.calibrate([(0.0, -0.98, 0.1), (0.0, -1.02, -0.1)])
    assert s.upright == pytest.approx((0.0, -1.0, 0.0))


def test_replay_csv(tmp_path):
    rows = ["t,seq,ax,ay,az,gx,gy,gz,mx,my,mz"]
    t = 0.0
    for i in range(40):                               # 2초 선 자세 (기준 자세용)
        rows.append(f"{t:.2f},{i},0,-1,0,0,0,0,0,0,0"); t += DT
    rows.append(f"{t:.2f},40,0,-2,2.5,0,0,0,0,0,0"); t += DT
    for i in range(41, 101):                          # 3초 누움
        rows.append(f"{t:.2f},{i},0,0,1,0,0,0,0,0,0"); t += DT
    p = tmp_path / "imu.csv"
    p.write_text("\n".join(rows) + "\n")
    snaps = [s for _, s in replay_csv(str(p), calib_s=2.0)]
    assert not snaps[30]["impact"]
    assert snaps[40]["impact"] and not snaps[40]["imu_lying"]
    assert snaps[-1]["impact"] and snaps[-1]["imu_lying"]


def shake_twice(f, accel=LIE):
    for g in ((250.0, 0.0, 0.0), (0.0, 250.0, 0.0)):
        f.push(accel, gyro=g, n=3)
        f.secs(accel, 0.3)
    return f.push(accel)


def test_ack_survives_disconnect_until_recheck(f):
    """흔들어 응답한 뒤 보드가 끊겨도 ack는 유지 (끊김 = 응답 취소가 아님, 정책·평가셋 ev-fall_acked-04).
    재확인이 오면 흔들 수 없으므로 false → 응답 없음으로 간다."""
    f.secs(STAND, 1)
    f.push((0.0, -2.0, 2.5))
    f.secs(LIE, m.ACK_IGNORE_S)
    assert shake_twice(f)["ack"]
    gone = f.t + m.WEARABLE_TIMEOUT_S + 0.1
    snap = f.s.snapshot(gone)
    assert snap["wearable_ok"] is False and snap["ack"] is True
    assert not (snap["impact"] or snap["imu_lying"])
    f.s.request_ack(gone)
    assert f.s.snapshot(gone)["ack"] is False


def test_recheck_after_ack_needs_new_response(f):
    """흔들어 해제한 뒤 의식을 잃어도 다시 확인하면 ack=false → 응답이 없으면 fall_unresponsive로 갈 수 있다."""
    f.secs(STAND, 1)
    f.push((0.0, -2.0, 2.5))
    f.secs(LIE, m.ACK_IGNORE_S)
    assert shake_twice(f)["ack"]
    f.secs(LIE, 60)                                   # 해제 뒤에도 계속 누워 있음
    f.s.request_ack(f.t)                              # 에이전트가 다시 확인 부저
    assert not f.push(LIE)["ack"]
    assert not f.secs(LIE, 20)["ack"]                 # 흔들지 않음 → 응답 없음
    f.s.request_ack(f.t)
    assert shake_twice(f)["ack"]                      # 다시 흔들면 응답


def test_request_ack_right_after_impact_still_skips_fall_rotation(f):
    f.secs(STAND, 1)
    f.push((0.0, -2.0, 2.5))
    f.s.request_ack(f.t)                              # 충격 직후 바로 확인 부저
    f.push(LIE, gyro=(400.0, 0.0, 0.0), n=3)          # 넘어지는 회전 (무시 구간)
    f.secs(LIE, 0.3)
    f.push(LIE, gyro=(300.0, 0.0, 0.0), n=3)
    assert not f.secs(LIE, 0.3)["ack"]


def test_request_ack_without_impact(f):
    """카메라만 넘어짐을 본 경우(충격 없음)에도 확인 요청 뒤 흔들면 응답"""
    f.secs(LIE, 3)
    f.s.request_ack(f.t)
    assert shake_twice(f)["ack"]


# ---------- BLE 패킷 처리: 기준 자세는 첫 패킷 시각부터 calib_s ----------

# 가속도(g) -> BLE 패킷 바이트 (accel만 채우고 gyro·mag는 0)
def _pkt(seq, accel):
    return struct.pack("<H9h", seq % 65536, *(round(x * 1000) for x in accel), 0, 0, 0, 0, 0, 0)


# 패킷을 DT 간격으로 흘려 보내는 가짜 BLE 링크. t0가 시작 시각(크게 잡으면 늦게 연결된 상황)
class Link:
    def __init__(self, t0, calib_s=2.0):
        self.state = ImuState()
        self.h = m.ImuPacketHandler(self.state, calib_s)
        self.seq, self.t = 0, t0

    def secs(self, accel, s):
        for _ in range(round(s / DT)):
            self.h.handle(_pkt(self.seq, accel), self.t)
            self.seq += 1
            self.t += DT
        return self.state.snapshot(self.t - DT)


def test_late_first_packet_still_gets_calibration_window():
    link = Link(t0=5000.0)                       # 시작 시각이 커도(연결이 늦어도) 창은 첫 패킷부터
    link.secs(STAND, 2.0)
    assert link.secs(STAND, 3.0)["imu_lying"] is False
    assert link.secs(LIE, 3.0)["imu_lying"] is True


def test_packets_after_window_do_not_mix_into_baseline():
    link = Link(t0=5000.0)
    link.secs(STAND, 2.0)
    link.secs(LIE, 3.0)                          # 창이 끝난 뒤의 누운 자세는 기준에 안 섞임
    assert angle_deg(link.state.upright, STAND) == pytest.approx(0, abs=1)


def test_reconnect_does_not_recalibrate():
    link = Link(t0=5000.0)
    link.secs(STAND, 3.0)
    link.t += 60.0                               # 끊겼다 60초 뒤 재연결
    link.secs(LIE, 3.0)
    assert angle_deg(link.state.upright, STAND) == pytest.approx(0, abs=1)
    assert link.state.snapshot(link.t - DT)["imu_lying"] is True


def violent_shake(f, times=2):
    """누운 채 보드를 세게 흔든다: 가속도 3 g 안팎, 기울기도 선 자세 쪽까지 흔들림 (12/11 Jetson 실측 상황)."""
    for _ in range(times):
        f.push((0.0, -2.8, 1.0), gyro=(320.0, 0.0, 0.0))   # 약 3 g, 기준에서 20° (선 자세 쪽)
        f.push((2.0, 1.0, 2.2), gyro=(0.0, 350.0, 0.0))    # 약 3.1 g
        f.push((0.0, -2.8, 1.0), gyro=(300.0, 0.0, 0.0))
        f.secs(LIE, 0.3)
    return f.push(LIE)


def test_violent_shake_while_lying_is_ack_not_new_fall(f):
    """흔들기의 큰 가속도가 새 충격으로 잡혀 흔들기 횟수가 0이 되고, 기울기가 풀려 '일어남'이 되던 문제."""
    f.secs(STAND, 1)
    f.push((0.0, -2.0, 2.5), gyro=(400.0, 0.0, 0.0))     # 넘어짐
    f.secs(LIE, m.IMPACT_HOLD_S + 1)                      # 확인 단계(3초)를 넘겨 누워 있음
    f.s.request_ack(f.t)                                  # 에이전트의 확인 부저
    snap = violent_shake(f)
    assert snap["ack"]
    assert snap["imu_lying"]                              # 흔드는 동안 일어난 것으로 보지 않음


def test_lying_released_after_shaking_stops(f):
    f.secs(LIE, 3)
    violent_shake(f, 1)
    assert f.secs(STAND, m.SHAKE_HOLD_S / 2)["imu_lying"]          # 흔든 직후는 아직 누움 유지
    assert not f.secs(STAND, m.SHAKE_HOLD_S)["imu_lying"]          # 그 뒤 실제로 일어나면 풀림


def test_fall_from_standing_with_rotation_is_still_impact(f):
    f.secs(STAND, 1)
    assert f.push((0.0, -2.0, 2.5), gyro=(400.0, 0.0, 0.0))["impact"]
