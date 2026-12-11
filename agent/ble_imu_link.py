"""ble_imu_link.py — 조각 3: 허리 IMU(Nano 33 BLE) → 장면 필드 impact · imu_lying · ack · wearable_ok.

보드는 firmware/ble_imu/ble_imu.ino (15주차 ble_imu.ino + 끊기면 다시 광고): 50 ms마다 20 byte Notify(uint16 seq + int16 x 9).
판정(ImuState)은 BLE와 분리해 두어, 녹화한 CSV나 가짜 패킷으로 보드 없이 테스트한다.

  python -m agent.ble_imu_link --addr AA:BB:CC:DD:EE:FF      # 실물: 0.5초마다 상태 출력
  python -m agent.ble_imu_link --csv imu_1279.csv            # 녹화 재생 (imu_receive.py --csv 형식)

판정 (문턱값은 실측 전 초기값. 조각 3 검증에서 고친다)
  impact     : |a| > IMPACT_G 이면 IMPACT_HOLD_S 동안 true.
               유지 시간 > 누움 확정 시간 — 충격 직후 누움이 확정될 때까지 남아 있어야 fall_offscreen이 맞음
  imu_lying  : 선 자세 기준 중력 방향에서 LYING_ON_DEG 넘게 벗어난 상태가 LYING_CONFIRM_S 이상 → true,
               LYING_OFF_DEG 아래로 돌아오면 false (imu_tilt.py 방식 hysteresis).
               허리에 차면 선 자세에서 보드가 세워져 있으므로 roll/pitch가 아니라 "기준 자세와의 각도"를 쓴다
  ack        : "마지막 확인 요청 뒤의 응답". 확인 요청은 새 충격 또는 request_ack()(에이전트가 확인 부저를
               낼 때마다 부름). 요청 뒤 |g| > ACK_DPS 흔들림이 ACK_SHAKES번 이상 → true.
               충격 후 ACK_IGNORE_S(넘어지는 동작 자체의 회전)는 세지 않는다 (과제 3 흔들림 감지 방식).
               누운 채로 세게 흔들면 가속도가 IMPACT_G를 넘고 기울기도 흔들리므로, 누운 상태의 흔들기는 새 충격으로
               보지 않고, 흔드는 동안과 그 뒤 SHAKE_HOLD_S는 누움을 풀지 않는다 (12/11 Jetson: 흔들어도 부저가 안 꺼짐)
               해제 뒤에도 못 일어나면 에이전트가 다시 확인 → request_ack()로 false가 되어 응답을 다시 받는다
  wearable_ok: 마지막 패킷이 WEARABLE_TIMEOUT_S 이내. false면 impact·imu_lying은 false (스키마 규칙).
               ack는 이미 판정된 값이라 끊겨도 유지한다 (docs/alarm-policy.md, 평가셋 ev-fall_acked-04).
               끊긴 뒤 재확인(request_ack)이 오면 흔들 수 없으므로 false가 된다
"""
from __future__ import annotations

import argparse
import asyncio
import csv
import math
import struct
import time
from collections import deque

# ---- 보드 프로토콜 (15주차 ble_common.py와 같음) ----
UUID_IMU = "15a00002-b1e5-4c0d-8f3a-2026ab1e0000"
IMU_FORMAT = "<H9h"

# ---- 문턱값 (실측 전 초기값) ----
IMPACT_G = 2.5            # BMI270 기본 범위(±4 g)라면 4 g 근처에서 잘림 → 실측으로 확인
IMPACT_HOLD_S = 5.0
LYING_ON_DEG = 60.0
LYING_OFF_DEG = 40.0
LYING_CONFIRM_S = 2.0
ACK_DPS = 190.0           # 과제 3 내 기준값 (100 + N×10, N=9)
ACK_IGNORE_S = 2.0
ACK_SHAKES = 2
SHAKE_HOLD_S = 1.0        # 흔드는 동안과 그 뒤 이 시간은 누움을 풀지 않음 (흔들 때 기울기가 흔들려 '일어남'으로 읽히던 문제)
WEARABLE_TIMEOUT_S = 1.0
UPRIGHT_DEFAULT = (0.0, 0.0, 1.0)   # 기준 자세를 아직 안 쟀을 때 (보드를 평평하게 둔 상태)


def decode_imu(data: bytes) -> tuple[int, tuple, tuple, tuple]:
    """20 byte 패킷 → (seq, accel[g], gyro[dps], mag[uT])"""
    seq, *v = struct.unpack(IMU_FORMAT, data)
    return seq, tuple(x / 1000 for x in v[0:3]), tuple(x / 10 for x in v[3:6]), tuple(x / 10 for x in v[6:9])


def _norm(v) -> float:
    return math.sqrt(sum(x * x for x in v))


def angle_deg(a, b) -> float:
    """두 벡터 사이 각도(°). 길이가 0이면 0°."""
    na, nb = _norm(a), _norm(b)
    if na == 0 or nb == 0:
        return 0.0
    c = sum(x * y for x, y in zip(a, b)) / (na * nb)
    return math.degrees(math.acos(max(-1.0, min(1.0, c))))


class ImuState:
    """패킷을 하나씩 넣으면(feed) 장면 필드를 계산한다(snapshot). 시간 t는 호출하는 쪽이 넘긴다."""

    def __init__(self, upright=UPRIGHT_DEFAULT):
        self.upright = tuple(upright)
        self.last_t: float | None = None
        self.last_seq: int | None = None
        self.lost = 0
        self.times: deque[float] = deque()
        self.impact_t: float | None = None
        self.tilted_since: float | None = None
        self.lying = False
        self.shakes = 0
        self.shaking = False
        self.ack_from: float | None = None     # 이 시각 이후의 흔들림만 응답으로 센다
        self.fast_t: float | None = None       # 마지막으로 빠르게 돈(흔든) 시각

    def calibrate(self, accels) -> None:
        """선 자세로 찬 상태의 가속도 평균을 기준 자세로 삼는다."""
        accels = list(accels)
        if accels:
            self.upright = tuple(sum(a[i] for a in accels) / len(accels) for i in range(3))

    def feed(self, seq: int, accel, gyro, t: float) -> None:
        if self.last_seq is not None:
            self.lost += (seq - self.last_seq - 1) % 65536     # uint16 wrap 포함
        self.last_seq, self.last_t = seq, t
        self.times.append(t)
        while self.times and t - self.times[0] > 1.0:
            self.times.popleft()

        fast = _norm(gyro) > ACK_DPS
        if fast:
            self.fast_t = t
        # 누운 채로 흔들면 가속도도 IMPACT_G를 넘는다. 이것을 새 낙상 충격으로 보면 흔들기 횟수가 0으로 돌아가
        # 응답이 세지지 않으므로(12/11 Jetson 실측), 누운 상태에서 빠르게 돌며 생긴 큰 가속도는 충격으로 보지 않는다.
        # 서 있다가 넘어지는 충격은 아직 누움이 아니므로 그대로 충격이다.
        if _norm(accel) > IMPACT_G and not (fast and self.lying):
            if self.impact_t is None or t - self.impact_t > IMPACT_HOLD_S:
                self.shakes = 0                                # 새 충격 = 새 확인 요청
                self.ack_from = t + ACK_IGNORE_S
            self.impact_t = t

        tilt = angle_deg(accel, self.upright)
        shaken = self.fast_t is not None and t - self.fast_t < SHAKE_HOLD_S
        if self.lying:
            if tilt < LYING_OFF_DEG and not shaken:
                self.lying, self.tilted_since = False, None
        elif tilt > LYING_ON_DEG:
            if self.tilted_since is None:
                self.tilted_since = t
            if t - self.tilted_since >= LYING_CONFIRM_S:
                self.lying = True
        else:
            self.tilted_since = None

        if fast and not self.shaking and self.ack_from is not None and t >= self.ack_from:
            self.shakes += 1                                   # 기준을 새로 넘은 순간만 1회
        self.shaking = fast

    def request_ack(self, t: float) -> None:
        """확인 부저를 낼 때 부른다: 지금까지의 응답을 지우고 이 뒤의 흔들림만 센다.
        충격 직후라면 넘어지는 회전 구간(ACK_IGNORE_S)이 끝난 뒤부터 센다."""
        self.shakes = 0
        recent = self.impact_t is not None and t - self.impact_t < ACK_IGNORE_S
        self.ack_from = self.impact_t + ACK_IGNORE_S if recent else t

    def _rate(self) -> float:
        """최근 1초 안 패킷 간격으로 잰 수신율 [Hz]"""
        span = self.times[-1] - self.times[0] if len(self.times) > 1 else 0.0
        return round((len(self.times) - 1) / span, 1) if span > 0 else 0.0

    def snapshot(self, t: float) -> dict:
        ok = self.last_t is not None and t - self.last_t <= WEARABLE_TIMEOUT_S
        impact = self.impact_t is not None and t - self.impact_t <= IMPACT_HOLD_S
        return {
            "impact": ok and impact,
            "imu_lying": ok and self.lying,
            "ack": self.shakes >= ACK_SHAKES,             # 끊겨도 유지 (정책)
            "wearable_ok": ok,
            "rate_hz": self._rate() if ok else 0.0,
            "lost": self.lost,
        }


def replay_csv(path: str, calib_s: float = 0.0):
    """imu_receive.py --csv 파일을 재생한다. 처음 calib_s초로 기준 자세를 잡고 (t, snapshot)을 돌려준다."""
    state = ImuState()
    with open(path, newline="") as f:
        rows = list(csv.DictReader(f))
    t0 = float(rows[0]["t"]) if rows else 0.0
    state.calibrate(tuple(float(r[k]) for k in ("ax", "ay", "az"))
                    for r in rows if float(r["t"]) - t0 < calib_s)
    for row in rows:
        t = float(row["t"])
        state.feed(int(row["seq"]),
                   tuple(float(row[k]) for k in ("ax", "ay", "az")),
                   tuple(float(row[k]) for k in ("gx", "gy", "gz")), t)
        yield t, state.snapshot(t)


class ImuPacketHandler:
    """BLE 패킷 한 개 처리: decode → 기준 자세 모으기·확정 → state.feed.
    기준 창은 처음 받은 패킷 시각부터 calib_s. 한 번 확정하면 재연결해도 다시 잡지 않는다."""

    def __init__(self, state: ImuState, calib_s: float):
        self.state, self.calib_s = state, calib_s
        self.first_t: float | None = None
        self.calib: list = []
        self.calibrated = False

    def handle(self, data: bytes, now: float) -> None:
        seq, accel, gyro, _ = decode_imu(data)
        if not self.calibrated:
            if self.first_t is None:
                # 창의 시작을 프로그램 시작이 아니라 첫 패킷 시각으로 잡는다
                # (연결이 calib_s보다 늦으면 창이 이미 지나 있어 기준을 영영 못 잡던 문제)
                self.first_t = now
            if now - self.first_t < self.calib_s:
                self.calib.append(accel)             # 창 안: 바로 선 자세 샘플 모으기
            else:
                # 창이 끝난 첫 패킷에서 한 번만 확정. 이후엔 calibrated라 다시 안 들어옴
                # (재연결·늦게 온 패킷의 누운 자세가 기준에 섞이지 않게)
                self.state.calibrate(self.calib)
                self.calibrated = True
                print(f"[imu] 기준 자세 {tuple(round(x, 2) for x in self.state.upright)}")
        self.state.feed(seq, accel, gyro, now)


async def run(addr: str | None, name: str | None, calib_s: float,
              state: ImuState | None = None, verbose: bool = True) -> None:
    """실물 보드: 주소(없으면 이름)로만 연결, 끊기면 백오프로 재연결. verbose면 0.5초마다 상태 출력.
    state를 넘기면 그 ImuState에 넣는다 (에이전트 실행 모드가 같은 객체로 장면을 만듦)."""
    from bleak import BleakClient, BleakScanner      # 테스트·CSV 재생에는 bleak가 필요 없게

    state, backoff = state or ImuState(), 1.0
    handler = ImuPacketHandler(state, calib_s)

    def on_notify(_sender, data):
        handler.handle(bytes(data), time.monotonic())

    while True:
        try:
            # 스캔도 try 안에: 블루투스 꺼짐·권한 오류로 스캔이 예외를 던져도 스레드가 죽지 않고 백오프로 재시도
            device = (await BleakScanner.find_device_by_address(addr, timeout=10.0) if addr
                      else await BleakScanner.find_device_by_name(name, timeout=10.0))
            if device is None:
                print(f"[ble] 못 찾음, {backoff:.0f}초 뒤 다시")
                if verbose:
                    print(state.snapshot(time.monotonic()))
                await asyncio.sleep(backoff)
                backoff = min(backoff * 2, 16.0)
                continue
            async with BleakClient(device) as client:
                await client.start_notify(UUID_IMU, on_notify)
                print(f"[ble] 연결됨 {device.address}. 처음 {calib_s:.0f}초는 바로 선 자세로")
                backoff = 1.0
                while client.is_connected:
                    await asyncio.sleep(0.5)
                    if verbose:
                        print(state.snapshot(time.monotonic()))
        except Exception as e:                      # 스캔 오류·연결 실패·끊김 → 백오프 뒤 재시도
            print(f"[ble] 끊김: {e}")
            await asyncio.sleep(backoff)
            backoff = min(backoff * 2, 16.0)


def start_thread(addr: str | None, name: str | None, calib_s: float, state: ImuState) -> None:
    """BLE 수신을 데몬 스레드에서 돌린다. 시각은 time.monotonic (Scene 기본 시계와 같아야 함)."""
    import threading
    threading.Thread(target=lambda: asyncio.run(run(addr, name, calib_s, state, verbose=False)),
                     daemon=True, name="ble-imu").start()


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--addr", help="보드 주소 (시연에서는 주소로만 연결)")
    p.add_argument("--name", help="장치 이름 (예: N33-1279)")
    p.add_argument("--csv", help="녹화 파일 재생 (imu_receive.py --csv 형식)")
    p.add_argument("--calib", type=float, default=2.0, help="시작 후 기준 자세를 재는 시간 [s]")
    a = p.parse_args()
    if a.csv:
        last = None
        for t, snap in replay_csv(a.csv, a.calib):
            key = (snap["impact"], snap["imu_lying"], snap["ack"])
            if key != last:                        # 바뀐 순간만 출력
                print(f"{t:8.2f}s {snap}")
                last = key
    elif a.addr or a.name:
        asyncio.run(run(a.addr, a.name, a.calib))
    else:
        p.error("--addr, --name, --csv 중 하나를 지정한다")


if __name__ == "__main__":
    main()
