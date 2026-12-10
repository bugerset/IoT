"""조각 7: 센서 결합. docs/alarm-policy.md §7 의 전이를 가짜 입력으로 확인하고, 모든 장면을 valid_scene 으로 검사."""
from agent import ble_imu_link as imu_mod
from agent.scene import FAULT_S, Fuser, Scene
from agent.serial_link import FakeArduino
from tools.check_policy import load_all, match_rule, valid_scene

TOOLS, SCHEMA, POLICY = load_all()
ENV = {"light": 800, "is_dark": False, "loud": False}


def cam(posture="standing", people=1, fell=False, conf=0.9, lying_s=0.0):
    return {"people": people, "posture": posture, "fell": fell, "conf": conf, "lying_s": lying_s}


def imu(impact=False, lying=False, ack=False, ok=True):
    return {"impact": impact, "imu_lying": lying, "ack": ack, "wearable_ok": ok}


def step(f, t, c=None, i=None, env=ENV):
    s = f.step(t, c, i, env)
    assert valid_scene(s, SCHEMA, POLICY) == [], (t, s)
    return s


def test_camera_fall_goes_check_siren_then_recovers():
    asks = []
    f = Fuser(asks.append)
    assert step(f, 0, cam(), imu())["fall_state"] == "none"
    s = step(f, 1, cam("lying", fell=True), imu())
    assert (s["fall_state"], s["action"], s["lying_level"]) == ("fallen", "fall", "none")
    assert match_rule(s, POLICY)["id"] == "fall_wait"
    s = step(f, 4, cam("lying"), imu())
    assert match_rule(s, POLICY)["id"] == "fall_check" and asks == [4]   # 확인 단계에서 흔들기 세기 시작
    s = step(f, 11, cam("lying"), imu())
    assert match_rule(s, POLICY)["id"] == "fall_unresponsive" and asks == [4]
    s = step(f, 12, cam("standing"), imu())
    assert (s["fall_state"], s["lying_s"]) == ("recovered", 0.0)
    assert step(f, 12 + POLICY["scene_thresholds"]["recovered_hold_s"], cam(), imu())["fall_state"] == "none"


def test_offscreen_fall_by_imu_and_recovery_by_imu():
    f = Fuser()
    assert step(f, 0, None, imu(impact=True))["fall_state"] == "none"     # 충격만으론 아님
    s = step(f, 2, None, imu(impact=True, lying=True))
    assert (s["fall_state"], s["people"]) == ("fallen", 0)
    assert step(f, 5, None, imu(lying=True))["fall_state"] == "fallen"
    assert step(f, 6, None, imu())["fall_state"] == "recovered"            # (b) IMU 누움 → 해제


def test_fallen_held_when_person_lost_or_ble_drops():
    f = Fuser()
    step(f, 0, cam("lying", fell=True), imu())
    assert step(f, 1, cam("lying"), imu())["fall_state"] == "fallen"      # 진입 직후 imu_lying=false 로는 안 풀림
    assert step(f, 2, None, imu(ok=False))["fall_state"] == "fallen"      # 사람 놓침 + BLE 끊김
    s = step(f, 3, cam("lying"), imu(ok=False))
    assert (s["fall_state"], s["wearable_ok"]) == ("fallen", False)


def test_ack_only_after_check_stage_and_recheck_resets():
    asks = []
    f = Fuser(asks.append)
    step(f, 0, cam("lying", fell=True), imu(impact=True, lying=True))
    assert step(f, 1, cam("lying"), imu(lying=True, ack=True))["ack"] is False   # 확인 단계 전 흔들기
    s = step(f, 3, cam("lying"), imu(lying=True, ack=True))
    assert s["ack"] is False and match_rule(s, POLICY)["id"] == "fall_check"   # 확인을 요청한 tick: 예전 값 버림
    s = step(f, 4, cam("lying"), imu(lying=True, ack=True))
    assert s["ack"] is True and match_rule(s, POLICY)["id"] == "fall_acked"
    assert step(f, 20, cam("lying"), imu(lying=True, ack=True, ok=False))["ack"] is True   # 끊겨도 유지
    f.recheck(63)
    s = step(f, 63, cam("lying"), imu(lying=True, ack=True))
    assert (s["ack"], s["lying_s"], match_rule(s, POLICY)["id"]) == (False, 0.0, "fall_wait")
    step(f, 66, cam("lying"), imu(lying=True))
    assert asks == [3, 66]


def test_dropped_board_is_sensor_fault_after_5s():
    f = Fuser()
    step(f, 0, None, imu(impact=True, lying=True))                        # 보드가 떨어져 충격 + 누움
    s = step(f, 1, cam("standing"), imu(impact=True, lying=True))
    assert s["fall_state"] == "fallen"                                    # 5초 전에는 방문자일 수도 있어 유지
    s = step(f, 1 + FAULT_S, cam("standing"), imu(impact=True, lying=True))
    assert (s["fall_state"], s["wearable_ok"], s["imu_lying"]) == ("recovered", False, False)
    assert step(f, 8, cam("standing"), imu())["wearable_ok"] is True      # 다시 세우면 정상


def test_reentering_person_without_posture_yet_counts_as_unseen():
    f = Fuser()
    step(f, 0, cam("lying", fell=True), imu())
    s = step(f, 5, cam("none"), imu())                                    # 조각 6: people=1, 자세 확정 전
    assert (s["fall_state"], s["people"], s["posture"]) == ("fallen", 0, "none")
    assert step(f, 5.5, cam("standing"), imu())["fall_state"] == "recovered"


def test_lying_back_down_while_recovered_is_not_a_fall():
    f = Fuser()
    step(f, 0, cam("lying", fell=True), imu())
    step(f, 2, cam("sitting"), imu())
    s = step(f, 3, cam("lying", lying_s=0.5), imu())
    assert (s["fall_state"], s["lying_s"]) == ("none", 0.5)


def test_light_loud_and_action_windows():
    f = Fuser()
    w = POLICY["scene_thresholds"]["window_s"]
    s = step(f, 0, cam(), imu(), {"light": 310, "is_dark": True, "loud": True})    # hysteresis 로 아직 어두움
    assert (s["light"], s["is_dark"], s["loud"]) == (299, True, True)
    assert step(f, w, cam(), imu(), {"light": 290, "is_dark": False, "loud": False})["light"] == 300
    assert step(f, w + 0.5, cam(), imu())["loud"] is False
    s = step(f, 10, cam("lying", fell=True), imu())
    assert step(f, 10 + w + 1, cam("lying"), imu())["action"] == "normal"


def test_scene_with_real_imu_state_and_fake_arduino():
    now = [0.0]
    st = imu_mod.ImuState(upright=(0, 0, 1))
    sc = Scene(None, st, FakeArduino(raw_light=600), clock=lambda: now[0])

    def feed(seq, a, g=(0, 0, 0)):
        now[0] = seq * 0.05
        st.feed(seq, a, g, now[0])

    for n in range(20):
        feed(n, (0, 0, 1))
    feed(20, (3, 0, 0))                          # 충격
    for n in range(21, 80):
        feed(n, (1, 0, 0))                       # 누움 (90°) 2초 넘게
    s = sc.scene()
    assert (s["fall_state"], s["impact"], s["imu_lying"]) == ("fallen", True, True)
    for n in range(80, 200):                     # 확인 단계(낙상 3초 뒤) 전 흔들기는 무시, 뒤 두 번만 ack
        feed(n, (1, 0, 0), (300, 0, 0) if n in (100, 160, 161, 180) else (0, 0, 0))
        sc.scene()
    s = sc.scene()
    assert s["ack"] is True and match_rule(s, POLICY)["id"] == "fall_acked"
    assert valid_scene(s, SCHEMA, POLICY) == []
