"""scene.py — 조각 7: 카메라(6) + 허리 IMU(3) + Arduino(2) → get_scene 장면 하나.

규칙은 docs/alarm-policy.md §7 그대로. 시간 t는 부르는 쪽이 넘겨서(step) 보드 없이 테스트한다.
Scene(camera, imu, arduino).scene() / recheck() 는 에이전트(조각 12)가 부르는 모양.

입력
  camera.read() -> {"people", "posture", "fell", "conf", "lying_s"}   (조각 6. 없으면 None → 사람 0)
      fell : 지난 read 뒤 "급히 넘어진 뒤 누움"을 봤는지 (serial_link의 loud처럼 읽을 때까지 유지)
  imu        : ble_imu_link.ImuState (snapshot(t), request_ack(t))       (없으면 끊김으로 봄)
  arduino.read() -> {"light", "is_dark", "loud"}                         (조각 2)
"""
from __future__ import annotations

import time
from pathlib import Path

from tools.check_policy import load_all

_, _, POLICY = load_all(Path(__file__).resolve().parent.parent)
T = POLICY["scene_thresholds"]
FAULT_S = 5.0          # 카메라 standing + imu_lying 가 이만큼 이어지면 센서 이상 (§7)
NO_CAMERA = {"people": 0, "posture": "none", "fell": False, "conf": 0.0, "lying_s": 0.0}
NO_IMU = {"impact": False, "imu_lying": False, "ack": False, "wearable_ok": False}


def lying_level(s: float) -> str:
    return "long" if s >= T["lying_long_s"] else "short" if s >= T["lying_short_s"] else "none"


class Fuser:
    """한 사람(착용자) 상태. ponytail: 여러 사람 추적은 안 함 — 조각 6이 사람별 결과를 주면 사람마다 Fuser + pick_scene."""

    def __init__(self, request_ack=lambda t: None):
        self.request_ack = request_ack   # 확인 단계(short)에 들어설 때 IMU 흔들기 세기를 새로 시작
        self.state = "none"
        self.fallen_at = self.recovered_at = None
        self.armed = False               # 이번 확인 단계에서 request_ack 를 불렀는지 → 그 뒤 흔들기만 ack
        self.imu_lay_seen = False        # 이번 낙상 중 imu_lying 이 true 였던 적
        self.fault_since = None
        self.fault = False
        self.fell_t = self.loud_t = None
        self.action, self.action_t = "normal", 0.0

    def recheck(self, t: float) -> None:
        """ack 뒤 60초가 지나도 fallen: ack·누운 시간을 되돌려 확인 단계를 다시 거친다."""
        if self.state == "fallen":
            self.fallen_at, self.armed = t, False

    def step(self, t: float, cam: dict | None, imu: dict | None, env: dict) -> dict:
        cam, imu = cam or NO_CAMERA, imu or NO_IMU
        # 다시 화면에 들어온 직후 감지기는 자세를 몇 프레임(POSTURE_FRAMES) 확정하지 않아 posture=none 이다.
        # 그동안은 아직 못 본 것으로 친다 (fallen 인데 사람만 보이고 자세가 없는 모순 장면 방지)
        people = cam["people"] if cam["posture"] != "none" else 0
        posture = cam["posture"] if people else "none"

        # 센서 이상: 카메라엔 서 있는데 IMU 는 계속 누움 → 보드를 떨어뜨린 것으로 봄. 다시 세우면 풀림
        if posture == "standing" and imu["imu_lying"]:
            self.fault_since = t if self.fault_since is None else self.fault_since
            self.fault = self.fault or t - self.fault_since >= FAULT_S
        else:
            self.fault_since = None
            if not imu["imu_lying"]:
                self.fault = False
        ok = imu["wearable_ok"] and not self.fault
        impact, imu_lying = ok and imu["impact"], ok and imu["imu_lying"]

        if cam["fell"]:
            self.fell_t = t
        if env["loud"]:
            self.loud_t = t

        # fall_state 전이 (§7)
        if self.state != "fallen" and (cam["fell"] or (impact and imu_lying)):
            self.state, self.fallen_at, self.armed, self.imu_lay_seen = "fallen", t, False, False
        elif self.state == "fallen":
            self.imu_lay_seen |= imu_lying
            seen_up = posture in ("standing", "sitting") and not imu_lying
            imu_up = ok and self.imu_lay_seen and not imu_lying and posture != "lying"
            if seen_up or imu_up:
                self.state, self.recovered_at = "recovered", t
        if self.state == "recovered" and (
            t - self.recovered_at >= T["recovered_hold_s"]
            or not (posture in ("standing", "sitting") or (people == 0 and not imu_lying))
        ):
            self.state = "none"          # 유지 시간이 지났거나 다시 누움(낙상 아님) → 평소로

        if self.state == "fallen":
            lying_s = t - self.fallen_at
        else:
            lying_s = cam["lying_s"] if posture == "lying" else 0.0
        lying_s = round(lying_s, 1)
        level = lying_level(lying_s)
        just_armed = False
        if self.state == "fallen" and level != "none" and not self.armed:
            self.request_ack(t)
            self.armed = just_armed = True
        # imu 는 request_ack 전에 읽은 값이라 예전 흔들기가 남아 있음 → 확인을 요청한 그 tick 의 ack 는 버림
        ack = self.state == "fallen" and level != "none" and self.armed and not just_armed and imu["ack"]

        action = "fall" if self.fell_t is not None and t - self.fell_t <= T["window_s"] and people else "normal"
        if action != self.action:
            self.action, self.action_t = action, t
        conf = round(cam["conf"], 3) if people else 0.0

        # light 는 보고용. Arduino 쪽 is_dark 는 hysteresis 라 경계 근처에서 light 와 어긋날 수 있어
        # 스키마 규칙(is_dark == light < dark_below)에 맞게 경계값으로 붙인다 (차이는 DARK_MARGIN 이내)
        light, dark = env["light"], env["is_dark"]
        light = min(light, T["dark_below"] - 1) if dark else max(light, T["dark_below"])

        return {
            "people": people, "action": action, "conf": conf, "confident": conf >= T["confident_conf"],
            "duration_s": round(t - self.action_t, 1), "posture": posture,
            "lying_s": lying_s, "lying_level": level,
            "fall_state": self.state, "light": light, "is_dark": dark,
            "loud": self.loud_t is not None and t - self.loud_t <= T["window_s"],
            "impact": impact, "imu_lying": imu_lying, "wearable_ok": ok, "ack": ack,
        }


class Scene:
    """에이전트가 부르는 get_scene 공급원. 부를 때마다 세 장치를 읽어 한 장면을 만든다."""

    def __init__(self, camera=None, imu=None, arduino=None, clock=time.monotonic):
        self.camera, self.imu, self.arduino, self.clock = camera, imu, arduino, clock
        self.fuser = Fuser(imu.request_ack if imu else (lambda t: None))
        self.last: dict | None = None     # 시연 화면(web.py)이 읽는 마지막 장면

    def scene(self) -> dict:
        t = self.clock()
        cam = self.camera.read() if self.camera else None
        imu = self.imu.snapshot(t) if self.imu else None
        env = self.arduino.read() if self.arduino else {"light": 800, "is_dark": False, "loud": False}
        self.last = self.fuser.step(t, cam, imu, env)
        return self.last

    def recheck(self) -> None:
        self.fuser.recheck(self.clock())
