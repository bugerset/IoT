"""main.py — 조각 12: 에이전트 루프 (Perceive → Plan → Act → 보고).

  python -m agent.main --scenes demo.jsonl --fake-arduino          # 장면 JSON 한 줄씩 재생 (카메라·센서 결합 전)
  python -m agent.main --say "경보 꺼줘" --fake-arduino            # 명령 하나
  python -m agent.main --live          # 시연: fallcare.json 의 Nano 이름·팀·브로커·카메라·web 기본값으로 전부
      다른 값은 옵션으로 덮어씀. 장치를 빼려면 빈 값: --camera "" --imu-name "" --mqtt-host ""
      --web: 브라우저 시연 화면 http://<jetson>:8000 (카메라·상태·알림·명령 입력)
      --port 를 빼면 Arduino 포트를 자동으로 찾는다. 실행 중 키보드로 친 줄과 보호자 폰(MQTT ask)의 말은 명령으로 처리한다
  (--url 기본 http://localhost:8080 = llama-server)

흐름 (docs/alarm-policy.md 3·4절)
  tick(): 장면을 읽어 match_rule → 규칙 id가 바뀌면 이벤트 후보 → 걸린 경보(latch)를 보고 LLM을 부를지 정함
  handle_event(): [이벤트] 이상 감지 + get_scene 결과를 주고 LLM이 notify → set_led → sound_buzzer를 하나씩 부름
  handle_command(): 사용자·보호자 말 하나를 처리

안전장치: LLM 호출은 validate.py 검사를 통과해야만 실행한다.
  이벤트에서 막히거나, LLM이 중간에 멈추거나, 서버가 죽으면 → 남은 호출을 정책(match_rule)대로 코드가 실행한다.
  즉 경보 동작은 항상 정책과 같고, LLM은 사유 고르기와 보고 문장을 맡는다.
  명령에서 막히면 → 실행하지 않고 다시 말해 달라고 한다 (특히 잡담에 경보 해제).
응답 후 재확인: fall_acked가 RECHECK_S초 이어지면 scenes.recheck()로 ack·누운 시간을 되돌려 확인 단계를 다시 거친다.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path
from typing import Callable

from agent.validate import POLICY, TOOLS, check_command_call, check_event_call
from llm.fc_eval import Client, RequestFailed
from llm.make_train_data import EVENT_USER, call_message, system_message, tool_message, tool_result, user_message
from tools.check_policy import NOTIFY_LEVELS, match_rule, rule_level

LEVELS = ["none", *NOTIFY_LEVELS]
LATCH_LEVELS = ("warning", "emergency")
RECHECK_S = 60
MAX_STEPS = 4         # notify·set_led·sound_buzzer + 보고 한 번
LIGHT_RULES = ("night_walk", "dark_noise")   # 어두워서 무드등을 켜는 규칙 → 밝아지면 코드가 끈다
# LLM이 죽었을 때만 쓰는 대체 경로: 정책 예시 문장과 (띄어쓰기·문장부호 빼고) 똑같은 말만 실행
_key = lambda s: "".join(ch for ch in s if ch.isalnum())
EXACT_COMMANDS = {_key(ex): c for c in POLICY["commands"] for ex in c["examples"]}


class Agent:
    """llm: ask(messages) -> fc_eval.Reply / arduino: set_led·sound_buzzer / scenes: scene()·recheck()."""

    def __init__(self, llm, arduino, scenes, notify: Callable[[str, str], None] | None = None,
                 clock: Callable[[], float] = time.monotonic, log: Callable[[str], None] = print):
        self.llm, self.arduino, self.scenes = llm, arduino, scenes
        self.notify = notify or (lambda reason, level: log(f"[알림 {level}] {reason}"))  # 조각 13에서 MQTT로
        self.clock, self.log = clock, log
        self.latched = "none"
        self.led, self.buzz = "off", "off"           # 장치에 실제로 보내는 데 성공한 상태
        # 원하는 상태: 전송이 실패해도 남는다. led/buzz와 다르면 tick이 다시 보낸다
        self.want_led, self.want_buzz = "off", "off"
        self.last_rule: str | None = None
        self.acked_at: float | None = None
        self.led_by_dark = False      # 지금 켜진 LED가 어두워서 켠 무드등인지 (낙상·명령이 켠 불은 자동으로 안 끔)

    # ---- 실행 ----
    def execute(self, call: dict) -> dict:
        name, args = call["name"], call["arguments"]
        self.log(f"실행 {name} {json.dumps(args, ensure_ascii=False)}")
        if name == "get_scene":
            return self.scenes.scene()
        if name == "notify":
            self.notify(args["reason"], POLICY["notify_levels"][args["reason"]])
        elif name == "set_led":
            self.want_led = args["mode"]
            self.led_by_dark = False      # 다른 이유로 LED를 바꿨음. 무드등 규칙이면 tick이 다시 표시
            self._send_led()
        elif name == "sound_buzzer":
            self.want_buzz = args["pattern"]
            self._send_buzz()
        return tool_result(call, POLICY)

    # 원하는 값을 장치에 보내고, 성공했을 때만 led/buzz(실제 상태)를 갱신. 실패는 로그만 (다음 tick에 재시도)
    def _send_led(self) -> None:
        try:
            self.arduino.set_led(self.want_led)
            self.led = self.want_led
        except Exception as e:
            self.log(f"[오류] LED {self.want_led}: {type(e).__name__}: {e} (다음 tick에 다시)")

    def _send_buzz(self) -> None:
        try:
            self.arduino.sound_buzzer(self.want_buzz)
            self.buzz = self.want_buzz
        except Exception as e:
            self.log(f"[오류] 부저 {self.want_buzz}: {type(e).__name__}: {e} (다음 tick에 다시)")

    def _converse(self, messages: list, check) -> tuple[list, str, str | None]:
        """LLM과 주고받기 → (실행한 호출, 마지막 문장, 막힌 이유). check를 통과한 호출만 실행."""
        done: list = []
        for _ in range(MAX_STEPS):
            reply = self.llm.ask(messages)
            if reply.call is None:
                return done, reply.content, None
            call = {"name": reply.call[0], "arguments": reply.call[1]}
            if err := check(done, call):
                self.log(f"막음 {call} — {err}")
                return done, "", err
            messages += [call_message(call["name"], call["arguments"]), tool_message(call["name"], self.execute(call))]
            done.append(call)
        return done, "", "호출이 너무 많음"

    # ---- 이벤트 ----
    def handle_event(self, scene: dict) -> str:
        rule = match_rule(scene, POLICY)
        messages = [system_message(), user_message(EVENT_USER), call_message("get_scene", {}),
                    tool_message("get_scene", scene)]
        try:
            done, text, err = self._converse(messages, lambda d, c: check_event_call(scene, d, c))
        except RequestFailed as e:
            done, text, err = [], "", f"LLM 실패: {e}"
            self.log(err)
        missing = rule["calls"][len(done):]   # done은 검사 덕분에 항상 정책 호출의 앞부분
        for call in missing:
            self.execute(call)
        if err or missing:
            names = ", ".join(c["name"] for c in rule["calls"]) or "호출 없음"
            text = f"[{rule['id']}] 정책대로 처리했습니다 ({names})."
        self.log(f"보고 {text}")
        return text

    def _should_call(self, rule: dict) -> bool:
        level, rid = rule_level(rule, POLICY), rule["id"]
        if rid == "fall_acked":
            return True
        if rid == "night_walk":
            # LED가 아직 안 켜졌어도(전송 실패) 켜려던 상태(want_led)로 판단해야 같은 알림을 반복하지 않음
            return self.latched == "none" and self.want_led == "off"
        if rule["calls"] and all(c["name"] == "notify" for c in rule["calls"]):   # fall_recovered
            return True
        return LEVELS.index(level) > LEVELS.index(self.latched)

    def tick(self) -> str | None:
        """주기적으로 부름. 이벤트를 처리했으면 보고 문장, 아니면 None."""
        # 실패해서 실제 상태가 원하는 상태와 어긋났으면 다시 보냄. 장치 명령만 재전송하고 알림은 반복하지 않는다
        if self.led != self.want_led:
            self._send_led()
        if self.buzz != self.want_buzz:
            self._send_buzz()
        scene = self.scenes.scene()
        rule = match_rule(scene, POLICY)
        if rule["id"] == "fall_acked":
            now = self.clock()
            if self.acked_at is None:
                self.acked_at = now
            elif now - self.acked_at >= RECHECK_S:
                self.log(f"응답 뒤 {RECHECK_S}초 지나도 쓰러져 있음 → 재확인")
                self.scenes.recheck()
                self.acked_at = None
                scene = self.scenes.scene()
                rule = match_rule(scene, POLICY)
        else:
            self.acked_at = None          # fall_acked 를 벗어나면 재확인 시계도 새로
        if scene["fall_state"] != "fallen":
            # 사이렌을 켜려던 중이면(want) 아직 안 울렸어도 latch를 풀지 않음
            if self.latched != "none" and self.want_buzz != "siren":
                self.latched = "none"
        # 밝아지면 무드등 끔: 정책에는 '불 켜기' 규칙만 있고 끄는 규칙이 없어 밝은데도 켜져 있었음 (12/11 시연 연습).
        # 어두워서 켠 불만, 낙상이 아니고 걸린 경보가 없을 때만 끈다 (낙상 뒤 켠 불·명령으로 켠 불은 그대로)
        if (self.led_by_dark and self.want_led == "on" and not scene["is_dark"]
                and scene["fall_state"] == "none" and self.latched == "none"):
            self.log("밝아짐 → 무드등 끔")
            self.execute({"name": "set_led", "arguments": {"mode": "off"}})
        if rule["id"] == self.last_rule:
            return None
        self.last_rule = rule["id"]
        if not self._should_call(rule):
            return None
        text = self.handle_event(scene)
        if rule["id"] in LIGHT_RULES and self.want_led == "on":
            self.led_by_dark = True
        level = rule_level(rule, POLICY)
        if rule["id"] in ("fall_acked", "fall_recovered"):
            # fall_recovered: 사이렌이 남아 있어도 이번 낙상은 끝남 → 다시 쓰러지면 확인 단계부터 새로 알림
            self.latched = "none"
        elif level in LATCH_LEVELS and LEVELS.index(level) > LEVELS.index(self.latched):
            self.latched = level
        return text

    # ---- 명령 ----
    def _finish_command(self, cmd: dict, done: list) -> list:
        """명령의 남은 호출을 코드가 마저 실행하고, 다 끝난 뒤에야 걸린 경보를 푼다 (부저가 실제로 꺼진 뒤).
        LLM이 notify(alarm_cleared)만 하고 멈춰도 '해제했다'는 알림만 가고 사이렌이 남지 않게 한다."""
        results = [self.execute(c) for c in cmd["calls"][len(done):]]
        if cmd["id"] == "alarm_off" and self.buzz == "off":     # 전송이 실패해 아직 울리면 latch 유지 (다음 tick에 다시 끔)
            self.latched = "none"
        return results

    def handle_command(self, text: str, status_only: bool = False) -> str:
        """status_only: 인증 없는 경로(공개 브로커의 보호자 질문)는 상태 질문만 받는다."""
        messages = [system_message(), user_message(text)]

        def check(done, call):
            if status_only and call["name"] != "get_scene":
                return "인증 없는 경로라 상태 질문만 받음"
            return check_command_call(text, done, call)

        try:
            done, reply, err = self._converse(messages, check)
        except RequestFailed as e:
            self.log(f"LLM 실패: {e}")
            cmd = EXACT_COMMANDS.get(_key(text))
            if cmd is None or (status_only and cmd["id"] != "status"):
                return "지금은 명령을 처리할 수 없습니다. '경보 꺼줘'처럼 정해진 말로 다시 말해 주세요."
            results = self._finish_command(cmd, [])
            if cmd["id"] == "status":
                s = results[0]
                return (f"[status] 낙상 {s['fall_state']}, 사람 {s['people']}명, "
                        f"허리 센서 {'연결' if s['wearable_ok'] else '끊김'}, {'어두움' if s['is_dark'] else '밝음'}")
            return f"[{cmd['id']}] 정책대로 처리했습니다 ({', '.join(c['name'] for c in cmd['calls'])})."
        started = [c for c in POLICY["commands"] if done and c["calls"][: len(done)] == done]
        if len(started) == 1 and len(done) < len(started[0]["calls"]):
            cmd = started[0]
            self.log(f"명령 {cmd['id']}이(가) 중간에 멈춤 → 남은 호출을 정책대로 실행")
            self._finish_command(cmd, done)
            return f"[{cmd['id']}] 정책대로 처리했습니다 ({', '.join(c['name'] for c in cmd['calls'])})."
        if len(started) == 1:
            self._finish_command(started[0], done)      # 이미 다 실행됨: 걸린 경보만 정리
            if err:                                    # 명령은 끝났고 그 뒤 쓸데없는 호출만 막힘
                reply = f"[{started[0]['id']}] 처리했습니다."
        elif err:
            reply = "무엇을 할지 확실하지 않아 실행하지 않았습니다. 경보를 끄려면 '경보 꺼줘'처럼 말해 주세요."
        self.log(f"보고 {reply}")
        return reply


class ReplayScenes:
    """장면 JSON 한 줄씩 재생 (조각 7 결합 전 시연·테스트용). 끝나면 마지막 장면 유지."""

    def __init__(self, path: str):
        with open(path, encoding="utf-8") as f:
            self.scenes = [json.loads(line) for line in f if line.strip()]
        self.i = -1

    def scene(self) -> dict:
        self.i = min(self.i + 1, len(self.scenes) - 1)
        return self.scenes[self.i]

    def recheck(self) -> None:
        print("(재생 중이라 재확인은 기록만)")


def run_live(agent: Agent, inputs, period: float = 0.5, ticks: int | None = None,
             sleep: Callable[[float], None] = time.sleep, log: Callable[[str], None] = print,
             stop: Callable[[], bool] = lambda: False) -> None:
    """시연 루프: period마다 tick, 그 사이 들어온 명령 처리.
    inputs = [(꺼내기() -> [말], 답하기(문장)[, 상태 질문만?])]. 셋째 값이 True면 그 경로는 상태 질문만 받는다.
    장치 오류 하나로 시연이 멈추지 않게 tick·명령의 예외는 로그만 남기고 다음으로 넘어간다."""
    n = 0
    while (ticks is None or n < ticks) and not stop():          # stop: 시연 화면의 "시연 중지"
        start = time.monotonic()
        try:
            agent.tick()
        except Exception as e:                                     # Serial 시간 초과 등
            log(f"[오류] tick: {type(e).__name__}: {e}")
        for pull, reply, *rest in inputs:
            status_only = bool(rest and rest[0])
            for text in pull():
                log(f"[명령] {text}")
                try:
                    reply(agent.handle_command(text, status_only=status_only))
                except Exception as e:
                    log(f"[오류] 명령: {type(e).__name__}: {e}")
        n += 1
        sleep(max(0.0, period - (time.monotonic() - start)))


# Scene에만 감싸서 넣는다. Agent는 쓰기(LED·부저)를 직접 하고 실패를 want_*로 재시도하지만,
# 읽기 실패는 매 tick 감지(Scene.scene())를 죽이므로 여기서 막는다
class SafeSensors:
    """Scene에 넘기는 Arduino: read()가 실패해도 낙상 감지가 멈추지 않게 밝고 조용한 값으로 대신한다."""

    def __init__(self, arduino, log: Callable[[str], None] = print):
        self.arduino, self.log = arduino, log

    def read(self) -> dict:
        try:
            return self.arduino.read()
        except Exception as e:
            self.log(f"[오류] Arduino read: {type(e).__name__}: {e}")
            return {"light": 800, "is_dark": False, "loud": False}      # 밝음·조용 -> 야간 규칙 등 오발동 방지


def stdin_lines():
    """키보드로 친 줄을 모으는 스레드를 띄우고, 모인 줄을 꺼내는 함수를 돌려준다."""
    import queue
    import sys
    import threading
    q: queue.Queue[str] = queue.Queue()
    threading.Thread(target=lambda: [q.put(line.strip()) for line in sys.stdin if line.strip()],
                     daemon=True, name="stdin").start()

    def pull() -> list[str]:
        out = []
        while not q.empty():
            out.append(q.get_nowait())
        return out
    return pull


def local_ip() -> str:
    """같은 망에서 접속할 이 기기의 IP. 패킷은 보내지 않는다 (UDP connect는 경로만 고름)."""
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("10.255.255.255", 1))
            return s.getsockname()[0]
        except OSError:
            return "127.0.0.1"


def build_live(args) -> tuple[Agent, list, Callable[[], bool]]:
    """--live: 있는 장치만 붙인다. 카메라·IMU·MQTT는 옵션을 빼면 없이 돈다 (Scene이 없는 장치를 끊김으로 봄)."""
    from agent.scene import Scene
    from agent.serial_link import Arduino, FakeArduino
    arduino = FakeArduino() if args.fake_arduino else Arduino(args.port)
    if getattr(args, "dark_below", None) is not None:
        arduino.light.dark_below = args.dark_below
    camera = imu = link = None
    if args.camera and not Path(args.camera).exists():
        print(f"[camera] {args.camera} 없음 → 카메라 없이 (엔진은 scripts/build_engines.sh)")
    elif args.camera:
        from vision.detector import CameraDetector
        camera = CameraDetector(args.camera, args.source)
    if args.imu_addr or args.imu_name:
        from agent import ble_imu_link
        imu = ble_imu_link.ImuState()
        ble_imu_link.start_thread(args.imu_addr, args.imu_name, args.calib, imu)
        print(f"[imu] 연결되면 처음 {args.calib:.0f}초는 허리에 차고 바로 선 자세로")
    dash = None

    def stamp(s: str) -> None:
        line = f"{time.strftime('%H:%M:%S')} {s}"
        print(line)
        if dash:
            dash.log(line)

    def notify(reason: str, level: str) -> None:
        stamp(f"[알림 {level}] {reason}")
        if dash:
            dash.alert(reason, level)
        if link:
            link.notify(reason, level)

    if args.mqtt_host:
        from agent.mqtt_link import GuardianLink
        link = GuardianLink(args.team, args.mqtt_host, args.mqtt_port, args.mqtt_user, args.mqtt_password, log=stamp)
        link.start()
    scene = Scene(camera, imu, SafeSensors(arduino, stamp))
    agent = Agent(Client(args.url, timeout=30, tools=TOOLS), arduino, scene, notify=notify, log=stamp)
    if args.web:
        from agent.web import Dashboard
        dash = Dashboard(agent, camera)
        dash.serve(args.web_port)
        print(f"[web] 시연 화면 http://{local_ip()}:{args.web_port}  (같은 Wi-Fi의 노트북·폰 브라우저로)")

    def shown(pull, who):
        """시연 화면 명령 칸에 다른 경로(키보드·보호자 폰)의 말도 보이게."""
        def p():
            qs = pull()
            for q in qs:
                dash and dash.heard(q, who)
            return qs
        return p

    def answered(reply):
        def r(text):
            reply(text)
            dash and dash.answer(text)
        return r

    inputs = [(shown(stdin_lines(), "키보드"), answered(lambda r: stamp(f"[답] {r}")))]
    if link:
        if not link.trusted:
            stamp(f"[mqtt] {args.mqtt_host}는 인증 없는 브로커 → 보호자 폰에서는 상태 질문만 받음. "
                  "알림도 누구나 볼 수 있으니 시연은 로컬 mosquitto + --mqtt-user 권장")
        inputs.append((shown(link.asks, "보호자 폰"), answered(lambda r: (stamp(f"[답 → 보호자] {r}"), link.reply(r))),
                       not link.trusted))
    if dash:
        inputs.append((dash.pull, answered(lambda r: stamp(f"[답] {r}"))))      # 화면에서 보낸 말은 POST 때 이미 보임
    return agent, inputs, (dash.stopped.is_set if dash else lambda: False)


CONFIG = Path(__file__).resolve().parent.parent / "fallcare.json"


def apply_config(ap: argparse.ArgumentParser, path: Path = CONFIG) -> None:
    """fallcare.json(팀 공용 기본값: Nano 이름·팀·브로커·카메라·web)을 옵션 기본값으로. 명령줄 옵션이 이김."""
    if not path.exists():
        return
    cfg = json.loads(path.read_text(encoding="utf-8"))
    known = {a.dest for a in ap._actions}
    if unknown := set(cfg) - known:
        raise SystemExit(f"{path.name}에 모르는 키: {sorted(unknown)} (가능: {sorted(known - {'help'})})")
    ap.set_defaults(**cfg)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--scenes", help="장면 JSONL (한 줄 = 한 tick)")
    ap.add_argument("--say", help="명령 하나 처리")
    ap.add_argument("--period", type=float, default=0.5)
    ap.add_argument("--fake-arduino", action="store_true")
    ap.add_argument("--port")
    ap.add_argument("--dark-below", type=int, help="어두움 기준 조도값(이보다 낮으면 어두움). 빼면 정책값. "
                    "시연 장소에서 python -m agent.serial_link --watch 로 밝을 때·가렸을 때 값을 보고 그 사이로")
    ap.add_argument("--live", action="store_true", help="시연: 실제 장치로 계속 돈다")
    ap.add_argument("--camera", help="pose 모델 (.engine/.onnx/.pt). 빼면 카메라 없이")
    ap.add_argument("--source", default="csi")
    ap.add_argument("--imu-addr", help="Nano 33 BLE 주소. 빼면 허리 IMU 없이")
    ap.add_argument("--imu-name")
    ap.add_argument("--calib", type=float, default=2.0, help="IMU 기준 자세를 재는 시간 [s]")
    ap.add_argument("--mqtt-host", help="빼면 MQTT 없이 (알림은 화면에만)")
    ap.add_argument("--mqtt-port", type=int, default=1883)
    ap.add_argument("--mqtt-user")
    ap.add_argument("--mqtt-password", default=os.environ.get("MQTT_PASSWORD"), help="기본: 환경 변수 MQTT_PASSWORD")
    ap.add_argument("--team", default="fallcare")
    ap.add_argument("--web", action=argparse.BooleanOptionalAction, default=False, help="시연 화면 (브라우저), 끄기 --no-web")
    ap.add_argument("--web-port", type=int, default=8000)
    apply_config(ap)
    args = ap.parse_args()

    if args.live:
        agent, inputs, stop = build_live(args)
        print("[live] 시작 (Ctrl+C 또는 시연 화면의 '시연 중지'로 종료). 명령은 키보드·시연 화면·보호자 폰에서")
        try:
            run_live(agent, inputs, args.period, log=agent.log, stop=stop)
        except KeyboardInterrupt:
            pass
        # 종료 때 LED·부저 끄기. 하나가 실패해도 다른 하나는 끄도록 따로 try
        for off in (lambda: agent.arduino.set_led("off"), lambda: agent.arduino.sound_buzzer("off")):
            try:
                off()
            except Exception as e:
                print(f"[오류] 종료 정리: {type(e).__name__}: {e}")
        print("[live] 종료")
        return

    from agent.serial_link import Arduino, FakeArduino
    arduino = FakeArduino() if args.fake_arduino else Arduino(args.port)
    if getattr(args, "dark_below", None) is not None:
        arduino.light.dark_below = args.dark_below
    if args.scenes:
        scenes = ReplayScenes(args.scenes)
    else:                                   # --say 만: 카메라·IMU 없이 Arduino 값으로 장면 (상태 질문이 죽지 않게)
        from agent.scene import Scene
        scenes = Scene(None, None, arduino)
    agent = Agent(Client(args.url, timeout=30, tools=TOOLS), arduino, scenes)
    if args.say:
        print(agent.handle_command(args.say))
    if args.scenes:
        for _ in scenes.scenes:
            agent.tick()
            time.sleep(args.period)


if __name__ == "__main__":
    main()
