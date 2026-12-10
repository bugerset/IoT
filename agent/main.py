"""main.py — 조각 12: 에이전트 루프 (Perceive → Plan → Act → 보고).

  python -m agent.main --scenes demo.jsonl --fake-arduino          # 장면 JSON 한 줄씩 재생 (카메라·센서 결합 전)
  python -m agent.main --say "경보 꺼줘" --fake-arduino            # 명령 하나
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
import time
from typing import Callable

from agent.validate import POLICY, TOOLS, check_command_call, check_event_call
from llm.fc_eval import Client, RequestFailed
from llm.make_train_data import EVENT_USER, call_message, system_message, tool_message, tool_result, user_message
from tools.check_policy import NOTIFY_LEVELS, match_rule, rule_level

LEVELS = ["none", *NOTIFY_LEVELS]
LATCH_LEVELS = ("warning", "emergency")
RECHECK_S = 60
MAX_STEPS = 4         # notify·set_led·sound_buzzer + 보고 한 번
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
        self.led, self.buzz = "off", "off"
        self.last_rule: str | None = None
        self.acked_at: float | None = None

    # ---- 실행 ----
    def execute(self, call: dict) -> dict:
        name, args = call["name"], call["arguments"]
        self.log(f"실행 {name} {json.dumps(args, ensure_ascii=False)}")
        if name == "get_scene":
            return self.scenes.scene()
        if name == "notify":
            self.notify(args["reason"], POLICY["notify_levels"][args["reason"]])
            if args["reason"] == "alarm_cleared":
                self.latched = "none"
        elif name == "set_led":
            self.arduino.set_led(args["mode"])
            self.led = args["mode"]
        elif name == "sound_buzzer":
            self.arduino.sound_buzzer(args["pattern"])
            self.buzz = args["pattern"]
        return tool_result(call, POLICY)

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
            return self.latched == "none" and self.led == "off"
        if rule["calls"] and all(c["name"] == "notify" for c in rule["calls"]):   # fall_recovered
            return True
        return LEVELS.index(level) > LEVELS.index(self.latched)

    def tick(self) -> str | None:
        """주기적으로 부름. 이벤트를 처리했으면 보고 문장, 아니면 None."""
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
        if scene["fall_state"] != "fallen":
            self.acked_at = None
            if self.latched != "none" and self.buzz != "siren":
                self.latched = "none"
        if rule["id"] == self.last_rule:
            return None
        self.last_rule = rule["id"]
        if not self._should_call(rule):
            return None
        text = self.handle_event(scene)
        level = rule_level(rule, POLICY)
        if rule["id"] == "fall_acked":
            self.latched = "none"
        elif level in LATCH_LEVELS and LEVELS.index(level) > LEVELS.index(self.latched):
            self.latched = level
        return text

    # ---- 명령 ----
    def handle_command(self, text: str) -> str:
        messages = [system_message(), user_message(text)]
        try:
            done, reply, err = self._converse(messages, lambda d, c: check_command_call(text, d, c))
        except RequestFailed as e:
            self.log(f"LLM 실패: {e}")
            cmd = EXACT_COMMANDS.get(_key(text))
            if cmd is None:
                return "지금은 명령을 처리할 수 없습니다. '경보 꺼줘'처럼 정해진 말로 다시 말해 주세요."
            results = [self.execute(c) for c in cmd["calls"]]
            if cmd["id"] == "status":
                s = results[0]
                return (f"[status] 낙상 {s['fall_state']}, 사람 {s['people']}명, "
                        f"허리 센서 {'연결' if s['wearable_ok'] else '끊김'}, {'어두움' if s['is_dark'] else '밝음'}")
            return f"[{cmd['id']}] 정책대로 처리했습니다 ({', '.join(c['name'] for c in cmd['calls'])})."
        if err:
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8080")
    ap.add_argument("--scenes", help="장면 JSONL (한 줄 = 한 tick)")
    ap.add_argument("--say", help="명령 하나 처리")
    ap.add_argument("--period", type=float, default=0.5)
    ap.add_argument("--fake-arduino", action="store_true")
    ap.add_argument("--port")
    args = ap.parse_args()

    from agent.serial_link import Arduino, FakeArduino
    arduino = FakeArduino() if args.fake_arduino else Arduino(args.port)
    scenes = ReplayScenes(args.scenes) if args.scenes else None
    agent = Agent(Client(args.url, timeout=30, tools=TOOLS), arduino, scenes)
    if args.say:
        print(agent.handle_command(args.say))
    if scenes:
        for _ in scenes.scenes:
            agent.tick()
            time.sleep(args.period)


if __name__ == "__main__":
    main()
