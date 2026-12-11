"""조각 12: 실행 전 검사(validate)와 에이전트 루프를 가짜 LLM·가짜 Arduino로 검증."""
import json
import random

import pytest

from agent import main as m
from agent.serial_link import FakeArduino
from agent.validate import CLEAR_WORDS, POLICY, check_command_call, check_event_call
from llm.fc_eval import Reply, RequestFailed
from llm.make_train_data import scene_for_rule


def call(name, **args):
    return {"name": name, "arguments": args}


def scene(rule_id, **over):
    s = scene_for_rule(random.Random(0), POLICY, rule_id)
    s.update(over)
    return s


def rule_calls(rule_id):
    return next(r["calls"] for r in POLICY["scene_rules"] if r["id"] == rule_id)


# ---------- validate: Qwen 오답 3개를 막는가 ----------

def test_blocks_siren_on_fall_wait():          # ev-fall_wait-02
    assert check_event_call(scene("fall_wait"), [], call("notify", reason="fall_unresponsive"))


def test_blocks_dark_noise_on_normal():        # ev-normal-04
    assert check_event_call(scene("normal"), [], call("notify", reason="dark_noise"))


def test_blocks_alarm_clear_on_chitchat():     # nt-03
    assert check_command_call("오늘 좀 피곤하네", [], call("notify", reason="alarm_cleared"))


def test_allows_policy_calls_in_order():
    s, done = scene("fall_unresponsive"), []
    for c in rule_calls("fall_unresponsive"):
        assert check_event_call(s, done, c) is None
        done.append(c)
    assert check_event_call(s, done, call("set_led", mode="on"))      # 더 부르면 막음


def test_rejects_bad_schema_and_unknown_tool():
    assert check_command_call("불 꺼", [], call("set_led", mode="rainbow"))
    assert check_command_call("문 열어", [], call("open_door"))


def test_command_cannot_raise_alarm():
    assert check_command_call("사이렌 울려", [], call("notify", reason="fall_unresponsive"))
    assert check_command_call("전부 다 꺼 버려", [], call("set_led", mode="off")) is None   # led_off와 같음


def test_clear_words_pass_every_dataset_clear_sentence():
    texts = set()
    for path in ["dataset/llm/train.jsonl", "dataset/llm/eval_set.jsonl"]:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            calls = row.get("expect") or [
                msg["tool_calls"][0]["function"] for msg in row["messages"] if msg.get("tool_calls")
            ]
            if {"name": "notify", "arguments": {"reason": "alarm_cleared"}} in calls:
                texts.add(next(msg["content"] for msg in row["messages"] if msg["role"] == "user"))
    assert len(texts) > 50
    assert [t for t in texts if not CLEAR_WORDS.search(t)] == []


# ---------- 루프 ----------

class FakeLLM:
    """replies를 차례로 돌려준다. 다 쓰면 호출 없이 '보고'."""

    def __init__(self, *calls, fail=False):
        self.replies = [Reply((c["name"], c["arguments"]), 0, "", None, "stop") for c in calls]
        self.fail, self.asked = fail, 0

    def ask(self, messages):
        self.asked += 1
        if self.fail:
            raise RequestFailed("서버 꺼짐")
        return self.replies.pop(0) if self.replies else Reply(None, 0, "보고", None, "stop")


class FakeScenes:
    def __init__(self, *scenes):
        self.list, self.rechecked = list(scenes), 0

    def scene(self):
        return self.list[0] if len(self.list) == 1 else self.list.pop(0)

    def recheck(self):
        self.rechecked += 1


def make(llm, *scenes, clock=lambda: 0.0):
    ard = FakeArduino()
    return m.Agent(llm, ard, FakeScenes(*scenes), clock=clock, log=lambda s: None), ard


def test_blocked_event_call_runs_nothing_on_fall_wait():
    agent, ard = make(FakeLLM(call("notify", reason="fall_unresponsive")))
    agent.handle_event(scene("fall_wait"))
    assert ard.sent == []


def test_llm_stops_early_rest_is_filled_by_policy():
    agent, ard = make(FakeLLM(call("notify", reason="fall_unresponsive")))
    text = agent.handle_event(scene("fall_unresponsive"))
    assert ard.sent == ["LED BLINK_FAST", "BUZZ SIREN"]
    assert "fall_unresponsive" in text


def test_llm_down_still_sounds_siren():
    agent, ard = make(FakeLLM(fail=True))
    agent.handle_event(scene("fall_unresponsive"))
    assert ard.sent == ["LED BLINK_FAST", "BUZZ SIREN"]


def test_llm_down_exact_command_still_works():
    agent, ard = make(FakeLLM(fail=True), scene("fall_unresponsive"))
    agent.buzz, agent.latched = "siren", "emergency"
    assert agent.handle_command("경보 꺼줘!").startswith("[alarm_off]")
    assert ard.sent == ["LED OFF", "BUZZ OFF"] and agent.latched == "none"
    assert agent.handle_command("지금 어때?").startswith("[status] 낙상 fallen")
    assert "정해진 말" in agent.handle_command("경보 좀 꺼 줄래")       # 예시와 다르면 실행 안 함
    assert ard.sent == ["LED OFF", "BUZZ OFF"]


def test_turn_on_words_do_not_turn_things_off():   # Jetson Q8_0이 "불 켜줘"에 set_led off를 부름
    assert check_command_call("불 켜줘", [], call("set_led", mode="off"))
    assert check_command_call("소리 좀 들려줘", [], call("sound_buzzer", pattern="off"))
    assert check_command_call("부저만 꺼", [], call("sound_buzzer", pattern="off")) is None
    assert check_command_call("괜찮대", [call("notify", reason="alarm_cleared")], call("set_led", mode="off")) is None
    agent, ard = make(FakeLLM(call("set_led", mode="off")))
    agent.led = agent.want_led = "on"
    reply = agent.handle_command("불 켜줘")
    assert ard.sent == [] and agent.led == "on" and "실행하지 않았습니다" in reply


def test_chitchat_does_not_clear_siren():
    agent, ard = make(FakeLLM(call("notify", reason="alarm_cleared"), call("set_led", mode="off")))
    agent.buzz = "siren"
    reply = agent.handle_command("오늘 좀 피곤하네")
    assert ard.sent == [] and agent.buzz == "siren"
    assert "경보 꺼줘" in reply


def test_alarm_off_clears_latch():
    agent, ard = make(FakeLLM(*POLICY["commands"][0]["calls"]))
    agent.latched = "emergency"
    agent.handle_command("경보 꺼줘")
    assert ard.sent == ["LED OFF", "BUZZ OFF"] and agent.latched == "none"


def test_latch_calls_llm_only_when_level_rises():
    seq = [scene("fall_wait"), scene("fall_check"), scene("fall_check"), scene("fall_unresponsive")]
    llm = FakeLLM()
    agent, ard = make(llm, *seq)
    texts = [agent.tick() for _ in seq]
    assert [t is not None for t in texts] == [False, True, False, True]
    assert llm.asked == 2 and agent.latched == "emergency"
    assert ard.buzz == "SIREN"


def test_ack_then_recheck_after_60s():
    t = [0.0]
    acked = scene("fall_acked")
    agent, ard = make(FakeLLM(), acked, clock=lambda: t[0])
    agent.latched = "warning"
    assert agent.tick() is not None and agent.latched == "none"   # fall_acked: 부저 끔
    assert ard.buzz == "OFF"
    t[0] = m.RECHECK_S - 1
    agent.tick()
    assert agent.scenes.rechecked == 0
    t[0] = m.RECHECK_S
    agent.tick()
    assert agent.scenes.rechecked == 1


@pytest.mark.parametrize("rule_id", ["normal", "fall_wait"])
def test_quiet_rules_never_call_llm(rule_id):
    llm = FakeLLM()
    agent, ard = make(llm, scene(rule_id))
    assert agent.tick() is None and llm.asked == 0 and ard.sent == []


# ---------- 실행 모드(--live) 루프: 실제 Scene + 가짜 장치 ----------

def test_live_loop_fall_to_siren_then_remote_alarm_off():
    from agent.scene import Scene

    now = [0.0]
    cam = {"people": 1, "posture": "standing", "fell": False, "conf": 0.9, "lying_s": 0.0}
    camera = type("Cam", (), {"read": lambda self: dict(cam)})()
    ard = FakeArduino()
    alerts, replies, said = [], [], []
    agent = m.Agent(FakeLLM(fail=True), ard, Scene(camera, None, ard, clock=lambda: now[0]),
                    notify=lambda r, lv: alerts.append(r), clock=lambda: now[0], log=lambda s: None)
    tick = lambda dt: now.__setitem__(0, now[0] + dt)

    m.run_live(agent, [(lambda: [said.pop()] if said else [], replies.append)], period=0.5, ticks=4, sleep=tick)
    cam.update(posture="lying", fell=True)
    m.run_live(agent, [], period=0.5, ticks=1, sleep=tick)
    cam["fell"] = False
    m.run_live(agent, [], period=0.5, ticks=24, sleep=tick)          # 12초 누움
    assert alerts == ["fall_check", "fall_unresponsive"] and ard.buzz == "SIREN"
    said.append("경보 꺼줘")                                          # 보호자 폰 → MQTT ask
    m.run_live(agent, [(lambda: [said.pop()] if said else [], replies.append)], period=0.5, ticks=1, sleep=tick)
    assert ard.buzz == "OFF" and alerts[-1] == "alarm_cleared" and replies[0].startswith("[alarm_off]")


def test_live_loop_survives_device_error():
    calls, logs = [0], []

    class Flaky:
        def scene(self):
            calls[0] += 1
            if calls[0] == 1:
                raise TimeoutError("Arduino 응답 없음")
            return scene("normal")

        def recheck(self):
            pass

    agent = m.Agent(FakeLLM(fail=True), FakeArduino(), Flaky(), log=lambda s: None)
    m.run_live(agent, [], ticks=3, sleep=lambda s: None, log=logs.append)
    assert calls[0] == 3 and "TimeoutError" in logs[0]


def test_team_config_fills_defaults_and_cli_wins(tmp_path):
    import argparse

    cfg = json.loads((m.CONFIG).read_text(encoding="utf-8"))
    assert cfg["imu_name"].startswith("N33-")               # 저장소의 fallcare.json 이 실제 옵션과 맞는지
    ap = argparse.ArgumentParser()
    ap.add_argument("--team", default="x")
    ap.add_argument("--web", action=argparse.BooleanOptionalAction, default=False)
    p = tmp_path / "c.json"
    p.write_text('{"team": "t1", "web": true}')
    m.apply_config(ap, p)
    assert vars(ap.parse_args([])) == {"team": "t1", "web": True}
    assert vars(ap.parse_args(["--team", "t2", "--no-web"])) == {"team": "t2", "web": False}
    p.write_text('{"tema": "t1"}')
    with pytest.raises(SystemExit):
        m.apply_config(ap, p)


# ---------- 장치 실패: 재시도·감지 유지 ----------

# 특정 명령이 실패하는 가짜 Arduino (예: fail={"BUZZ SIREN"} -> 사이렌 전송만 TimeoutError)
class FlakyArduino(FakeArduino):
    """fail에 든 줄은 failures번 실패(TimeoutError). failures=None이면 계속 실패. 실패한 줄은 sent에 안 남는다."""

    def __init__(self, fail=(), failures=1):
        super().__init__()
        self.fail, self.left = set(fail), failures

    def _send(self, line):
        if line in self.fail and (self.left is None or self.left > 0):
            if self.left is not None:
                self.left -= 1
            raise TimeoutError("Arduino 응답 없음")
        return super()._send(line)


# 서 있다가(4틱) 쓰러지고(1틱) 일어나지 못한 채 12초(24틱) 지나는 시나리오. 알림은 alerts에 모인다
def fall_scenario(ard, alerts, logs=None):
    from agent.scene import Scene

    now = [0.0]
    cam = {"people": 1, "posture": "standing", "fell": False, "conf": 0.9, "lying_s": 0.0}
    camera = type("Cam", (), {"read": lambda self: dict(cam)})()
    agent = m.Agent(FakeLLM(fail=True), ard, Scene(camera, None, m.SafeSensors(ard, lambda s: None), clock=lambda: now[0]),
                    notify=lambda r, lv: alerts.append(r), clock=lambda: now[0], log=lambda s: None)
    tick = lambda dt: now.__setitem__(0, now[0] + dt)
    log = (logs if logs is not None else []).append
    m.run_live(agent, [], period=0.5, ticks=4, sleep=tick, log=log)
    cam.update(posture="lying", fell=True)
    m.run_live(agent, [], period=0.5, ticks=1, sleep=tick, log=log)
    cam["fell"] = False
    m.run_live(agent, [], period=0.5, ticks=24, sleep=tick, log=log)
    return agent


def test_failed_siren_is_retried_without_repeating_alerts():
    ard, alerts = FlakyArduino(fail={"BUZZ SIREN"}), []
    fall_scenario(ard, alerts)
    assert ard.buzz == "SIREN"                       # 처음 실패해도 다음 tick에 다시 보내 결국 울림
    assert alerts == ["fall_check", "fall_unresponsive"]


def test_dead_arduino_alerts_once_and_loop_keeps_running():
    ard, alerts, logs = FlakyArduino(fail={"LED BLINK_SLOW", "LED BLINK_FAST", "BUZZ SHORT", "BUZZ SIREN", "READ"},
                                     failures=None), [], []
    fall_scenario(ard, alerts, logs)
    assert alerts == ["fall_check", "fall_unresponsive"]
    assert not any("[오류] tick" in line for line in logs)   # 장치가 전부 죽어도 루프는 안 터짐


def test_read_failure_does_not_stop_fall_detection():
    ard, alerts = FlakyArduino(fail={"READ"}, failures=None), []
    fall_scenario(ard, alerts)
    assert "fall_check" in alerts                    # READ가 계속 실패해도 카메라 낙상 감지는 유지


# ---------- 밝아지면 무드등 끔 (12/11) ----------

def test_mood_light_turns_off_when_bright():
    dark, bright = scene("night_walk"), scene("normal", is_dark=False, light=800)
    agent, ard = make(FakeLLM(), dark, dark, bright)
    agent.tick()
    assert ard.led == "ON"
    agent.tick()                                   # 아직 어두움 → 그대로
    assert ard.led == "ON"
    agent.tick()                                   # 밝아짐 → 끔
    assert ard.led == "OFF"


def test_dark_noise_light_also_turns_off_when_bright():
    agent, ard = make(FakeLLM(), scene("dark_noise"), scene("normal", is_dark=False, light=800))
    agent.tick()
    agent.tick()
    assert ard.led == "OFF"


def test_fall_light_is_not_turned_off_by_brightness():
    bright_fall = scene("fall_check", is_dark=False, light=800)
    agent, ard = make(FakeLLM(), bright_fall, bright_fall)
    agent.tick()
    agent.tick()
    assert ard.led == "ON"                         # 낙상 확인 중의 불은 밝아도 유지


def test_mood_light_kept_while_alarm_latched():
    agent, ard = make(FakeLLM(), scene("night_walk"), scene("normal", is_dark=False, light=800))
    agent.tick()
    agent.latched, agent.want_buzz = "emergency", "siren"   # 사이렌이 아직 울리는 중
    agent.tick()
    assert ard.led == "ON"
