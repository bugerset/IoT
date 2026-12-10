"""#30·#31·#32 리뷰에서 나온 안전 문제가 다시 생기지 않는지 확인 (가짜 LLM·가짜 Arduino·가짜 MQTT)."""
import json
import random
from types import SimpleNamespace

import pytest

from agent import ble_imu_link as imu_mod
from agent import main as m
from agent.mqtt_link import GuardianLink
from agent.scene import Scene
from agent.serial_link import FakeArduino
from agent.validate import POLICY, check_command_call, is_clear_text
from llm.fc_eval import Reply, RequestFailed
from llm.make_train_data import scene_for_rule
from tools.check_policy import match_rule

ALARM_OFF = next(c for c in POLICY["commands"] if c["id"] == "alarm_off")["calls"]
CLEARED = {"name": "notify", "arguments": {"reason": "alarm_cleared"}}


def scene(rule_id, **over):
    s = scene_for_rule(random.Random(0), POLICY, rule_id)
    s.update(over)
    return s


class FakeLLM:
    def __init__(self, *calls, fail=False):
        self.replies = [Reply((c["name"], c["arguments"]), 0, "", None, "stop") for c in calls]
        self.fail = fail

    def ask(self, messages):
        if self.fail:
            raise RequestFailed("서버 꺼짐")
        return self.replies.pop(0) if self.replies else Reply(None, 0, "보고", None, "stop")


class Scenes:
    """scene()을 부를 때마다 목록에서 하나씩 (마지막은 유지)."""

    def __init__(self, *scenes):
        self.list = list(scenes)

    def scene(self):
        return self.list[0] if len(self.list) == 1 else self.list.pop(0)

    def recheck(self):
        pass


def make(llm, *scenes, clock=lambda: 0.0, alerts=None):
    ard = FakeArduino()
    notify = (lambda r, lv: alerts.append(r)) if alerts is not None else None
    return m.Agent(llm, ard, Scenes(*scenes), notify=notify, clock=clock, log=lambda s: None), ard


def dataset_rows():
    for path in ["dataset/llm/train.jsonl", "dataset/llm/eval_set.jsonl"]:
        for line in open(path, encoding="utf-8"):
            row = json.loads(line)
            calls = row.get("expect") or [
                msg["tool_calls"][0]["function"] for msg in row["messages"] if msg.get("tool_calls")
            ]
            user = next(msg["content"] for msg in row["messages"] if msg["role"] == "user")
            if not user.startswith("["):
                yield user, calls


# ---------- 1. 안부 질문으로 사이렌이 꺼지지 않음 ----------

@pytest.mark.parametrize("text", ["괜찮으신 거지?", "무사하신 건가?", "엄마 괜찮으셔?", "할머니 괜찮으신지 봐 줘",
                                  "멀쩡하신 거 맞니", "괜찮은지 확인해 줘"])
def test_question_cannot_clear_alarm(text):
    assert check_command_call(text, [], CLEARED)


@pytest.mark.parametrize("text", ["괜찮대", "엄마 무사하시대요.", "경보 좀 꺼 줄래?", "다 꺼", "오작동이야"])
def test_order_or_relayed_ok_still_clears(text):
    assert check_command_call(text, [], CLEARED) is None


def test_no_status_question_in_dataset_can_clear_and_every_clear_sentence_still_can():
    clear = [u for u, calls in dataset_rows() if CLEARED in calls]
    status = [u for u, calls in dataset_rows() if calls and calls[0]["name"] == "get_scene"]
    assert len(clear) > 100 and len(status) > 30
    assert [u for u in clear if not is_clear_text(u)] == []
    assert [u for u in status if is_clear_text(u)] == []


# ---------- 2. 명령이 중간에 멈춰도 사이렌이 남지 않음 ----------

def test_alarm_off_stopped_after_notify_is_finished_by_code():
    agent, ard = make(FakeLLM(CLEARED), scene("fall_unresponsive"))      # notify 만 하고 '보고'
    agent.buzz, agent.latched = "siren", "emergency"
    reply = agent.handle_command("경보 꺼줘")
    assert ard.sent == ["LED OFF", "BUZZ OFF"] and agent.latched == "none"
    assert reply.startswith("[alarm_off]")


def test_latch_stays_if_buzzer_could_not_be_turned_off():
    agent, ard = make(FakeLLM(CLEARED), scene("fall_unresponsive"))
    agent.buzz, agent.latched = "siren", "emergency"

    def broken(pattern):
        raise TimeoutError("Arduino 응답 없음")
    ard.sound_buzzer = broken
    agent.handle_command("경보 꺼줘")                                    # 예외는 삼키고 로그만
    assert agent.latched == "emergency"                                # 부저가 안 꺼졌으니 경보는 걸린 채
    assert agent.want_buzz == "off"                                    # 다음 tick에 다시 보낼 상태


def test_buzzer_off_is_resent_next_tick_after_failure():
    agent, ard = make(FakeLLM(CLEARED), scene("fall_unresponsive"))
    agent.buzz, agent.want_buzz, agent.latched = "siren", "siren", "emergency"
    real = ard.sound_buzzer

    def broken(pattern):
        raise TimeoutError("Arduino 응답 없음")
    ard.sound_buzzer = broken
    agent.handle_command("경보 꺼줘")
    ard.sound_buzzer = real                                            # 부저가 다시 정상
    agent.tick()
    assert "BUZZ OFF" in ard.sent and agent.buzz == "off"              # 원하는 상태(off)를 다시 보냄


def test_full_alarm_off_by_llm_clears_latch():
    agent, ard = make(FakeLLM(*ALARM_OFF), scene("fall_unresponsive"))
    agent.latched = "emergency"
    agent.handle_command("경보 꺼줘")
    assert ard.sent == ["LED OFF", "BUZZ OFF"] and agent.latched == "none"


# ---------- 3. 사이렌 중 일어났다 다시 쓰러지면 다시 알림 ----------

def test_fall_again_during_siren_notifies_guardian_again():
    alerts = []
    seq = [scene("fall_unresponsive"), scene("fall_recovered"), scene("normal"),
           scene("fall_wait"), scene("fall_check")]
    agent, ard = make(FakeLLM(fail=True), *seq, alerts=alerts)
    for _ in seq:
        agent.tick()
    assert alerts == ["fall_unresponsive", "fall_recovered", "fall_check"]
    assert alerts[-1] != "fall_recovered"


# ---------- 4. 재확인 시계는 fall_acked 를 벗어나면 새로 ----------

def test_recheck_clock_resets_when_leaving_fall_acked():
    t = [0.0]
    rechecks = []
    seq = [scene("fall_acked"), scene("fall_check"), scene("fall_acked")]
    agent, _ = make(FakeLLM(fail=True), *seq, clock=lambda: t[0])
    agent.scenes.recheck = lambda: rechecks.append(t[0])
    agent.tick()                       # t=0 응답 → 시계 시작
    t[0] = 30
    agent.tick()                       # 응답 상태를 벗어남
    t[0] = 70
    agent.tick()                       # 다시 응답: 예전 시계(0초)로 바로 재확인하면 안 됨
    assert rechecks == [] and agent.acked_at == 70


# ---------- 5. 인증 없는 경로(공개 브로커)는 상태 질문만 ----------

def test_status_only_path_cannot_clear_alarm():
    agent, ard = make(FakeLLM(*ALARM_OFF), scene("fall_unresponsive"))
    agent.buzz, agent.latched = "siren", "emergency"
    agent.handle_command("경보 꺼줘", status_only=True)
    assert ard.sent == [] and agent.latched == "emergency"


def test_status_only_path_still_answers_status_when_llm_down():
    agent, ard = make(FakeLLM(fail=True), scene("normal"))
    assert agent.handle_command("지금 어때?", status_only=True).startswith("[status]")
    assert "정해진 말" in agent.handle_command("경보 꺼줘", status_only=True) and ard.sent == []


def test_run_live_passes_status_only_flag():
    agent, ard = make(FakeLLM(*ALARM_OFF), scene("fall_unresponsive"))
    agent.buzz = agent.want_buzz = "siren"                             # tick이 want 상태로 되돌리지 않게 둘 다 맞춤
    said, replies = ["경보 꺼줘"], []
    m.run_live(agent, [(lambda: [said.pop()] if said else [], replies.append, True)],
               ticks=1, sleep=lambda s: None, log=lambda s: None)
    assert "BUZZ OFF" not in ard.sent and replies


# ---------- 6. --say 만 써도 상태 질문이 죽지 않음 ----------

def test_status_without_camera_or_imu_scene():
    ard = FakeArduino()
    agent = m.Agent(FakeLLM(fail=True), ard, Scene(None, None, ard), log=lambda s: None)
    assert agent.handle_command("지금 어때?").startswith("[status] 낙상 none, 사람 0명, 허리 센서 끊김")


# ---------- 7. 재확인 때 예전 흔들기를 응답으로 세지 않음 (실제 ImuState) ----------

def test_recheck_does_not_count_old_shake_as_answer():
    now = [0.0]
    st = imu_mod.ImuState(upright=(0, 0, 1))
    sc = Scene(None, st, FakeArduino(), clock=lambda: now[0])
    seq = [0]

    def feed(seconds, a, shake_at=()):
        end = now[0] + seconds
        while now[0] < end:
            now[0] = round(now[0] + 0.05, 2)
            seq[0] += 1
            st.feed(seq[0], a, (300, 0, 0) if any(abs(now[0] - s) < 0.01 for s in shake_at) else (0, 0, 0), now[0])
            yield sc.scene()

    list(feed(1, (0, 0, 1)))
    st.feed(seq[0] + 1, (3, 0, 0), (0, 0, 0), now[0])                 # 충격
    rules = [match_rule(s, POLICY)["id"] for s in feed(8, (1, 0, 0), shake_at=(6.0, 6.5))]
    assert "fall_acked" in rules                                      # 확인 단계 뒤 두 번 흔듦 → 응답
    sc.recheck()                                                      # 60초 뒤 재확인 (에이전트가 부름)
    rules = [match_rule(s, POLICY)["id"] for s in feed(5, (1, 0, 0))]  # 이번엔 흔들지 않음
    assert "fall_acked" not in rules and "fall_check" in rules


# ---------- 8. MQTT ----------

class FakeClient:
    def __init__(self):
        self.pub, self.subs, self.order = [], [], []

    def username_pw_set(self, u, p): pass
    def will_set(self, topic, payload, qos, retain): pass
    def reconnect_delay_set(self, a, b): pass
    def subscribe(self, topic, qos): self.subs.append(topic)
    def disconnect(self): self.order.append("disconnect")
    def loop_stop(self): self.order.append("loop_stop")

    def publish(self, topic, payload, qos, retain=False):
        self.pub.append((topic, payload))
        self.order.append("publish")
        return SimpleNamespace(rc=0)


def test_refused_connection_is_not_reported_online():
    logs = []
    c = FakeClient()
    link = GuardianLink("t1", client=c, log=logs.append)
    link._on_connect(c, None, None, SimpleNamespace(is_failure=True, __str__=lambda s: "Not authorized"))
    assert c.pub == [] and c.subs == [] and "거절" in logs[0]


def test_stop_sends_offline_before_stopping_loop():
    c = FakeClient()
    GuardianLink("t1", client=c, log=lambda *_: None).stop()
    assert c.order == ["publish", "disconnect", "loop_stop"]


def test_trusted_only_with_account_or_local_broker():
    c = FakeClient()
    assert GuardianLink("t1", "broker.hivemq.com", client=c).trusted is False
    assert GuardianLink("t1", "broker.hivemq.com", username="u", password="p", client=c).trusted is True
    assert GuardianLink("t1", "localhost", client=c).trusted is True
