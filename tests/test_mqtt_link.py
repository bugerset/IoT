"""조각 13: 브로커 없이 가짜 paho 클라이언트로 토픽·LWT·끊김 처리 확인."""
import json
from types import SimpleNamespace

from agent.mqtt_link import ALERT_TEXT, GuardianLink
from tools.check_policy import load_all

TOOLS, _, POLICY = load_all()


class FakeClient:
    def __init__(self, rc=0):
        self.rc, self.pub, self.subs, self.will, self.auth = rc, [], [], None, None

    def username_pw_set(self, u, p): self.auth = (u, p)
    def will_set(self, topic, payload, qos, retain): self.will = (topic, payload, retain)
    def reconnect_delay_set(self, a, b): pass
    def subscribe(self, topic, qos): self.subs.append(topic)

    def publish(self, topic, payload, qos, retain=False):
        if self.rc == "raise":
            raise OSError("broker down")
        self.pub.append((topic, payload, retain))
        return SimpleNamespace(rc=self.rc)


def make(rc=0, **kw):
    c = FakeClient(rc)
    return GuardianLink("t1", client=c, log=lambda *_: None, **kw), c


def test_every_notify_reason_has_text():
    fn = next(t["function"] for t in TOOLS if t["function"]["name"] == "notify")
    assert set(ALERT_TEXT) == set(fn["parameters"]["properties"]["reason"]["enum"])


def test_lwt_auth_and_online_on_connect():
    link, c = make(username="u", password="p")
    assert c.will == ("aiot-hs/t1/guardian/status", "offline", True) and c.auth == ("u", "p")
    link._on_connect(c, None, None, 0)
    assert c.subs == ["aiot-hs/t1/guardian/ask"]
    assert c.pub == [("aiot-hs/t1/guardian/status", "online", True)]


def test_alert_payload():
    link, c = make()
    assert link.notify("fall_unresponsive", POLICY["notify_levels"]["fall_unresponsive"])
    topic, payload, _ = c.pub[0]
    msg = json.loads(payload)
    assert topic == "aiot-hs/t1/guardian/alert"
    assert (msg["reason"], msg["level"]) == ("fall_unresponsive", "emergency") and "사이렌" in msg["text"]


def test_asks_are_queued_from_paho_thread():
    link, c = make()
    for topic, text in [("aiot-hs/t1/guardian/ask", "지금 어때?"), ("aiot-hs/t1/guardian/ask", "  "),
                        ("aiot-hs/t1/guardian/alert", "x"), ("aiot-hs/t1/guardian/ask", "경보 꺼줘")]:
        link._on_message(c, None, SimpleNamespace(topic=topic, payload=text.encode()))
    assert link.asks() == ["지금 어때?", "경보 꺼줘"] and link.asks() == []
    link.reply("평온합니다")
    assert c.pub[-1][:2] == ("aiot-hs/t1/guardian/reply", "평온합니다")


def test_broker_down_never_raises():
    for rc in (4, "raise"):          # 4 = MQTT_ERR_NO_CONN
        link, _ = make(rc)
        assert link.notify("fall_check", "warning") is False
        assert link.reply("x") is False
