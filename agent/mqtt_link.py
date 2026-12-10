"""mqtt_link.py — 조각 13: 보호자 폰 ↔ Jetson MQTT (12주차 Lab2 방식, paho-mqtt v2).

  aiot-hs/<팀>/guardian/alert   Jetson → 폰   notify 한 번마다 {"reason","level","text","ts"} (QoS 1)
  aiot-hs/<팀>/guardian/ask     폰 → Jetson   "지금 어때?", "경보 꺼줘" 같은 말 (평문)
  aiot-hs/<팀>/guardian/reply   Jetson → 폰   질문에 대한 에이전트의 답 (평문)
  aiot-hs/<팀>/guardian/status  online / offline (retain, offline 은 LWT)

브로커가 끊겨도 현장 경보 루프는 멈추지 않는다: 보내기 실패는 로그만 남기고 삼킨다 (FAQ Q3).
paho 는 자체 스레드에서 콜백을 부르므로 ask 는 큐에 넣고, 에이전트 루프가 asks() 로 꺼내 처리한다.

  python -m agent.mqtt_link --team fallcare --host broker.hivemq.com --test   # 시험 알림 1건 + ask 출력
"""
from __future__ import annotations

import argparse
import json
import queue
import secrets
import time

LOCAL_HOSTS = ("localhost", "127.0.0.1", "::1")
NO_CONN = 4   # paho MQTT_ERR_NO_CONN: 연결이 끊긴 동안. QoS 1 이라 paho 가 쌓아 두고 다시 연결되면 보낸다

ALERT_TEXT = {
    "fall_unresponsive": "쓰러진 뒤 10초 넘게 응답이 없어 사이렌을 울렸습니다. 바로 확인해 주세요.",
    "fall_check": "쓰러짐이 감지되어 괜찮은지 확인 중입니다.",
    "fall_acked": "쓰러졌지만 착용자가 괜찮다고 응답했습니다.",
    "fall_recovered": "쓰러졌던 분이 다시 일어났습니다.",
    "dark_noise": "어두운 곳에서 큰 소리가 나서 불을 켰습니다.",
    "alarm_cleared": "경보를 해제했습니다.",
}


class GuardianLink:
    def __init__(self, team: str, host: str = "localhost", port: int = 1883,
                 username: str | None = None, password: str | None = None, client=None, log=print):
        base = f"aiot-hs/{team}/guardian"
        self.topic = {k: f"{base}/{k}" for k in ("alert", "ask", "reply", "status")}
        self.log = log
        self._asks: queue.Queue[str] = queue.Queue()
        if client is None:
            import paho.mqtt.client as mqtt          # 테스트에는 paho 가 필요 없게
            client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2, client_id=f"jetson-{team}-{secrets.token_hex(3)}")   # 같은 팀 이름으로 두 개를 띄워도 서로 끊지 않게
        self.c = client
        if username:
            self.c.username_pw_set(username, password)
        self.c.will_set(self.topic["status"], "offline", qos=1, retain=True)
        self.c.on_connect = self._on_connect
        self.c.on_message = self._on_message
        self.c.reconnect_delay_set(1, 16)
        self.host, self.port = host, port
        # 계정이 있거나 Jetson 안의 브로커면 보호자 명령(경보 해제 등)을 믿는다. 아니면 상태 질문만 (main.build_live)
        self.trusted = bool(username) or host in LOCAL_HOSTS

    def start(self) -> None:
        """비동기 연결: 브로커가 없어도 바로 돌아오고 paho 가 뒤에서 재연결한다."""
        self.c.connect_async(self.host, self.port, keepalive=30)
        self.c.loop_start()

    def stop(self) -> None:
        self._publish("status", "offline", retain=True)
        self.c.disconnect()          # loop 를 멈추기 전에 끊어야 offline 이 실제로 나간다
        self.c.loop_stop()

    def _on_connect(self, client, userdata, flags, reason_code, properties=None):
        if getattr(reason_code, "is_failure", reason_code != 0):     # 계정 틀림 등으로 거절
            self.log(f"[mqtt] 연결 거절 {self.host}:{self.port} ({reason_code})")
            return
        client.subscribe(self.topic["ask"], qos=1)               # 재연결 때마다 다시 구독
        self._publish("status", "online", retain=True)
        self.log(f"[mqtt] 연결됨 {self.host}:{self.port} ({reason_code})")

    def _on_message(self, client, userdata, msg):
        text = msg.payload.decode("utf-8", "replace").strip()
        if msg.topic == self.topic["ask"] and text:
            self._asks.put(text)

    def _publish(self, kind: str, payload: str, retain: bool = False) -> bool:
        try:
            info = self.c.publish(self.topic[kind], payload, qos=1, retain=retain)
            ok = info.rc == 0
        except Exception as e:                                     # 어떤 실패도 현장 루프로 올리지 않음
            ok, info = False, e
        if not ok and getattr(info, "rc", None) == NO_CONN:
            self.log(f"[mqtt] 연결 끊김: {kind}는 다시 연결되면 보냄 (알림의 ts로 실제 시각 확인)")
        elif not ok:
            self.log(f"[mqtt] {kind} 보내기 실패: {getattr(info, 'rc', info)}")
        return ok

    def notify(self, reason: str, level: str) -> bool:
        """Agent(notify=link.notify) 로 꽂는다."""
        msg = {"reason": reason, "level": level, "text": ALERT_TEXT.get(reason, reason), "ts": round(time.time())}
        return self._publish("alert", json.dumps(msg, ensure_ascii=False))

    def reply(self, text: str) -> bool:
        return self._publish("reply", text)

    def asks(self) -> list[str]:
        """쌓인 보호자 질문을 모두 꺼낸다 (에이전트 루프에서 부름)."""
        out = []
        while True:
            try:
                out.append(self._asks.get_nowait())
            except queue.Empty:
                return out


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--team", required=True)
    p.add_argument("--host", default="localhost")
    p.add_argument("--port", type=int, default=1883)
    p.add_argument("--user")
    p.add_argument("--password")
    p.add_argument("--test", action="store_true", help="시험 알림 1건을 보내고 들어오는 ask 를 출력")
    a = p.parse_args()
    link = GuardianLink(a.team, a.host, a.port, a.user, a.password)
    link.start()
    time.sleep(2)
    if a.test:
        link.notify("fall_check", "warning")
    print(f"[mqtt] {link.topic['ask']} 로 질문을 보내 보세요 (Ctrl+C 종료)")
    try:
        while True:
            for text in link.asks():
                print(f"[ask] {text}")
                link.reply(f"받았습니다: {text}")
            time.sleep(0.2)
    except KeyboardInterrupt:
        link.stop()


if __name__ == "__main__":
    main()
