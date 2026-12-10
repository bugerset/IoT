"""시연 화면(agent/web.py): 상태 JSON, 명령 입력이 에이전트 명령 큐로 가는지."""
import json
import urllib.request

from agent.main import Agent
from agent.scene import Scene
from agent.serial_link import FakeArduino
from agent.web import Dashboard
from llm.fc_eval import RequestFailed


# 서버가 꺼진 상황의 LLM (ask가 항상 RequestFailed)
class FakeLLM:
    def ask(self, messages):
        raise RequestFailed("서버 꺼짐")


def test_state_and_command_roundtrip():
    ard = FakeArduino()
    agent = Agent(FakeLLM(), ard, Scene(None, None, ard), log=lambda s: None)
    agent.tick()
    dash = Dashboard(agent)
    dash.alert("fall_check", "warning")
    srv = dash.serve(0)                                    # 빈 포트
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        assert "낙상 돌봄" in urllib.request.urlopen(base + "/").read().decode()
        s = json.load(urllib.request.urlopen(base + "/state"))
        assert (s["rule"], s["level"], s["camera"]) == ("normal", "none", False)
        assert s["alerts"][0]["text"] == "쓰러짐 · 확인 중"
        urllib.request.urlopen(urllib.request.Request(base + "/command", data="경보 꺼줘".encode(), method="POST"))
        assert dash.pull() == ["경보 꺼줘"] and dash.pull() == []
    finally:
        srv.shutdown()
