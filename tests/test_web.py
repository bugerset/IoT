"""시연 화면(agent/web.py): 상태 JSON, 명령 입력이 에이전트 명령 큐로 가는지."""
import json
import urllib.request

from agent.main import Agent
from agent.scene import Scene
from agent.serial_link import FakeArduino
from agent.web import Dashboard
from tests.test_agent import FakeLLM


def test_state_and_command_roundtrip():
    ard = FakeArduino()
    agent = Agent(FakeLLM(fail=True), ard, Scene(None, None, ard), log=lambda s: None)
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
        # 화면의 "시연 중지" → run_live 가 다음 tick 전에 멈춤
        import agent.main as m
        assert not dash.stopped.is_set()
        urllib.request.urlopen(urllib.request.Request(base + "/stop", data=b"", method="POST"))
        ticks = []
        m.run_live(agent, [], ticks=5, sleep=lambda s: ticks.append(s), stop=dash.stopped.is_set)
        assert dash.stopped.is_set() and ticks == []
    finally:
        srv.shutdown()


def test_screen_log_is_readable_and_command_gets_answer():
    from agent.web import pretty_answer, pretty_log
    assert pretty_log('14:05:36 실행 sound_buzzer {"pattern": "short"}') == "14:05:36 부저 확인음"
    assert pretty_log('14:05:36 실행 notify {"reason": "fall_check"}') == "14:05:36 보호자 알림: 쓰러짐 · 확인 중"
    assert pretty_log("14:05:36 LLM 실패: URLError: <urlopen error refused>") == "14:05:36 LLM 응답 없음 → 정책대로 실행"
    assert pretty_log("14:05:36 [답] 불을 껐습니다.") is None and pretty_log("14:05:36 보고 [fall_check] 정책대로") is None
    assert pretty_answer("[alarm_off] 정책대로 처리했습니다 (notify, set_led, sound_buzzer).").startswith("경보를 껐습니다")
    assert pretty_answer("[status] 낙상 none, 사람 1명, 허리 센서 연결, 밝음") == "지금 상태: 낙상 없음, 사람 1명, 허리 센서 연결, 밝음"

    ard = FakeArduino()
    agent = Agent(FakeLLM(fail=True), ard, Scene(None, None, ard), log=lambda s: None)
    dash = Dashboard(agent)
    srv = dash.serve(0)
    base = f"http://127.0.0.1:{srv.server_address[1]}"
    try:
        urllib.request.urlopen(urllib.request.Request(base + "/command", data="경보 꺼줘".encode(), method="POST"))
        assert [m["who"] for m in dash.state()["chat"]] == ["화면"]           # 답 오기 전에도 보낸 말이 보임
        for q in dash.pull():
            dash.answer(agent.handle_command(q))
        chat = dash.state()["chat"]
        assert chat[-1]["who"] == "답" and chat[-1]["text"].startswith("경보를 껐습니다")
    finally:
        srv.shutdown()
