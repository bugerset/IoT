"""조각 14 측정 스크립트: 가짜 LLM·Arduino로 표가 만들어지고, 정상 경로와 정책 대체 경로를 구분하는지."""
import importlib.util
import json
import time
from pathlib import Path

from agent.serial_link import FakeArduino
from agent.validate import POLICY
from llm.fc_eval import Reply
from tests.test_agent import FakeLLM
from tools.check_policy import match_rule

spec = importlib.util.spec_from_file_location("measure_loop", Path("scripts/measure_loop.py"))
ml = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ml)


class PolicyLLM:
    """잘 튜닝된 모델 흉내: 장면을 보고 정책 호출을 하나씩, 끝나면 보고. 요청마다 5 ms."""

    def ask(self, messages):
        time.sleep(0.005)
        scene = json.loads(messages[3]["content"])
        calls = match_rule(scene, POLICY)["calls"]
        done = (len(messages) - 4) // 2
        if done < len(calls):
            return Reply((calls[done]["name"], calls[done]["arguments"]), 0, "", None, "stop")
        return Reply(None, 0, "보고했습니다", None, "stop")


def test_events_normal_path_counts_requests_and_buzzer():
    r = ml.measure_events(PolicyLLM(), FakeArduino(), ["fall_check", "dark_noise"], n=3)
    fc = r["fall_check"]
    assert fc["policy_fallback"] == 0 and fc["llm_requests"]["mean"] == 4      # notify·LED·부저 + 보고
    assert fc["to_buzzer_ms"]["mean"] >= 15 and fc["total_ms"]["mean"] >= fc["to_buzzer_ms"]["mean"]
    assert r["dark_noise"]["to_buzzer_ms"]["n"] == 0                          # 부저 없는 규칙


def test_events_llm_down_is_counted_as_fallback():
    r = ml.measure_events(FakeLLM(fail=True), FakeArduino(), ["fall_unresponsive"], n=3)
    assert r["fall_unresponsive"]["policy_fallback"] == 3


def test_main_writes_report(tmp_path, capsys):
    out = tmp_path / "r.json"
    ml.main(["--fake-arduino", "--imu-name", "", "--url", "http://127.0.0.1:9", "--n", "2", "--out", str(out)])
    r = json.loads(out.read_text())
    assert set(r["events"]) == set(ml.RULES) and r["serial"]["n"] == 2
    assert "| fall_check |" in capsys.readouterr().out
