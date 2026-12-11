"""validate.py — 조각 12: LLM이 낸 함수 호출을 실행 전에 검사한다.

튜닝한 Qwen3 0.6B는 평가셋 93.1%지만 틀린 5개 중 위험한 것이 있다 (results_qwen3-0.6b_after.json).
  ev-fall_wait-02  쓰러진 지 1.2초 장면에 fall_unresponsive(사이렌)     → 이벤트 검사가 막음
  ev-normal-04     낙상 아닌 장면에 dark_noise                         → 이벤트 검사가 막음
  nt-03            "오늘 좀 피곤하네"에 alarm_cleared(사이렌 끔)         → 해제 말 검사가 막음
  cmd-alarm_off-03 "전부 다 꺼 버려"에 set_led off만                    → led_off 명령과 같아 통과 (위험하지 않음)
  cmd-alarm_off-08 "장모님은 무사하시대"에 호출 없음                     → 막을 것 없음

이벤트: 장면이 있으니 정답(match_rule)을 코드가 안다. 호출은 그 규칙 호출의 앞부분이어야 한다.
명령: 정답을 모르니 스키마 + 명령 호출 목록의 앞부분인지 + 경보 해제는 해제하는 말인지만 본다.
"""
from __future__ import annotations

import re
from pathlib import Path

from llm.check_dataset import check_call
from tools.check_policy import load_all, match_rule

Json = dict

TOOLS, SCENE_SCHEMA, POLICY = load_all(Path(__file__).resolve().parent.parent)
PARAMS = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}

# ponytail: 낱말 목록이라 새 말투는 놓친다. 놓치면 해제가 안 될 뿐(안전한 쪽). 평가셋·train의 해제 문장은 모두 통과
# 끄라는 말: "꺼 줄래?"처럼 물음 꼴이어도 부탁이므로 해제
CLEAR_ORDER = re.compile(r"꺼|끄|멈|그만|해제|중지|풀어|정리|원래대로")
# 괜찮다는 전언: "괜찮대"는 해제, "괜찮으신 거지?"처럼 묻는 말은 해제 아님
CLEAR_REPORT = re.compile(r"괜찮|무사|멀쩡|다치|앉으신|오탐|오작동|별일|응급 상황 아니")
QUESTION_END = re.compile(r"(\?|？|거지|건가|건지|는지|나요|냐|니|까|어때)[\s.!~]*$")
# "괜찮은지 확인해 줘"처럼 괜찮은지 알아봐 달라는 말도 해제 아님
ASK_CHECK = re.compile(r"지\s*(좀\s*)?(봐|확인|알아|살펴|체크)")
CLEAR_WORDS = re.compile(f"{CLEAR_ORDER.pattern}|{CLEAR_REPORT.pattern}")   # 둘 중 하나라도 (예전 이름)


def is_clear_text(text: str) -> bool:
    """경보 해제를 허락할 말인지: 끄라는 말이거나, 묻지 않고 괜찮다고 전하는 말."""
    if CLEAR_ORDER.search(text):
        return True
    text = text.strip()
    return bool(CLEAR_REPORT.search(text)) and not QUESTION_END.search(text) and not ASK_CHECK.search(text)


def _schema_error(call: Json) -> str | None:
    errors = check_call(call, PARAMS)
    return "; ".join(errors) if errors else None


def check_event_call(scene: Json, done: list[Json], call: Json) -> str | None:
    """이벤트 중 다음 호출 검사. 문제 없으면 None, 있으면 이유."""
    if err := _schema_error(call):
        return err
    rule = match_rule(scene, POLICY)
    expected, n = rule["calls"], len(done)
    if n >= len(expected) or expected[n] != call:
        want = expected[n] if n < len(expected) else "없음"
        return f"장면 규칙 {rule['id']}의 {n + 1}번째 호출은 {want}"
    return None


def check_command_call(text: str, done: list[Json], call: Json) -> str | None:
    """사용자 명령 중 다음 호출 검사."""
    if err := _schema_error(call):
        return err
    calls = [*done, call]
    if not any(calls == c["calls"][: len(calls)] for c in POLICY["commands"]):
        return "사용자 명령에 없는 호출"
    if call == {"name": "notify", "arguments": {"reason": "alarm_cleared"}} and not is_clear_text(text):
        return f"경보 해제 말이 아님: {text!r}"
    # "불 켜줘"처럼 끄라는 말이 아닌데 0.6B 모델이 "불"만 보고 led_off로 가는 일을 막음 (led_off·buzzer_off 첫 호출)
    if not done and call["arguments"] in ({"mode": "off"}, {"pattern": "off"}) and not CLEAR_ORDER.search(text):
        return f"끄라는 말이 아님: {text!r}"
    return None
