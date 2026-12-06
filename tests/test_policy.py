# 경보 정책 검사기(tools/check_policy.py)의 테스트.
# 크게 세 가지를 본다: (1) 진짜 정책 파일이 통과하는지, (2) 정책을 일부러 망가뜨리면 검사기가
# 그 오류를 잡는지, (3) 장면 매칭·일관성·호출 접두어 함수가 기대대로 동작하는지.
# 오류 문장 전체가 아니라 "어느 규칙/함수/값이 언급됐는지"만 단언한다 (문구를 다듬어도 테스트가 안 깨지게).
import copy
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from tools.check_policy import (
    check,
    consistent_prefix,
    load_all,
    match_rule,
    pick_scene,
    rule_level,
    valid_scene,
)

# 저장소 맨 위 폴더 (이 파일은 tests/ 안이라 부모의 부모)
ROOT = Path(__file__).resolve().parent.parent
DOCS_TEXT = (ROOT / "docs" / "alarm-policy.md").read_text(encoding="utf-8")

Json = dict[str, Any]

TOOLS, SCENE_SCHEMA, POLICY = load_all(ROOT)


# 유효한 장면 하나를 만든다. 기본값은 "서 있는 사람 1명, 아무 일 없음"(normal 규칙에 걸림).
# 바꾸고 싶은 필드만 넘긴다. 예: scene(loud=True)
# 주의: lying_level·is_dark·confident 같은 계산 필드는 자동으로 안 맞춰 주므로 직접 같이 바꿔야 한다
def scene(**changes: Any) -> Json:
    base: Json = {
        "people": 1,
        "action": "normal",
        "conf": 0.0,
        "confident": False,
        "duration_s": 0,
        "posture": "standing",
        "lying_s": 0,
        "lying_level": "none",
        "fall_state": "none",
        "light": 800,
        "is_dark": False,
        "loud": False,
        "impact": False,
        "imu_lying": False,
        "wearable_ok": True,
        "ack": False,
    }
    return {**base, **changes}


# 자주 쓰는 장면 조각: 쓰러져 누워 있는 상태 / 화면 밖에서 착용 센서로만 쓰러짐이 잡힌 상태
FALLEN = {"posture": "lying", "fall_state": "fallen"}
OFFSCREEN = {"people": 0, "posture": "none", "fall_state": "fallen", "imu_lying": True}
LONG = {"lying_s": 12, "lying_level": "long"}
SHORT = {"lying_s": 5, "lying_level": "short"}
DARK = {"light": 100, "is_dark": True}

# (규칙 id, 그 규칙에 걸려야 하는 장면). 정책 파일의 규칙 순서와 같게 적었다.
RULE_SCENES = [
    ("fall_unresponsive", scene(**FALLEN, **LONG)),
    ("fall_acked", scene(**FALLEN, **LONG, ack=True)),
    ("fall_check", scene(**FALLEN, **SHORT)),
    ("fall_wait", scene(**FALLEN)),
    ("fall_recovered", scene(fall_state="recovered")),
    ("dark_noise", scene(**DARK, loud=True)),
    ("night_walk", scene(**DARK)),
    ("normal", scene()),
]


# 진짜 정책을 복사해서 mutate 로 일부러 망가뜨린 뒤 check 오류 목록을 돌려준다.
# deepcopy 를 하는 이유: 모듈 전역 TOOLS/POLICY 를 직접 고치면 다른 테스트가 오염된다
def broken(mutate: Callable[[list[Json], Json, Json], None]) -> list[str]:
    tools = copy.deepcopy(TOOLS)
    scene_schema = copy.deepcopy(SCENE_SCHEMA)
    policy = copy.deepcopy(POLICY)
    mutate(tools, scene_schema, policy)
    return check(tools, scene_schema, policy, DOCS_TEXT)


# id 로 장면 규칙 하나 찾기 (mutate 안에서 그 규칙만 고치려고)
def rule(policy: Json, rule_id: str) -> Json:
    return next(r for r in policy["scene_rules"] if r["id"] == rule_id)


# [진짜 파일 / 명령줄]
def test_real_files_pass_check() -> None:
    assert check(TOOLS, SCENE_SCHEMA, POLICY, DOCS_TEXT) == []


def test_cli_prints_ok_and_exits_zero() -> None:
    result = subprocess.run(
        [sys.executable, "-m", "tools.check_policy"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    assert result.stdout.startswith("OK: 도구 4개, 장면 규칙 8개, 명령 4개, 유효 장면 ")
    assert result.stdout.rstrip().endswith("개 검사")


# --root 로 임시 폴더에 정책을 복사한 뒤 일부러 망가뜨려서, 오류 출력과 종료코드 1을 확인.
# (진짜 tools/ 를 건드리지 않으려고 tmp_path 사용)
def test_cli_with_root_reports_errors_and_exits_one(tmp_path: Path) -> None:
    (tmp_path / "tools").mkdir()
    (tmp_path / "docs").mkdir()
    for name in ("schema.json", "scene_schema.json", "alarm_policy.json"):
        shutil.copy(ROOT / "tools" / name, tmp_path / "tools" / name)
    shutil.copy(ROOT / "docs" / "alarm-policy.md", tmp_path / "docs" / "alarm-policy.md")
    policy_path = tmp_path / "tools" / "alarm_policy.json"
    policy = json.loads(policy_path.read_text(encoding="utf-8"))
    policy["scene_rules"][0]["calls"][0]["name"] = "set_fan"
    policy_path.write_text(json.dumps(policy), encoding="utf-8")
    result = subprocess.run(
        [sys.executable, "-m", "tools.check_policy", "--root", str(tmp_path)],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 1
    assert "fall_unresponsive" in result.stdout
    assert "set_fan" in result.stdout


# [규칙 매칭] 각 규칙마다 그 규칙에 걸리는 장면이 하나씩 있다.
# 장면이 일관된지(valid_scene)도 같이 확인해서, 말이 안 되는 장면으로 통과하지 않게 한다.
@pytest.mark.parametrize(("rule_id", "case"), RULE_SCENES, ids=[r for r, _ in RULE_SCENES])
def test_each_rule_is_matched_by_its_scene(rule_id: str, case: Json) -> None:
    assert valid_scene(case, SCENE_SCHEMA, POLICY) == []
    assert match_rule(case, POLICY)["id"] == rule_id


# 경계 사례: 어둡고 시끄러운 곳에서 방금 쓰러졌으면 dark_noise 가 아니라 fall_wait.
# (fall_wait 가 dark_noise 앞에 있는 이유 -- 쓰러진 직후가 dark_noise 로 새지 않게)
def test_just_fallen_in_dark_noise_waits() -> None:
    case = scene(**FALLEN, light=100, is_dark=True, loud=True)
    assert valid_scene(case, SCENE_SCHEMA, POLICY) == []
    assert match_rule(case, POLICY)["id"] == "fall_wait"


# 카메라 밖(people=0)에서 쓰러져 오래 응답이 없어도 별도 규칙 없이 fall_unresponsive
def test_offscreen_long_fall_without_ack_is_fall_unresponsive() -> None:
    case = scene(**OFFSCREEN, **LONG)
    assert valid_scene(case, SCENE_SCHEMA, POLICY) == []
    assert match_rule(case, POLICY)["id"] == "fall_unresponsive"


# 응답(ack)이 없으면 시끄러워도 fall_unresponsive
def test_fallen_long_loud_is_still_unresponsive() -> None:
    case = scene(**FALLEN, **LONG, loud=True)
    assert valid_scene(case, SCENE_SCHEMA, POLICY) == []
    assert match_rule(case, POLICY)["id"] == "fall_unresponsive"


# [경보 수준] 규칙 -> 첫 notify 사유의 수준. notify 가 없는 규칙(fall_wait, normal)은 none
@pytest.mark.parametrize(
    ("rule_id", "level"),
    [
        ("fall_unresponsive", "emergency"),
        ("fall_acked", "info"),
        ("fall_check", "warning"),
        ("fall_wait", "none"),
        ("fall_recovered", "info"),
        ("dark_noise", "info"),
        ("night_walk", "none"),
        ("normal", "none"),
    ],
)
def test_rule_level(rule_id: str, level: str) -> None:
    assert rule_level(rule(POLICY, rule_id), POLICY) == level


# [여러 사람] pick_scene: 사람별 장면 중 쓸 장면 하나
# 한 명이 막 쓰러져(fall_wait, 호출 없음) 있어도 다른 사람의 dark_noise(info)가 가려지면 안 된다
def test_pick_scene_prefers_higher_level_over_earlier_rule() -> None:
    just_fallen = scene(**FALLEN)
    noisy_dark = scene(**DARK, loud=True)
    assert match_rule(just_fallen, POLICY)["id"] == "fall_wait"
    assert match_rule(noisy_dark, POLICY)["id"] == "dark_noise"
    assert pick_scene([just_fallen, noisy_dark], POLICY) is noisy_dark


# 수준이 같으면(둘 다 info) 규칙 목록에서 앞선 fall_acked 쪽. 순서를 뒤집어도 같다
def test_pick_scene_same_level_prefers_earlier_rule() -> None:
    acked = RULE_SCENES[1][1]
    recovered = RULE_SCENES[4][1]
    assert pick_scene([recovered, acked], POLICY) is acked
    assert pick_scene([acked, recovered], POLICY) is acked


# 한 명이면 그 장면
def test_pick_scene_single_scene() -> None:
    only = scene(**DARK)
    assert pick_scene([only], POLICY) is only


def test_pick_scene_empty_list_raises() -> None:
    with pytest.raises(ValueError):
        pick_scene([], POLICY)


# [정책을 망가뜨리면 잡히는지] 아래는 모두 broken() 으로 한 군데만 고친 뒤,
# 오류 목록에 "그 규칙 id + 문제된 값"이 같이 나오는지 본다.
# 없는 함수(set_fan) 호출
def test_unknown_function_name() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rule(policy, "fall_acked")["calls"][1]["name"] = "set_fan"

    errors = broken(mutate)
    assert any("fall_acked" in e and "set_fan" in e for e in errors)


# 인자 값이 enum 밖
def test_argument_outside_enum() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rule(policy, "fall_check")["calls"][1]["arguments"]["mode"] = "disco"

    errors = broken(mutate)
    assert any("fall_check" in e and "set_led" in e for e in errors)


# 필수 인자 빠짐
def test_missing_argument() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rule(policy, "fall_recovered")["calls"][0]["arguments"] = {}

    errors = broken(mutate)
    assert any("fall_recovered" in e and "notify" in e for e in errors)


# 스키마에 없는 인자 추가
def test_extra_argument() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rule(policy, "dark_noise")["calls"][1]["arguments"]["brightness"] = 5

    errors = broken(mutate)
    assert any("dark_noise" in e and "set_led" in e for e in errors)


# 같은 함수를 두 번 호출
def test_same_function_twice() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        calls = rule(policy, "dark_noise")["calls"]
        calls.append({"name": "set_led", "arguments": {"mode": "off"}})

    errors = broken(mutate)
    assert any("dark_noise" in e and "set_led" in e for e in errors)


# 호출 순서 위반 (notify 가 set_led 보다 먼저여야 함)
def test_set_led_before_notify() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        calls = policy["commands"][0]["calls"]
        calls[0], calls[1] = calls[1], calls[0]

    errors = broken(mutate)
    assert any("alarm_off" in e and "notify" in e for e in errors)


# notify 사유 enum 과 notify_levels 표의 불일치: 표에 빠짐 / 표에 남는 키 / 허용 안 되는 수준값
def test_notify_levels_missing_a_reason() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        del policy["notify_levels"]["dark_noise"]

    errors = broken(mutate)
    assert any("notify_levels" in e and "dark_noise" in e for e in errors)


def test_notify_levels_with_extra_key() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        policy["notify_levels"]["smoke"] = "warning"

    errors = broken(mutate)
    assert any("notify_levels" in e and "smoke" in e for e in errors)


def test_notify_level_value_outside_allowed() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        policy["notify_levels"]["fall_check"] = "panic"

    errors = broken(mutate)
    assert any("fall_check" in e and "panic" in e for e in errors)


# when 이 장면 스키마와 안 맞음: 없는 필드 / enum 밖의 값 / in 목록 속 enum 밖의 값
def test_when_with_unknown_field() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rule(policy, "dark_noise")["when"]["temperature"] = 30

    errors = broken(mutate)
    assert any("dark_noise" in e and "temperature" in e for e in errors)


def test_when_with_value_outside_enum() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rule(policy, "dark_noise")["when"]["action"] = "kick"

    errors = broken(mutate)
    assert any("dark_noise" in e and "kick" in e for e in errors)


def test_when_in_list_with_value_outside_enum() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rule(policy, "fall_check")["when"]["lying_level"] = {"in": ["short", "medium"]}

    errors = broken(mutate)
    assert any("fall_check" in e and "medium" in e for e in errors)


# 무조건 규칙(when {})은 마지막에만. 중간에 오는 경우와 마지막이 조건부인 경우 둘 다
def test_unconditional_rule_not_last() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rules = policy["scene_rules"]
        rules.insert(0, rules.pop())

    errors = broken(mutate)
    assert any("normal" in e for e in errors)


def test_last_rule_not_unconditional() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rule(policy, "normal")["when"] = {"loud": False}

    errors = broken(mutate)
    assert any("normal" in e for e in errors)


# 가려진 규칙 검사: 앞에 넓은 규칙(어두우면 전부)을 끼우면 dark_noise 가 한 번도 안 뽑힌다.
# ("가려" 는 오류 문장의 "가려져" 일부)
def test_shadowing_rule_inserted_before_dark_noise() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        index = policy["scene_rules"].index(rule(policy, "dark_noise"))
        policy["scene_rules"].insert(
            index, {"id": "any_dark", "when": {"is_dark": True}, "calls": [], "why": "가림"}
        )

    errors = broken(mutate)
    assert any("dark_noise" in e and "가려" in e for e in errors)


# 순서 바꾸기도 마찬가지: fall_wait 를 fall_check 앞으로 보내면 fall_check 가 가려진다
def test_swapping_order_hides_a_rule() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        rules = policy["scene_rules"]
        i, j = rules.index(rule(policy, "fall_check")), rules.index(rule(policy, "fall_wait"))
        rules[i], rules[j] = rules[j], rules[i]

    errors = broken(mutate)
    assert any("fall_check" in e and "가려" in e for e in errors)


# 규칙·명령을 통틀어 id 가 겹치면 오류 (여기선 명령 id 를 규칙 id 와 같게 바꿈)
def test_duplicate_id() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        policy["commands"][1]["id"] = "dark_noise"

    errors = broken(mutate)
    assert any("dark_noise" in e and "나옵니다" in e for e in errors)


# 문서에 `id` 가 백틱으로 적혀 있지 않으면 오류. 문서 본문에서 백틱만 지워서 만든다.
def test_id_missing_from_docs() -> None:
    docs_text = DOCS_TEXT.replace("`fall_wait`", "fall_wait")
    errors = check(TOOLS, SCENE_SCHEMA, POLICY, docs_text)
    assert any("fall_wait" in e for e in errors)


def test_command_id_missing_from_docs() -> None:
    docs_text = DOCS_TEXT.replace("`led_off`", "led_off")
    errors = check(TOOLS, SCENE_SCHEMA, POLICY, docs_text)
    assert any("led_off" in e for e in errors)


# 도구 형식 검사: 이름 중복 / parameters 가 올바른 JSON Schema 가 아님
def test_duplicate_tool_name() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        tools.append(copy.deepcopy(tools[2]))

    errors = broken(mutate)
    assert any("set_led" in e and "중복" in e for e in errors)


def test_tool_parameters_not_valid_json_schema() -> None:
    def mutate(tools: list[Json], schema: Json, policy: Json) -> None:
        tools[3]["function"]["parameters"]["type"] = "banana"

    errors = broken(mutate)
    assert any("sound_buzzer" in e for e in errors)


# [장면 일관성] 모순 없는 장면은 오류 0개.
# people=0 이면서 fallen 은 허용 (사람을 놓쳐도 fallen 을 유지하기 때문)
def test_valid_scene_accepts_consistent_scenes() -> None:
    cases = [
        scene(),
        scene(people=0, posture="none"),
        scene(people=0, posture="none", fall_state="fallen", **SHORT),
        scene(posture="sitting", fall_state="recovered"),
        scene(people=0, posture="none", fall_state="recovered"),
        scene(fall_state="fallen", imu_lying=True, **SHORT),
        scene(**FALLEN, **SHORT, ack=True, wearable_ok=False),
    ]
    for case in cases:
        assert valid_scene(case, SCENE_SCHEMA, POLICY) == []


# 모순되는 장면은 오류가 하나 이상. 케이스 순서대로:
# 사람 0명인데 동작 있음 / 사람 0명인데 자세 있음 / fallen 인데 서 있음 /
# 누운 시간과 lying_level 불일치(2개) / light 와 is_dark 불일치(2개) / conf 와 confident 불일치 /
# recovered 인데 누워 있음 / 서 있는데 lying_s 가 0 아님 / 스키마에 없는 필드 /
# 착용 센서가 끊겼는데 impact, imu_lying / fallen 이 아닌데 ack / lying_level 이 none 인데 ack /
# 사람 없는 recovered 인데 imu_lying
@pytest.mark.parametrize(
    "case",
    [
        scene(people=0, posture="none", action="fall"),
        scene(people=0, posture="standing"),
        scene(fall_state="fallen", posture="standing"),
        scene(posture="lying", lying_s=12, lying_level="short"),
        scene(posture="lying", lying_s=1, lying_level="long"),
        scene(light=100, is_dark=False),
        scene(light=800, is_dark=True),
        scene(conf=0.9, confident=False),
        scene(fall_state="recovered", posture="lying"),
        scene(posture="standing", lying_s=5, lying_level="short"),
        {**scene(), "temperature": 20},
        scene(wearable_ok=False, impact=True),
        scene(wearable_ok=False, imu_lying=True),
        scene(ack=True),
        scene(**FALLEN, ack=True),
        scene(fall_state="recovered", people=0, posture="none", imu_lying=True),
    ],
)
def test_valid_scene_rejects_contradictions(case: Json) -> None:
    assert valid_scene(case, SCENE_SCHEMA, POLICY) != []


# 필수 필드가 빠져도 오류
def test_valid_scene_rejects_missing_field() -> None:
    case = scene()
    del case["loud"]
    assert valid_scene(case, SCENE_SCHEMA, POLICY) != []


# [호출 접두어] consistent_prefix: 지금까지 부른 호출이 정책 정답의 앞부분인지
GET_SCENE = {"name": "get_scene", "arguments": {}}
NOTIFY_UNRESPONSIVE = {"name": "notify", "arguments": {"reason": "fall_unresponsive"}}


# 이벤트는 get_scene 을 코드가 먼저 넣으므로, get_scene 뒤에 fall_unresponsive 규칙이 이어지는 것도 앞부분이다
def test_consistent_prefix_of_scene_rule_after_get_scene() -> None:
    calls = [
        GET_SCENE,
        NOTIFY_UNRESPONSIVE,
        {"name": "set_led", "arguments": {"mode": "blink_fast"}},
    ]
    assert consistent_prefix(calls, POLICY) is True


# 이름은 맞아도 인자가 다르면(set_led on 은 fall_unresponsive 의 blink_fast 가 아님) 거부
def test_consistent_prefix_rejects_wrong_argument() -> None:
    calls = [NOTIFY_UNRESPONSIVE, {"name": "set_led", "arguments": {"mode": "on"}}]
    assert consistent_prefix(calls, POLICY) is False


# 아직 아무것도 안 불렀으면 어떤 정답의 앞부분이기도 하다
def test_consistent_prefix_of_empty_list() -> None:
    assert consistent_prefix([], POLICY) is True


# 사용자 명령(alarm_off)의 앞부분도 인정
def test_consistent_prefix_of_alarm_off() -> None:
    calls = [
        {"name": "notify", "arguments": {"reason": "alarm_cleared"}},
        {"name": "set_led", "arguments": {"mode": "off"}},
    ]
    assert consistent_prefix(calls, POLICY) is True
