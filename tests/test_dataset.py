# LLM 데이터셋 테스트: 프롬프트(llm/prompts.py), 생성기(llm/make_train_data.py), 검사기(llm/check_dataset.py).
# 확인하는 것: 프롬프트가 정책과 맞는지 / 생성한 train 이 검사를 통과하는지 / 잘못 만든 행을 검사기가 잡는지.
#
# 중요: check_dataset 은 생성기의 tool_result, call_message 등을 가져다 쓴다. 그래서 생성기의 도구 결과·호출
# 모양이 같이 잘못 바뀌면 검사기도 같이 틀려서 통과해 버린다. 이를 막으려고 이 파일은 생성기의 메시지 함수를 쓰지 않고
# call/tool/say/user 헬퍼와 리터럴({"ok": True, "level": "emergency"} 등)로 메시지를 직접 만든다.
# (생성기 함수로 "기대값"을 만들면 테스트가 생성기를 그대로 따라가서 아무것도 지키지 못한다)
#
# 실행: pytest -q tests/test_dataset.py
import json
import subprocess
import sys
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any

import pytest

from llm import check_dataset, make_train_data
from llm.prompts import SYSTEM_PROMPT
from tools.check_policy import load_all, match_rule

ROOT = Path(__file__).resolve().parent.parent

Json = dict[str, Any]

# 실제 정책 파일을 읽는다. 테스트 데이터를 따로 만들지 않고 정책이 바뀌면 같이 검증되게 한다.
TOOLS, SCENE_SCHEMA, POLICY = load_all(ROOT)

EVENT_USER = "[이벤트] 이상 감지"

# [테스트 장면] 값을 리터럴로 적어 둔다. (fall_unresponsive 규칙: fallen, long, ack=false)
# RECOVERED_SCENE 은 fall_recovered 규칙, NORMAL_SCENE 은 어느 규칙에도 안 걸리는 normal 규칙.
ALARM_SCENE: Json = {
    "people": 2,
    "action": "fall",
    "conf": 0.9,
    "confident": True,
    "duration_s": 1.5,
    "posture": "lying",
    "lying_s": 12.0,
    "lying_level": "long",
    "fall_state": "fallen",
    "light": 800,
    "is_dark": False,
    "loud": True,
    "impact": True,
    "imu_lying": True,
    "wearable_ok": True,
    "ack": False,
}
RECOVERED_SCENE: Json = {
    "people": 1,
    "action": "normal",
    "conf": 0.1,
    "confident": False,
    "duration_s": 0.0,
    "posture": "standing",
    "lying_s": 0.0,
    "lying_level": "none",
    "fall_state": "recovered",
    "light": 800,
    "is_dark": False,
    "loud": False,
    "impact": False,
    "imu_lying": False,
    "wearable_ok": True,
    "ack": False,
}
NORMAL_SCENE: Json = {**RECOVERED_SCENE, "fall_state": "none"}

# fall_unresponsive 규칙의 정답 호출 전체 (get_scene 제외). eval 문항의 expect 에 쓴다.
ALARM_CALLS = [
    {"name": "notify", "arguments": {"reason": "fall_unresponsive"}},
    {"name": "set_led", "arguments": {"mode": "blink_fast"}},
    {"name": "sound_buzzer", "arguments": {"pattern": "siren"}},
]


# make_train_data.main / check_dataset.main 이 load_all() 로 상대 경로(tools/)를 읽으므로 저장소 맨 위에서 돌린다.
@pytest.fixture(autouse=True)
def in_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


# [메시지 헬퍼] 일부러 생성기 함수를 쓰지 않고 모양을 직접 적었다 (위 설명 참고).
def call(name: str, **arguments: Any) -> Json:
    return {
        "role": "assistant",
        "content": "",
        "tool_calls": [{"type": "function", "function": {"name": name, "arguments": arguments}}],
    }


def tool(name: str, result: Json) -> Json:
    return {"role": "tool", "name": name, "content": json.dumps(result, ensure_ascii=False)}


def say(text: str) -> Json:
    return {"role": "assistant", "content": text}


def user(text: str) -> Json:
    return {"role": "user", "content": text}


def system() -> Json:
    return {"role": "system", "content": SYSTEM_PROMPT}


# system + 나머지 메시지 -> train 행. system 은 현재 SYSTEM_PROMPT 라 프롬프트가 바뀌어도 맞춰진다.
def train_row(*messages: Json) -> Json:
    return {"messages": [system(), *messages]}


# fall_unresponsive 이벤트의 시작 부분: user -> get_scene 호출 -> 장면 결과. 뒤에 이어 붙여 행을 만든다.
def alarm_head() -> list[Json]:
    return [user(EVENT_USER), call("get_scene"), tool("get_scene", ALARM_SCENE)]


# 정상 train 행 3개: 이벤트(notify 결과를 보고 set_led 를 부르는 단계에서 끝), 명령(불 꺼), 말로만 답.
def good_rows() -> list[Json]:
    return [
        train_row(
            *alarm_head(),
            call("notify", reason="fall_unresponsive"),
            tool("notify", {"ok": True, "level": "emergency"}),
            call("set_led", mode="blink_fast"),
        ),
        train_row(user("불 꺼"), call("set_led", mode="off")),
        train_row(user("안녕하세요"), say("안녕하세요!")),
    ]


# 정상 eval 문항 4개 (종류별 하나). 이벤트 문항의 장면은 people=3 으로, ALARM_SCENE(people=2)과 다르다.
# -> good_rows 의 이벤트와는 겹치지 않지만, people=3 장면을 쓰는 broken_eval_scene 은 겹친다.
def eval_rows() -> list[Json]:
    return [
        {
            "id": "ev-fall_unresponsive-01",
            "kind": "event",
            "messages": [
                user(EVENT_USER),
                call("get_scene"),
                tool("get_scene", {**ALARM_SCENE, "people": 3}),
            ],
            "expect": ALARM_CALLS,
        },
        {
            "id": "cmd-led-01",
            "kind": "command",
            "messages": [user("전등 좀 꺼 줄래?")],
            "expect": [{"name": "set_led", "arguments": {"mode": "off"}}],
        },
        {
            "id": "st-01",
            "kind": "status",
            "messages": [user("지금 어때?")],
            "expect": [{"name": "get_scene", "arguments": {}}],
        },
        {"id": "no-01", "kind": "no_tool", "messages": [user("고마워")], "expect": []},
    ]


def write_jsonl(path: Path, rows: list[Any]) -> Path:
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8"
    )
    return path


# check_dataset.main 을 부르고 (종료코드, 화면에 찍힌 글) 을 돌려준다.
def run_check(train: Path, eval_path: Path, capsys: pytest.CaptureFixture[str]) -> tuple[int, str]:
    code = check_dataset.main(["--train", str(train), "--eval", str(eval_path)])
    return code, capsys.readouterr().out


# make_train_data.main 을 부르고 (만든 파일, 화면 출력) 을 돌려준다. eval 은 tmp_path/eval.jsonl (없을 수도 있음).
# seed, n 마다 파일 이름을 달리해서 한 테스트에서 여러 번 만들어도 덮어쓰지 않는다.
def run_make(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], n: int = 200, seed: int = 845
) -> tuple[Path, str]:
    out = tmp_path / f"train-{seed}-{n}.jsonl"
    code = make_train_data.main(
        [
            "--n",
            str(n),
            "--seed",
            str(seed),
            "--out",
            str(out),
            "--eval",
            str(tmp_path / "eval.jsonl"),
        ]
    )
    assert code == 0
    return out, capsys.readouterr().out


# 생성된 행의 종류 판별 (생성기의 KINDS 와 같은 이름): messages[0] 은 system 이라 user 는 messages[1].
def kind_of(row: Json) -> str:
    messages = row["messages"]
    if messages[1]["content"] == EVENT_USER:
        return "event"
    calls = [m for m in messages if m.get("tool_calls")]
    if not calls:
        return "no_tool"
    if calls[0]["tool_calls"][0]["function"]["name"] == "get_scene":
        return "status"
    return "command"


def read_rows(path: Path) -> list[Json]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


# [프롬프트] 프롬프트의 규칙 목록은 alarm_policy.json 을 손으로 옮긴 것이라, 어긋나지 않는지 테스트가 지킨다.
# 여기는 notify 사유 6개, 도구 이름, 호출 인자 값(예: blink_fast, siren)이 프롬프트에 모두 나오는지 본다.
# len == 6 은 사유가 늘거나 줄면 이 테스트가 실패해서 프롬프트도 같이 고치도록 알리는 장치.
def test_system_prompt_names_every_reason_and_argument() -> None:
    reasons = POLICY["notify_levels"]
    assert len(reasons) == 6
    for reason in reasons:
        assert reason in SYSTEM_PROMPT
    for tool_def in TOOLS:
        assert tool_def["function"]["name"] in SYSTEM_PROMPT
    for item in POLICY["scene_rules"] + POLICY["commands"]:
        for c in item["calls"]:
            for value in c["arguments"].values():
                assert value in SYSTEM_PROMPT


# 프롬프트가 규칙을 정책 scene_rules 와 같은 순서로 적었는지. "위에서부터 처음 맞는 것"이라 순서가 곧 우선순위다.
# 규칙이 8개(마지막 normal 포함)가 아니면 실패해서, 규칙을 추가·삭제했을 때 프롬프트도 고치게 한다.
def test_system_prompt_lists_scene_rules_in_policy_order() -> None:
    rule_ids = [rule["id"] for rule in POLICY["scene_rules"]]
    assert len(rule_ids) == 8
    positions = [SYSTEM_PROMPT.index(rule_id) for rule_id in rule_ids]
    assert positions == sorted(positions)
    assert len(set(positions)) == len(positions)


# 누운 시간 문턱(3초, 10초)이 정책 scene_thresholds 와 같은 값으로 프롬프트에 적혀 있는지.
def test_system_prompt_has_the_lying_thresholds() -> None:
    thresholds = POLICY["scene_thresholds"]
    for key in ("lying_short_s", "lying_long_s"):
        assert f"{thresholds[key]}초" in SYSTEM_PROMPT


# [생성기] 생성한 200행이 종류 비율대로 나오고, 만든 파일이 검사기를 통과한다. (생성기와 검사기를 함께 확인)
# eval 이 있는 상태로 만들었는데도 겹침 0 이어야 한다.
def test_generated_dataset_passes_check(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    write_jsonl(tmp_path / "eval.jsonl", eval_rows())
    out, text = run_make(tmp_path, capsys)
    assert "200행 (event 110, command 40, status 16, no_tool 34 /" in text
    rows = read_rows(out)
    assert len(rows) == 200
    code, text = run_check(out, tmp_path / "eval.jsonl", capsys)
    assert (code, text) == (0, "OK: train 200행, eval 4문항, 겹침 0\n")


# n=200 이면 event 110 / command 40 / status 16 / no_tool 34 (비율 0.55, 0.20, 0.08, 나머지).
def test_generated_kind_counts(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out, _ = run_make(tmp_path, capsys)
    kinds = [kind_of(row) for row in read_rows(out)]
    assert {k: kinds.count(k) for k in set(kinds)} == {
        "event": 110,
        "command": 40,
        "status": 16,
        "no_tool": 34,
    }


# eval 파일이 없으면 겹침 제외를 못 한다고 알리고, 그래도 생성은 계속한다 (그래서 제외 0개).
def test_missing_eval_is_reported_and_generation_goes_on(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _, text = run_make(tmp_path, capsys, n=20)
    assert "겹침 제외 없이" in text.splitlines()[0]
    assert "eval과 겹쳐 제외 0개" in text


# 같은 seed 면 파일이 바이트까지 같고(재현), seed 가 다르면 달라진다. 첫 파일을 지우고 다시 만들어서
# "전에 만든 파일을 그냥 읽은 것"이 아님을 확인한다.
def test_same_seed_same_bytes_other_seed_differs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    first, _ = run_make(tmp_path, capsys, n=100, seed=845)
    first_bytes = first.read_bytes()
    first.unlink()
    again, _ = run_make(tmp_path, capsys, n=100, seed=845)
    assert again.read_bytes() == first_bytes
    other, _ = run_make(tmp_path, capsys, n=100, seed=846)
    assert other.read_bytes() != first_bytes


# eval 의 문장("지금 어때?", "고마워")이 train 에 나오지 않고, 버린 행이 실제로 있었다는 것까지 확인한다.
# n=500 으로 충분히 많이 만들어서, 걸러내지 않았다면 이 문장들이 나왔을 상황에서 본다.
def test_generation_skips_rows_that_overlap_eval(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_jsonl(tmp_path / "eval.jsonl", eval_rows())
    out, text = run_make(tmp_path, capsys, n=500)
    sentences = {row["messages"][1]["content"] for row in read_rows(out)}
    assert "지금 어때?" not in sentences
    assert "고마워" not in sentences
    assert "겹쳐 제외 0개" not in text


# [단계별 자르기] 이벤트 행이 호출에서 끝나면, 그 호출은 "장면 규칙의 호출 목록에서 이미 부른 개수만큼 지난 다음 호출"이다.
# 예: notify 결과까지 있고 끝이 호출이면 규칙의 두 번째(set_led) 호출. messages[3] 은 get_scene 결과 (0=system).
# checked > 100: 해당하는 행이 거의 없어서 반복문이 아무것도 안 보고 통과하는 일을 막는다.
def test_event_row_ending_in_a_call_calls_the_next_step_of_the_rule(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, _ = run_make(tmp_path, capsys, n=400)
    checked = 0
    for row in read_rows(out):
        if kind_of(row) != "event" or not row["messages"][-1].get("tool_calls"):
            continue
        messages = row["messages"]
        scene = json.loads(messages[3]["content"])
        done = [m for m in messages[3:-1] if m.get("tool_calls")]
        last = messages[-1]["tool_calls"][0]["function"]
        expected = match_rule(scene, POLICY)["calls"][len(done)]
        assert {"name": last["name"], "arguments": last["arguments"]} == expected
        checked += 1
    assert checked > 100


# 이벤트 행이 보고 문장으로 끝나면, 규칙의 호출을 이름 순서대로 전부 마친 뒤여야 한다. (호출이 없는 규칙은 빈 목록)
def test_event_row_ending_in_a_sentence_has_every_call_done(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, _ = run_make(tmp_path, capsys, n=400)
    checked = 0
    for row in read_rows(out):
        if kind_of(row) != "event" or row["messages"][-1].get("tool_calls"):
            continue
        messages = row["messages"]
        scene = json.loads(messages[3]["content"])
        done = [m["tool_calls"][0]["function"]["name"] for m in messages[4:] if m.get("tool_calls")]
        assert done == [c["name"] for c in match_rule(scene, POLICY)["calls"]]
        checked += 1
    assert checked > 50


# 낙상 보고의 "카메라 밖"은 사람이 안 보일 때만. 두 경우가 다 나왔는지도 확인(seen)
def test_fall_report_says_off_camera_only_when_nobody_is_seen(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, _ = run_make(tmp_path, capsys, n=800)
    seen = set()
    for row in read_rows(out):
        if kind_of(row) != "event" or row["messages"][-1].get("tool_calls"):
            continue
        scene = json.loads(row["messages"][3]["content"])
        if match_rule(scene, POLICY)["id"].startswith("fall_"):
            off_camera = scene["people"] == 0
            assert ("카메라 밖" in row["messages"][-1]["content"]) is off_camera
            seen.add(off_camera)
    assert seen == {True, False}


# 웨어러블 끊김 문장은 낙상(fall_) 보고에서 끊긴 장면일 때만. 네 경우가 다 나왔는지도 확인
def test_report_says_wearable_lost_only_in_fall_reports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    out, _ = run_make(tmp_path, capsys, n=800)
    seen = set()
    for row in read_rows(out):
        if kind_of(row) != "event" or row["messages"][-1].get("tool_calls"):
            continue
        scene = json.loads(row["messages"][3]["content"])
        fall = match_rule(scene, POLICY)["id"].startswith("fall_")
        lost = not scene["wearable_ok"]
        assert ("웨어러블 연결" in row["messages"][-1]["content"]) is (fall and lost)
        seen.add((fall, lost))
    assert seen == {(True, True), (True, False), (False, True), (False, False)}


# [검사기] 정상 행은 통과한다. 아래 broken_* 는 정상 행의 한 곳만 틀리게 만든 것이다.
def test_good_rows_pass(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train = write_jsonl(tmp_path / "train.jsonl", good_rows())
    eval_path = write_jsonl(tmp_path / "eval.jsonl", eval_rows())
    assert run_check(train, eval_path, capsys) == (0, "OK: train 3행, eval 4문항, 겹침 0\n")


# fall_unresponsive 장면인데 notify 사유가 fall_check
def broken_wrong_reason() -> Json:
    return train_row(*alarm_head(), call("notify", reason="fall_check"))


# notify 사유가 도구 스키마 enum 밖의 "panic"
def broken_enum() -> Json:
    return train_row(*alarm_head(), call("notify", reason="panic"))


# 장면이 모순: people=0 인데 action 이 fall
def broken_scene() -> Json:
    scene = {**ALARM_SCENE, "people": 0}
    return train_row(user(EVENT_USER), call("get_scene"), tool("get_scene", scene), say("이상"))


# fall_recovered 는 notify 만 부르는 규칙인데 set_led 까지 부름
def broken_extra_call() -> Json:
    return train_row(
        user(EVENT_USER),
        call("get_scene"),
        tool("get_scene", RECOVERED_SCENE),
        call("notify", reason="fall_recovered"),
        tool("notify", {"ok": True, "level": "info"}),
        call("set_led", mode="off"),
    )


# fall_unresponsive 인데 호출을 하나도 안 하고 문장으로 끝남
def broken_sentence_too_early() -> Json:
    return train_row(*alarm_head(), say("끝났습니다."))


# notify 호출 뒤 tool 메시지의 name 이 set_led (호출한 함수와 다름)
def broken_tool_name() -> Json:
    return train_row(
        *alarm_head(),
        call("notify", reason="fall_unresponsive"),
        tool("set_led", {"ok": True, "level": "emergency"}),
        call("set_led", mode="blink_fast"),
    )


# fall_unresponsive 의 notify 결과 level 은 emergency 여야 하는데 info
def broken_tool_result() -> Json:
    return train_row(
        *alarm_head(),
        call("notify", reason="fall_unresponsive"),
        tool("notify", {"ok": True, "level": "info"}),
        call("set_led", mode="blink_fast"),
    )


# system 메시지가 현재 SYSTEM_PROMPT 와 다름
def broken_system() -> Json:
    return {"messages": [{"role": "system", "content": "다른 프롬프트"}, user("불 꺼"), say("네")]}


# normal 장면은 도구를 부르면 안 되는데 notify 를 부름
def broken_normal_scene_with_call() -> Json:
    return train_row(
        user(EVENT_USER),
        call("get_scene"),
        tool("get_scene", NORMAL_SCENE),
        call("notify", reason="dark_noise"),
    )


# eval 문항 "전등 좀 꺼 줄래?" 와 norm 하면 같은 문장 (공백·끝 기호만 다름)
def broken_eval_sentence() -> Json:
    return train_row(user("전등좀 꺼줄래!"), call("set_led", mode="off"))


# eval 이벤트 문항과 같은 장면 (people=3). 그 자체로는 올바른 행이지만 eval 과 겹쳐서 잡혀야 한다.
def broken_eval_scene() -> Json:
    scene = {**ALARM_SCENE, "people": 3}
    return train_row(
        user(EVENT_USER),
        call("get_scene"),
        tool("get_scene", scene),
        call("notify", reason="fall_unresponsive"),
    )


# 깨진 행 이름 -> 만드는 함수. 새 종류를 추가하면 아래 parametrize 테스트에 자동으로 들어간다.
BROKEN = {
    "wrong_reason": broken_wrong_reason,
    "enum": broken_enum,
    "scene": broken_scene,
    "extra_call": broken_extra_call,
    "sentence_too_early": broken_sentence_too_early,
    "tool_name": broken_tool_name,
    "tool_result": broken_tool_result,
    "system": broken_system,
    "normal_scene_with_call": broken_normal_scene_with_call,
    "eval_sentence": broken_eval_sentence,
    "eval_scene": broken_eval_scene,
}


# 정상 행 사이(2번째 줄)에 깨진 행을 끼워서, 실패하고(종료코드 1), 오류가 모두 "파일:2:" 로 시작하는지 본다.
# (앞뒤의 정상 행에는 오류가 붙지 않아야 한다)
@pytest.mark.parametrize("name", list(BROKEN))
def test_broken_row_is_reported_with_file_and_line(
    name: str, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    good = good_rows()
    train = write_jsonl(tmp_path / "train.jsonl", [good[0], BROKEN[name](), good[1]])
    eval_path = write_jsonl(tmp_path / "eval.jsonl", eval_rows())
    code, text = run_check(train, eval_path, capsys)
    assert code == 1
    lines = text.splitlines()
    assert lines
    assert all(line.startswith(f"{train}:2: ") for line in lines)


# JSON 이 깨진 줄도 줄 번호와 함께 보고한다 (그 줄만 건너뛰고 나머지는 계속 읽음).
def test_broken_json_line_is_reported(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    train = tmp_path / "train.jsonl"
    train.write_text(
        json.dumps(good_rows()[1], ensure_ascii=False) + "\n{깨진 줄\n", encoding="utf-8"
    )
    eval_path = write_jsonl(tmp_path / "eval.jsonl", eval_rows())
    code, text = run_check(train, eval_path, capsys)
    assert code == 1
    assert text.startswith(f"{train}:2: ")


# eval 문항의 expect 가 정책의 정답보다 짧으면 (호출 일부 빠짐) 그 문항이 보고된다.
def test_wrong_expect_in_eval_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train = write_jsonl(tmp_path / "train.jsonl", good_rows())
    rows = eval_rows()
    rows[0]["expect"] = ALARM_CALLS[:2]
    eval_path = write_jsonl(tmp_path / "eval.jsonl", rows)
    code, text = run_check(train, eval_path, capsys)
    assert code == 1
    assert text.startswith(f"{eval_path}:1: ")


# eval 문항에는 system 이 없어야 한다 (평가 로더가 붙이므로).
def test_eval_with_system_message_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train = write_jsonl(tmp_path / "train.jsonl", good_rows())
    rows = eval_rows()
    rows[3]["messages"] = [system(), user("고마워")]
    eval_path = write_jsonl(tmp_path / "eval.jsonl", rows)
    code, text = run_check(train, eval_path, capsys)
    assert code == 1
    assert text.startswith(f"{eval_path}:4: ")


# eval 이 없으면 겹침을 볼 수 없으니 통과가 아니라 실패다. (생성기는 계속하지만 검사기는 실패)
def test_missing_eval_file_fails_the_check(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train = write_jsonl(tmp_path / "train.jsonl", good_rows())
    code, text = run_check(train, tmp_path / "nothing.jsonl", capsys)
    assert code == 1
    assert "nothing.jsonl" in text


# python -m 로 실제 명령줄에서 생성 -> 검사까지 돌려 본다. 화면 출력 모양도 확인한다.
def test_command_line_entry_points(tmp_path: Path) -> None:
    write_jsonl(tmp_path / "eval.jsonl", eval_rows())
    out = tmp_path / "train.jsonl"
    made = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm.make_train_data",
            "--n",
            "60",
            "--out",
            str(out),
            "--eval",
            str(tmp_path / "eval.jsonl"),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert made.returncode == 0
    assert made.stdout.startswith(f"{out}: 60행 (")
    checked = subprocess.run(
        [
            sys.executable,
            "-m",
            "llm.check_dataset",
            "--train",
            str(out),
            "--eval",
            str(tmp_path / "eval.jsonl"),
        ],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert checked.returncode == 0
    assert checked.stdout == "OK: train 60행, eval 4문항, 겹침 0\n"


# 저장소에 올라간 진짜 train.jsonl / eval_set.jsonl 이 검사를 통과하는지. (eval 을 고치고 train 을 안 만들면 여기서 걸린다)
def test_committed_dataset_passes_check(capsys: pytest.CaptureFixture[str]) -> None:
    code, text = run_check(
        ROOT / "dataset" / "llm" / "train.jsonl",
        ROOT / "dataset" / "llm" / "eval_set.jsonl",
        capsys,
    )
    assert (code, text.splitlines()[-1][:3]) == (0, "OK:")


# [비슷한 문장] 평가에 "음악 틀어" 한 문항만 있는 경우.
def similar_eval_rows() -> list[Json]:
    return [{"id": "no-music", "kind": "no_tool", "messages": [user("음악 틀어")], "expect": []}]


# 같지는 않지만 비슷한(유사도 0.8 이상) "음악 틀어줘" 는 겹침으로 보고된다. 오류 문장 전체를 그대로 비교한다.
def test_similar_but_not_equal_sentence_is_reported(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train = write_jsonl(
        tmp_path / "train.jsonl", [train_row(user("음악 틀어줘"), say("그 기능은 없습니다."))]
    )
    eval_path = write_jsonl(tmp_path / "eval.jsonl", similar_eval_rows())
    code, text = run_check(train, eval_path, capsys)
    assert code == 1
    assert text == f'{train}:1: 사용자 문장이 eval 문항 "음악 틀어"과 너무 비슷합니다\n'


# 다른 문장("선풍기 꺼줘")은 겹침이 아니다. 너무 넓게 잡아서 정상 행을 오류로 만들지 않는지.
def test_different_sentence_is_not_reported_as_similar(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train = write_jsonl(
        tmp_path / "train.jsonl", [train_row(user("선풍기 꺼줘"), say("그 기능은 없습니다."))]
    )
    eval_path = write_jsonl(tmp_path / "eval.jsonl", similar_eval_rows())
    assert run_check(train, eval_path, capsys) == (0, "OK: train 1행, eval 1문항, 겹침 0\n")


# 생성기도 비슷한 문장을 버린다: 만든 행 중 "음악 틀어"와 유사도 0.8 이상인 문장이 없고, 버린 행이 실제로 있었고,
# 그렇게 만든 파일은 검사기도 통과한다.
def test_generation_skips_similar_sentences(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    write_jsonl(tmp_path / "eval.jsonl", similar_eval_rows())
    out, text = run_make(tmp_path, capsys, n=500)
    for row in read_rows(out):
        sentence = row["messages"][1]["content"]
        if sentence != EVENT_USER:
            assert SequenceMatcher(None, "".join(sentence.split()), "음악틀어").ratio() < 0.8
    assert "겹쳐 제외 0개" not in text
    code, _ = run_check(out, tmp_path / "eval.jsonl", capsys)
    assert code == 0
