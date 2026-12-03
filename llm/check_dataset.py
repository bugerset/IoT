# 데이터셋 검사기: dataset/llm/train.jsonl 과 eval_set.jsonl 이 정책(tools/)과 맞는지, 서로 겹치지 않는지 확인한다.
# 행마다 "대화가 끝난 자리"의 호출이 정책의 정답 호출 목록과 맞는지, 도구 결과·장면이 올바른지 본다.
#
# 실행 (저장소 맨 위 폴더에서)
#   python -m llm.check_dataset                  # 통과하면 "OK: train N행, eval M문항, 겹침 0", 실패하면 오류 목록 + 종료코드 1
#   python -m llm.check_dataset --train <파일> --eval <파일>
# 오류는 "파일:줄번호: 내용" 모양으로 한 줄씩 나온다.
import argparse
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator

# 생성기의 상수·함수(tool_result, call_message, say_message, system_message, norm, most_similar 등)를
# 그대로 가져다 쓴다. 장점: 모양과 겹침 기준(0.8)이 생성기와 절대 어긋나지 않는다.
# 단점: 생성기의 이 함수들이 같이 잘못 바뀌면 검사기도 같이 틀려서 통과해 버린다.
#   -> 그래서 tests/test_dataset.py 가 도구 결과 모양·호출 메시지 모양을 리터럴로 따로 지킨다.
from llm.make_train_data import (
    EVENT_USER,
    GET_SCENE,
    call_message,
    most_similar,
    norm,
    say_message,
    scene_key,
    system_message,
    tool_result,
)
from tools.check_policy import load_all, match_rule, valid_scene

Json = dict[str, Any]

# eval 문항의 kind. 생성기의 KINDS 와 같은 네 가지.
EVAL_KINDS = ["event", "command", "status", "no_tool"]


# 대화 한 줄을 읽어 낸 결과. 호출/결과는 짝이 맞은 것만 calls/results 에 쌓고(같은 순서),
# 맨 끝이 호출이면 final_call(결과 없음), 문장이면 final_text 에 따로 둔다. (행은 마지막 assistant 메시지에서 끝나므로)
@dataclass
class Conversation:
    user: str = ""
    calls: list[Json] = field(default_factory=list)
    results: list[Json] = field(default_factory=list)
    final_call: Json | None = None
    final_text: str | None = None


# jsonl 파일 -> ([(줄번호, 내용)], 오류들). 빈 줄은 건너뛰고, 깨진 줄은 오류로 모은 뒤 계속 읽는다.
# 파일이 없으면 오류 하나만 (eval 이 없으면 겹침을 못 보므로 실패로 친다).
def read_rows(path: Path) -> tuple[list[tuple[int, Any]], list[str]]:
    if not path.exists():
        return [], [f"{path}: 파일이 없습니다"]
    rows: list[tuple[int, Any]] = []
    errors: list[str] = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append((number, json.loads(line)))
        except json.JSONDecodeError:
            errors.append(f"{path}:{number}: JSON이 아닙니다")
    return rows, errors


# assistant 메시지 -> {"name", "arguments"} (호출이 아니면 None).
# call_message(..) 로 다시 만들어 보고 한 글자도 다르지 않아야 호출로 인정한다. (남는 키, content 가 비어 있지 않은 것 등을 거른다)
def parse_call(message: Json) -> Json | None:
    calls = message.get("tool_calls")
    if not isinstance(calls, list) or len(calls) != 1 or not isinstance(calls[0], dict):
        return None
    function = calls[0].get("function")
    if not isinstance(function, dict):
        return None
    name, arguments = function.get("name"), function.get("arguments")
    if not isinstance(name, str) or not isinstance(arguments, dict):
        return None
    if message != call_message(name, arguments):
        return None
    return {"name": name, "arguments": arguments}


# 호출 하나가 도구 스키마에 맞는지 -> 오류 문장 목록. params 는 {함수 이름: parameters 스키마}.
# 예: notify 의 reason 이 enum 밖의 "panic" 이면 오류
def check_call(call: Json, params: dict[str, Json]) -> list[str]:
    if call["name"] not in params:
        return [f"없는 함수 {call['name']}"]
    validator = Draft202012Validator(params[call["name"]])
    return [
        f"{call['name']} 인자가 맞지 않습니다 ({e.message})"
        for e in validator.iter_errors(call["arguments"])
    ]


# 도구 결과가 맞는지 -> 오류 문장 목록.
#   get_scene: 장면이 스키마와 일관성(valid_scene)을 통과하는지
#   나머지: 생성기의 tool_result 로 다시 계산한 값과 같은지
#     (예: notify fall_unresponsive 의 level 은 emergency)
def check_result(call: Json, result: Json, scene_schema: Json, policy: Json) -> list[str]:
    if call["name"] == "get_scene":
        return [
            f"get_scene 결과 장면이 맞지 않습니다 ({e})"
            for e in valid_scene(result, scene_schema, policy)
        ]
    expected = tool_result(call, policy)
    if result != expected:
        return [f"{call['name']} 결과는 {expected}여야 합니다"]
    return []


# system 을 뺀 메시지 목록 body -> (Conversation, 오류들). 모양이 맞는지만 보고, 정답 호출인지는 progress_errors 가 본다.
# 기대하는 모양: user 하나, 그 뒤로 [호출, tool 결과] 쌍이 반복되고, 마지막은 호출 또는 문장.
# allow_final: train 행은 True (마지막이 호출·문장일 수 있음). eval 문항은 False (정답이 될 호출·문장으로 끝나면 안 됨.
#   command, status, no_tool 은 user 하나만, event 는 get_scene 호출과 결과까지만)
# 모양이 깨지면 뒤는 의미가 없어서 바로 돌려준다.
def parse_conversation(
    body: list[Json], allow_final: bool, params: dict[str, Json], scene_schema: Json, policy: Json
) -> tuple[Conversation, list[str]]:
    conv = Conversation()
    errors: list[str] = []
    if not body or body[0] != {"role": "user", "content": body[0].get("content")}:
        return conv, ["첫 메시지가 user가 아닙니다"]
    if not isinstance(body[0]["content"], str) or not body[0]["content"].strip():
        return conv, ["user 내용이 비어 있습니다"]
    conv.user = body[0]["content"]
    i = 1
    while i < len(body):
        message = body[i]
        is_last = i == len(body) - 1
        if message.get("role") != "assistant":
            errors.append(f"{i + 1}번째 메시지는 assistant여야 합니다 (role {message.get('role')})")
            return conv, errors
        call = parse_call(message)
        if call is None:
            text = message.get("content")
            if not isinstance(text, str) or not text.strip() or message != say_message(text):
                errors.append(f"{i + 1}번째 assistant 메시지 모양이 호출도 문장도 아닙니다")
            elif not is_last:
                errors.append("assistant 문장 뒤에 메시지가 더 있습니다")
            elif not allow_final:
                errors.append("assistant 문장은 문항에 올 수 없습니다")
            else:
                conv.final_text = text
            return conv, errors
        call_errors = check_call(call, params)
        errors += call_errors
        if is_last:
            if allow_final:
                conv.final_call = call
            else:
                errors.append("호출 뒤에 tool 결과가 없습니다")
            return conv, errors
        tool = body[i + 1]
        content = tool.get("content")
        if (
            set(tool) != {"role", "name", "content"}
            or tool["role"] != "tool"
            or tool["name"] != call["name"]
            or not isinstance(content, str)
        ):
            errors.append(f"{i + 2}번째 메시지가 {call['name']} 호출의 tool 결과 모양이 아닙니다")
            return conv, errors
        try:
            result = json.loads(content)
        except json.JSONDecodeError:
            errors.append(f"{i + 2}번째 메시지의 tool 내용이 JSON이 아닙니다")
            return conv, errors
        if not isinstance(result, dict):
            errors.append(f"{i + 2}번째 메시지의 tool 내용이 JSON 객체가 아닙니다")
            return conv, errors
        # 인자가 이미 틀린 호출은 결과까지 검사하지 않는다 (같은 원인으로 오류가 두 번 나오지 않게)
        if not call_errors:
            errors += check_result(call, result, scene_schema, policy)
        conv.calls.append(call)
        conv.results.append(result)
        i += 2
    return conv, errors


# 지금까지의 호출(conv)이 정답 후보들 중 하나의 "앞부분"인지 -> 오류 문장 목록.
# tools.check_policy.consistent_prefix 와 같은 생각이지만, 후보 목록을 직접 받는다.
#   마지막이 호출이면: 그 호출까지가 어느 후보의 앞부분이어야 한다. (아직 다음 단계가 남아 있어도 됨)
#   마지막이 문장이면: 호출 전체가 후보와 정확히 같아야 한다. (호출이 모자라거나 남으면 오류)
# 예: fall_check 장면에서 [get_scene, notify(fall_check)] 는 OK, [get_scene, notify(dark_noise)] 는 오류
def progress_errors(conv: Conversation, candidates: list[list[Json]]) -> list[str]:
    if conv.final_call is not None:
        so_far = [*conv.calls, conv.final_call]
        if any(so_far == c[: len(so_far)] and len(so_far) <= len(c) for c in candidates):
            return []
        return [f"마지막 호출이 정답 순서와 맞지 않습니다 (호출 {[c['name'] for c in so_far]})"]
    if conv.calls in candidates:
        return []
    return [f"문장으로 끝났지만 호출이 정답과 다릅니다 (호출 {[c['name'] for c in conv.calls]})"]


# train 행 하나 -> (오류들, 겹침 비교용 정규화 문장, 겹침 비교용 장면 키).
# 문장은 이벤트가 아닐 때만, 장면 키는 이벤트일 때만 채우고 나머지는 None. (check 가 eval 과 겹침을 볼 때 씀)
# 첫 메시지는 system 이고, 현재 SYSTEM_PROMPT 와 정확히 같아야 한다.
# 정답 후보는 종류별로 다르다:
#   이벤트: get_scene 결과 장면으로 match_rule 을 다시 계산한 정답 (get_scene + 규칙의 호출)
#   get_scene 으로 시작하는 질문: 정책 명령 중 get_scene 으로 시작하는 것 (상태 확인)
#   그 밖에 호출이 있으면: 정책의 명령들, 호출이 없으면: 호출 없음([[]])
def check_train_row(
    row: Any, params: dict[str, Json], scene_schema: Json, policy: Json
) -> tuple[list[str], str | None, str | None]:
    messages = row.get("messages") if isinstance(row, dict) else None
    if not isinstance(messages, list) or not all(isinstance(m, dict) for m in messages):
        return ["messages가 메시지 목록이 아닙니다"], None, None
    if not messages or messages[0] != system_message():
        return ["첫 메시지가 현재 SYSTEM_PROMPT의 system이 아닙니다"], None, None
    conv, errors = parse_conversation(messages[1:], True, params, scene_schema, policy)
    if not errors and conv.final_call is None and conv.final_text is None:
        errors.append("마지막 메시지가 assistant가 아닙니다")
    if errors:
        return errors, None, None
    calls = [*conv.calls, *([conv.final_call] if conv.final_call else [])]
    commands = [command["calls"] for command in policy["commands"]]
    if conv.user == EVENT_USER:
        if not conv.calls or conv.calls[0] != GET_SCENE:
            return ["이벤트 행은 get_scene 호출과 결과로 시작해야 합니다"], None, None
        scene = conv.results[0]
        expected = [GET_SCENE, *match_rule(scene, policy)["calls"]]
        return progress_errors(conv, [expected]), None, scene_key(scene)
    if calls and calls[0] == GET_SCENE:
        return (
            progress_errors(conv, [c for c in commands if c[0] == GET_SCENE]),
            norm(conv.user),
            None,
        )
    if calls:
        return progress_errors(conv, commands), norm(conv.user), None
    return progress_errors(conv, [[]]), norm(conv.user), None


# eval 문항 하나 -> (오류들, 정규화 문장, 장면 키). check_train_row 와 같은 모양으로 돌려준다.
# 문항 모양: {"id", "kind", "messages", "expect"} 키 네 개만. messages 에는 system 이 없다 (평가 로더가 붙임).
# expect 가 정책에서 다시 계산한 정답 호출 목록과 같아야 한다. (사람이 손으로 쓴 정답을 믿지 않고 정책으로 확인)
#   event: 장면 규칙의 호출 전체 (get_scene 제외)
#   command: 정책 명령의 호출 전체, status: [get_scene], no_tool: []
def check_eval_row(
    row: Any, params: dict[str, Json], scene_schema: Json, policy: Json
) -> tuple[list[str], str | None, str | None]:
    if not isinstance(row, dict) or set(row) != {"id", "kind", "messages", "expect"}:
        return ["id, kind, messages, expect 키로 된 객체가 아닙니다"], None, None
    messages, expect, kind = row["messages"], row["expect"], row["kind"]
    if not isinstance(row["id"], str) or kind not in EVAL_KINDS:
        return [f"id가 문자열이 아니거나 kind {kind!r}가 {EVAL_KINDS}에 없습니다"], None, None
    if (
        not isinstance(messages, list)
        or not all(isinstance(m, dict) for m in messages)
        or not isinstance(expect, list)
    ):
        return ["messages 또는 expect가 목록이 아닙니다"], None, None
    conv, errors = parse_conversation(messages, False, params, scene_schema, policy)
    if errors:
        return errors, None, None
    if kind == "event":
        if conv.user != EVENT_USER or [c["name"] for c in conv.calls] != ["get_scene"]:
            return (
                ["event 문항은 user 이벤트 문장과 get_scene 호출·결과로 이루어져야 합니다"],
                None,
                None,
            )
        scene = conv.results[0]
        if expect != match_rule(scene, policy)["calls"]:
            return ["expect가 장면 규칙의 호출 전체와 다릅니다"], None, scene_key(scene)
        return [], None, scene_key(scene)
    if conv.user == EVENT_USER or conv.calls:
        return [f"{kind} 문항은 이벤트 문장이나 호출·결과 없이 user 하나여야 합니다"], None, None
    if kind == "command":
        answers = [c["calls"] for c in policy["commands"] if c["calls"][0] != GET_SCENE]
    else:
        answers = [[GET_SCENE]] if kind == "status" else [[]]
    if expect not in answers:
        return [f"{kind} 문항의 expect가 정답 호출 목록이 아닙니다"], norm(conv.user), None
    return [], norm(conv.user), None


# [전체 검사] train/eval 을 읽어 행마다 검사하고, 마지막으로 train 이 eval 과 겹치는지 본다.
# 돌려주는 값: (오류 목록, train 행 수, eval 문항 수). 오류 앞에 "파일:줄번호:" 를 붙인다.
# 겹침 기준은 생성기와 같다: 문장은 norm 한 뒤 유사도 0.8 이상, 이벤트는 같은 장면.
# (생성기가 이미 버렸어도, 손으로 고친 파일이나 나중에 바뀐 eval 때문에 겹칠 수 있어서 한 번 더 확인)
def check(
    train_path: Path, eval_path: Path, tools: list[Json], scene_schema: Json, policy: Json
) -> tuple[list[str], int, int]:
    params = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    train_rows, errors = read_rows(train_path)
    eval_rows, eval_errors = read_rows(eval_path)
    errors += eval_errors
    train_keys: list[tuple[int, str | None, str | None]] = []
    eval_keys: list[tuple[int, str | None, str | None]] = []
    for path, rows, keys, check_row in (
        (train_path, train_rows, train_keys, check_train_row),
        (eval_path, eval_rows, eval_keys, check_eval_row),
    ):
        for number, row in rows:
            row_errors, sentence, scene = check_row(row, params, scene_schema, policy)
            errors += [f"{path}:{number}: {message}" for message in row_errors]
            keys.append((number, sentence, scene))
    # {정규화 문장: 원래 문장}. 오류 문장에 원래 문장을 보여 주려고 원본도 같이 들고 있다.
    eval_sentences = {
        sentence: row["messages"][0]["content"]
        for (_, sentence, _), (_, row) in zip(eval_keys, eval_rows)
        if sentence
    }
    eval_scenes = {scene for _, _, scene in eval_keys if scene}
    for number, sentence, scene in train_keys:
        similar = most_similar(sentence, eval_sentences) if sentence else None
        if similar is not None:
            errors.append(
                f'{train_path}:{number}: 사용자 문장이 eval 문항 "{eval_sentences[similar]}"과 '
                "너무 비슷합니다"
            )
        if scene in eval_scenes:
            errors.append(f"{train_path}:{number}: 이벤트 장면이 eval 문항과 겹칩니다")
    return errors, len(train_rows), len(eval_rows)


# 명령줄 진입점. 통과하면 요약 한 줄을 찍고 0, 실패하면 오류를 줄마다 찍고 1
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=Path, default=Path("dataset/llm/train.jsonl"))
    parser.add_argument("--eval", type=Path, default=Path("dataset/llm/eval_set.jsonl"))
    args = parser.parse_args(argv)
    tools, scene_schema, policy = load_all()
    errors, train_count, eval_count = check(args.train, args.eval, tools, scene_schema, policy)
    if errors:
        print("\n".join(errors))
        return 1
    print(f"OK: train {train_count}행, eval {eval_count}문항, 겹침 0")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
