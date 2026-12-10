# 함수 호출 평가기: 평가셋(dataset/llm/eval_set.jsonl)을 llama-server에 보내 모델이 도구를 제대로 부르는지 채점한다.
# 실제 장치(LED, 알림, 사이렌)는 움직이지 않는다. 도구 결과는 이 파일이 가짜로 만들어 돌려준다.
#
# 채점은 두 가지다.
#   next (다음 호출): 첫 응답의 호출 하나만 정답 첫 호출과 비교한다.
#   full (끝까지):   가짜 도구 결과를 돌려주며 모델이 말(문장)로 끝낼 때까지 이어 가서, 부른 호출 전체를 정답과 비교한다.
# 예: 정답이 [notify(dark_noise), set_led(on)] 일 때
#   첫 응답이 notify(dark_noise) 면 next 는 ok. full 은 그 뒤에 set_led(on) 까지 불러야 ok.
#
# 실행 (저장소 맨 위 폴더에서)
#   python -m llm.fc_eval --tag my-model [--url http://localhost:8080] [--verbose]
#   결과는 results_<tag>.json 으로 저장 (--out 으로 바꿈)
import argparse
import copy
import http.client
import json
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from llm.check_dataset import check_call, read_rows
from llm.make_train_data import call_message, tool_message, tool_result
from llm.prompts import SYSTEM_PROMPT
from tools.check_policy import load_all

Json = dict[str, Any]

# 가짜 get_scene 결과. 상태 확인("지금 어때?") 문항은 대화에 장면이 없으므로 이 평온한 장면을 돌려준다.
# (1명이 서 있고 이상 없음. 이벤트 문항은 문항 안의 실제 장면을 쓴다. fake_result 참고)
FIXED_SCENE: Json = {
    "people": 1,
    "action": "normal",
    "conf": 0.1,
    "confident": False,
    "duration_s": 0.0,
    "posture": "standing",
    "lying_s": 0.0,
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
# 틀린 판정 이름들. 결과 요약에서 종류별 개수를 줄마다 찍을 때 쓴다.
WRONG_KINDS = ["no_call", "wrong_tool", "wrong_args", "unwanted_call", "request_failed"]
# 요청 한 번이 실패했다고 보는 오류들. 서버가 안 뜸/시간 초과(OSError), HTTP 오류(HTTPException),
# 응답이 JSON 이 아니거나 모양이 다름(ValueError, KeyError, IndexError, TypeError, AttributeError).
# 이 오류가 나도 평가는 멈추지 않고 그 문항만 request_failed 로 센다.
REQUEST_ERRORS = (
    OSError,
    http.client.HTTPException,
    ValueError,
    KeyError,
    IndexError,
    TypeError,
    AttributeError,
)


# 요청 실패를 알리는 오류. REQUEST_ERRORS 를 이걸로 감싸서 위쪽(run_item)이 한 가지만 잡게 한다.
class RequestFailed(Exception):
    pass


# 서버 응답 한 번을 파싱한 결과 (parse_reply 가 만든다).
@dataclass
class Reply:
    call: tuple[str, Json] | None  # 첫 도구 호출 (이름, 인자). 호출이 없으면 None
    extra_calls: int  # 첫 호출 말고 더 온 호출 수 (한 번에 여러 개 부르면 첫 번째만 쓰고 개수만 센다)
    content: str  # 모델이 한 말 (호출 없이 문장으로 답할 때 채워짐)
    tokens_per_s: float | None  # 초당 생성 토큰 수 (서버가 알려 주지 않으면 None)
    finish_reason: str | None  # "stop"(정상) / "length"(max_tokens 에서 잘림) 등


# [응답 파싱]
# 서버 응답 본문 -> Reply. 밖에서 온 데이터라서 여기서 한 번만 파싱하고, 안쪽에서는 다시 검증하지 않는다.
# 인자는 OpenAI 형식에서 JSON "문자열"로 온다: '{"reason": "dark_noise"}' -> {"reason": "dark_noise"}
# 깨진 JSON 이면 {"_raw": 원문} 으로 두어서 채점에서 wrong_args 가 되게 한다. 예: '{"reason": "dar' -> {"_raw": '{"reason": "dar'}
def parse_reply(body: Json, sec: float) -> Reply:
    message = body["choices"][0]["message"]
    calls = message.get("tool_calls") or []
    call = None
    if calls:
        function = calls[0]["function"]
        arguments = function.get("arguments") or "{}"
        if isinstance(arguments, str):
            try:
                loaded = json.loads(arguments)
            except json.JSONDecodeError:
                loaded = None
            arguments = loaded if isinstance(loaded, dict) else {"_raw": arguments}
        call = (function["name"], arguments)
    # 토큰/초: llama-server 가 주는 timings 를 먼저 쓰고, 없으면 usage 의 토큰 수 / 걸린 시간으로 계산
    timings = body.get("timings")
    rate = timings.get("predicted_per_second") if isinstance(timings, dict) else None
    if not isinstance(rate, (int, float)):
        usage = body.get("usage")
        tokens = usage.get("completion_tokens") if isinstance(usage, dict) else None
        rate = tokens / sec if isinstance(tokens, (int, float)) and sec > 0 else None
    finish_reason = body["choices"][0].get("finish_reason")
    return Reply(call, max(len(calls) - 1, 0), message.get("content") or "", rate, finish_reason)


# 내부 메시지 목록 -> OpenAI 형식 사본 (원본은 건드리지 않는다).
# 내부 형식은 호출의 인자가 dict 이고 id 가 없다. OpenAI 형식은 인자가 JSON 문자열이고,
# 호출에 id 를 붙여 다음 tool 메시지의 tool_call_id 와 짝을 맞춰야 한다.
#   내부:  {"role": "assistant", "tool_calls": [{"function": {"name": "notify", "arguments": {"reason": "dark_noise"}}}]}
#          {"role": "tool", "name": "notify", "content": '{"ok": true, ...}'}
#   변환:  {"role": "assistant", "tool_calls": [{"id": "call_1", "function": {"name": "notify", "arguments": '{"reason": "dark_noise"}'}}]}
#          {"role": "tool", "name": "notify", "content": '{"ok": true, ...}', "tool_call_id": "call_1"}
# id 는 목록 전체에서 call_1, call_2, ... 로 이어 붙이고, tool 메시지는 바로 앞 호출의 id 를 받는다.
def to_wire(messages: list[Json]) -> list[Json]:
    wire = copy.deepcopy(messages)
    number, pending = 0, None  # number: 지금까지 부여한 id 수, pending: 아직 결과를 못 받은 호출의 id
    for message in wire:
        if message["role"] == "assistant" and message.get("tool_calls"):
            for tool_call in message["tool_calls"]:
                number += 1
                tool_call["id"] = f"call_{number}"
                function = tool_call["function"]
                function["arguments"] = json.dumps(function["arguments"], ensure_ascii=False)
                pending = tool_call["id"]
        elif message["role"] == "tool" and pending is not None:
            message["tool_call_id"] = pending
            pending = None
    return wire


# evaluate 가 client 에 요구하는 모양 (아래 Client, llm.finetune.LocalClient).
# ask 와 누적값 네 개만 있으면 채점할 수 있다.
class ChatClient(Protocol):
    seconds: float
    requests: int
    truncated: int
    rates: list[float]

    def ask(self, messages: list[Json]) -> Reply: ...


# llama-server 에 요청을 보내고, 걸린 시간·요청 수·잘린 응답 수·토큰/초를 누적하는 클라이언트.
class Client:
    def __init__(self, url: str, timeout: float, tools: list[Json]):
        self.endpoint = url.rstrip("/") + "/v1/chat/completions"
        self.timeout = timeout
        self.tools = tools
        self.seconds = 0.0  # 요청에 쓴 시간 합 (실패한 요청 포함)
        self.requests = 0  # 요청 수 (실패 포함)
        self.truncated = 0  # finish_reason 이 "length" 였던 응답 수
        self.rates: list[float] = []  # 응답마다의 토큰/초

    # 메시지 목록(system 포함) -> Reply. 요청이 실패하면 RequestFailed.
    # temperature 0: 같은 입력엔 같은 답이 나오게 (재현). max_tokens 256: 이보다 길면 잘려서 truncated 로 센다.
    # enable_thinking False: 생각(thinking) 모드를 꺼서 바로 호출이나 문장으로 답하게 한다.
    def ask(self, messages: list[Json]) -> Reply:
        payload = {
            "messages": to_wire(messages),
            "tools": self.tools,
            "temperature": 0,
            "max_tokens": 256,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        request = urllib.request.Request(
            self.endpoint,
            data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        start = time.perf_counter()
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                body = json.load(response)
            reply = parse_reply(body, time.perf_counter() - start)
        except REQUEST_ERRORS as error:
            raise RequestFailed(f"{type(error).__name__}: {error}") from error
        finally:
            # 성공이든 실패든 시간과 요청 수에 넣는다 (시간 초과도 평균 응답 시간에 반영)
            self.seconds += time.perf_counter() - start
            self.requests += 1
        if reply.finish_reason == "length":
            self.truncated += 1
        if reply.tokens_per_s is not None:
            self.rates.append(reply.tokens_per_s)
        return reply


# [채점]
# 인자를 비교하기 좋게 맞춘다. 모델이 값을 약간 다르게 써도 같은 뜻이면 같게 본다.
#   3.0 -> 3 / "3" -> 3 / " DARK_NOISE " -> "dark_noise" (숫자 모양 글자는 숫자로, 나머지 글자는 공백 제거·소문자)
def normalize(args: Json | None) -> Json:
    out: Json = {}
    for key, value in (args or {}).items():
        if isinstance(value, float):
            if value.is_integer():
                value = int(value)
        elif isinstance(value, str):
            text = value.strip()
            value = int(text) if text.lstrip("-").isdigit() else text.lower()
        out[key] = value
    return out


# next 채점: 모델의 첫 호출 got (이름, 인자) 를 정답 목록의 첫 호출과 비교 -> 판정 이름.
#   ok             맞음 (정답이 없는데 호출도 없으면 이것도 ok)
#   unwanted_call  정답은 호출 없음인데 불렀음  예: "안녕" 에 notify 호출
#   no_call        불러야 하는데 안 불렀음
#   wrong_tool     다른 도구를 불렀음          예: notify 대신 set_led
#   wrong_args     도구는 맞는데 인자가 다름    예: reason 이 fall_check 여야 하는데 dark_noise
def grade(expect: list[Json], got: tuple[str, Json] | None) -> str:
    if not expect:
        return "ok" if got is None else "unwanted_call"
    if got is None:
        return "no_call"
    name, args = got
    if name != expect[0]["name"]:
        return "wrong_tool"
    if normalize(args) != normalize(expect[0]["arguments"]):
        return "wrong_args"
    return "ok"


# [가짜 도구 결과]
# 모델이 부른 call 에 대해 실제 장치 대신 돌려줄 도구 결과(dict)를 만든다.
#   스키마에 안 맞는 호출 (없는 함수, enum 밖의 값): {"ok": False, "error": "..."}  예: set_led 의 mode 가 "purple"
#   get_scene: 문항 대화에 이미 get_scene 결과가 있으면 그 장면(이벤트 문항), 없으면 FIXED_SCENE (상태 확인 문항)
#   그 밖: 정책대로 계산  예: notify fall_unresponsive -> {"ok": True, "level": "emergency"}, 사이렌 -> {"ok": True, "pattern": "siren"}
def fake_result(
    call: Json, item_messages: list[Json], params: dict[str, Json], policy: Json
) -> Json:
    errors = check_call(call, params)
    if errors:
        return {"ok": False, "error": "; ".join(errors)}
    if call["name"] == "get_scene":
        for message in item_messages:
            if message["role"] == "tool" and message["name"] == "get_scene":
                scene: Json = json.loads(message["content"])
                return scene
        return FIXED_SCENE
    return tool_result(call, policy)


# 호출 목록을 비교용으로 맞춘다 (인자를 normalize). full 채점에서 부른 호출 == 정답 호출 을 볼 때 쓴다.
def comparable(calls: list[Json]) -> list[Json]:
    return [{"name": c["name"], "arguments": normalize(c["arguments"])} for c in calls]


# full 채점: 첫 응답(first)에서 이어서, 모델이 호출을 멈출 때까지 가짜 결과를 돌려주며 다시 묻는다.
# 부른 호출 전체가 정답(item["expect"])과 순서까지 같아야 ok, 아니면 mismatch. 중간에 요청이 실패하면 request_failed.
# 돌려주는 값: {"verdict", "calls": 부른 호출들, "hit_max_steps": 한도에서 멈췄는지}
# base 는 system + 문항 메시지. 첫 요청은 run_item 이 이미 보냈으므로 first 를 재사용한다 (같은 질문을 두 번 보내지 않음).
# 예: 정답 [notify, set_led] 일 때
#   요청1 -> notify 호출 (first) / 가짜 결과를 붙여 요청2 -> set_led 호출 / 결과를 붙여 요청3 -> 문장 -> 끝, 호출 2개 == 정답 -> ok
# 호출만 계속 하면 max_steps 번째 요청에서 멈춘다 (그 호출은 calls 에 넣되 실행·재요청은 안 함). 이때 hit_max_steps 가 True.
def run_full(
    client: ChatClient,
    item: Json,
    base: list[Json],
    first: Reply,
    params: dict[str, Json],
    policy: Json,
    max_steps: int,
) -> Json:
    calls: list[Json] = []
    history = list(base)
    reply = first
    steps = 1  # 지금까지 보낸 요청 수 (첫 요청 포함)
    failed = False
    hit_max = False
    while reply.call is not None:
        call: Json = {"name": reply.call[0], "arguments": reply.call[1]}
        calls.append(call)
        if steps >= max_steps:
            hit_max = True
            break
        result = fake_result(call, item["messages"], params, policy)
        history += [
            call_message(call["name"], call["arguments"]),
            tool_message(call["name"], result),
        ]
        try:
            reply = client.ask(history)
        except RequestFailed:
            failed = True
            break
        steps += 1
    if failed:
        verdict = "request_failed"
    else:
        verdict = "ok" if comparable(calls) == comparable(item["expect"]) else "mismatch"
    return {"verdict": verdict, "calls": calls, "hit_max_steps": hit_max}


# 문항 하나를 평가한다 -> 결과 한 건 {"id", "kind", "expect", "next", "full", "truncated", "sec"}
#   next: 첫 응답 채점 {"verdict", "got": 부른 호출 또는 None, "content": 모델이 한 말, ("extra_calls")}
#   full: run_full 의 결과
#   truncated: 이 문항에서 잘린 응답(finish_reason=length)이 하나라도 있었는지
#   sec: 이 문항에 쓴 시간(초)
# 첫 요청부터 실패하면 next 와 full 둘 다 request_failed.
def run_item(
    client: ChatClient, item: Json, params: dict[str, Json], policy: Json, max_steps: int
) -> Json:
    base = [{"role": "system", "content": SYSTEM_PROMPT}, *item["messages"]]
    start = client.seconds
    truncated_before = client.truncated
    try:
        first = client.ask(base)
    except RequestFailed as error:
        next_result: Json = {
            "verdict": "request_failed",
            "got": None,
            "content": f"(요청 실패: {error})",
        }
        full: Json = {"verdict": "request_failed", "calls": [], "hit_max_steps": False}
    else:
        got = None if first.call is None else {"name": first.call[0], "arguments": first.call[1]}
        next_result = {
            "verdict": grade(item["expect"], first.call),
            "got": got,
            "content": first.content,
        }
        if first.extra_calls:
            next_result["extra_calls"] = first.extra_calls
        full = run_full(client, item, base, first, params, policy, max_steps)
    return {
        "id": item["id"],
        "kind": item["kind"],
        "expect": item["expect"],
        "next": next_result,
        "full": full,
        "truncated": client.truncated > truncated_before,
        "sec": round(client.seconds - start, 2),
    }


# [집계·출력]
# 비율 (n 이 0 이면 계산할 수 없으므로 None)
def ratio(ok: int, n: int) -> float | None:
    return ok / n if n else None


# 문항 종류(kind)별 정확도. step 은 "next" 또는 "full".
# 예: {"event": {"ok": 4, "n": 5, "accuracy": 0.8}, "no_tool": {"ok": 2, "n": 2, "accuracy": 1.0}}
def by_kind(results: list[Json], step: str) -> Json:
    out: Json = {}
    for result in results:
        entry = out.setdefault(result["kind"], {"ok": 0, "n": 0})
        entry["n"] += 1
        entry["ok"] += result[step]["verdict"] == "ok"  # True 는 1 로 더해짐
    for entry in out.values():
        entry["accuracy"] = ratio(entry["ok"], entry["n"])
    return out


# 문항 하나의 결과를 한 줄로 찍는다. 틀렸거나 --verbose 면 정답과 모델 출력도 아랫줄에 보여 준다.
#   [ 3/60] X wrong_args      full=mismatch        1.2s  event-03
def print_item(index: int, total: int, result: Json, verbose: bool) -> None:
    verdict = result["next"]["verdict"]
    mark = "O" if verdict == "ok" else "X"
    line = (
        f"[{index:2d}/{total}] {mark} {verdict:14s} full={result['full']['verdict']:14s}"
        f"{result['sec']:5.1f}s  {result['id']}"
    )
    if verbose or verdict != "ok":
        line += f"\n        정답: {result['expect'][:1]}  출력: {result['next']['got']}"
        # 호출 없이 말만 했다면 무슨 말을 했는지 앞 80자를 같이 보여 준다
        if result["next"]["got"] is None and result["next"]["content"]:
            line += f"  content: {result['next']['content'][:80]!r}"
    print(line)


# 0.8333 -> "83.3%" (계산할 수 없으면 "-")
def percent(value: float | None) -> str:
    return "-" if value is None else f"{value * 100:.1f}%"


# 평가가 끝난 뒤 보고서(evaluate 의 결과)를 사람이 읽게 요약해서 찍는다.
def print_summary(report: Json) -> None:
    counts = report["next"]["counts"]
    print(f"\n===== 결과: {report['tag']} =====")
    print(
        f"다음 호출 정확도 {counts.get('ok', 0)}/{report['n']} = {percent(report['next']['accuracy'])}"
    )
    for kind in WRONG_KINDS:
        print(f"  {kind:14s}: {counts.get(kind, 0)}")
    print(f"끝까지 정확도 {percent(report['full']['accuracy'])}")
    for kind, entry in report["full"]["by_kind"].items():
        print(f"  {kind:8s}: {entry['ok']}/{entry['n']} = {percent(entry['accuracy'])}")
    print(f"조합 일치율 {percent(report['combo_accuracy'])}")
    print(f"호출 불필요 정답률 {percent(report['no_call_accuracy'])}")
    print(f"평균 응답 시간 {report['avg_sec']:.2f}s")
    print(f"잘린 응답(finish_reason=length) {report['truncated']}개")
    rate = report["tokens_per_s"]
    print(f"토큰/초 {'-' if rate is None else f'{rate:.1f}'}")


# [전체 평가] 문항들을 차례로 평가하고 보고서(dict)를 만든다. 서버 주소, tools, policy 는 밖에서 받는다.
# client 를 주면 서버(url, timeout)를 쓰지 않고 그 client 에 묻는다.
# 보고서 필드:
#   next / full        정확도 (맞은 문항 / 전체), next 는 판정별 개수(counts), 둘 다 종류별(by_kind)
#   combo_accuracy     호출이 2개 이상인 "조합" 문항만 본 full 정확도
#   no_call_accuracy   호출이 필요 없는 문항만 본 next 정확도 (불필요하게 부르지 않는지)
#   avg_sec            요청 한 번당 평균 시간 (문항당이 아님)
#   truncated          잘린 응답 수 (max_tokens 에서 끊겨 호출 JSON 이 깨졌을 수 있음)
#   tokens_per_s       응답들의 평균 토큰/초
def evaluate(
    items: list[Json],
    *,
    url: str,
    tag: str,
    eval_path: str,
    timeout: float,
    max_steps: int,
    verbose: bool,
    tools: list[Json],
    policy: Json,
    client: ChatClient | None = None,
) -> Json:
    # {함수 이름: 인자 스키마}. 가짜 도구 결과에서 호출이 스키마에 맞는지 볼 때 쓴다.
    params = {tool["function"]["name"]: tool["function"]["parameters"] for tool in tools}
    if client is None:
        client = Client(url, timeout, tools)
    results = []
    for index, item in enumerate(items, 1):
        result = run_item(client, item, params, policy, max_steps)
        print_item(index, len(items), result, verbose)
        results.append(result)
    # next 판정별 개수. 예: {"ok": 18, "no_call": 42}
    counts: dict[str, int] = {}
    for result in results:
        counts[result["next"]["verdict"]] = counts.get(result["next"]["verdict"], 0) + 1
    combos = [r for r in results if len(r["expect"]) >= 2]
    no_calls = [r for r in results if not r["expect"]]
    report = {
        "tag": tag,
        "url": url,
        "eval": eval_path,
        "n": len(items),
        "next": {
            "accuracy": ratio(counts.get("ok", 0), len(items)),
            "counts": counts,
            "by_kind": by_kind(results, "next"),
        },
        "full": {
            "accuracy": ratio(sum(r["full"]["verdict"] == "ok" for r in results), len(items)),
            "by_kind": by_kind(results, "full"),
        },
        "combo_accuracy": ratio(sum(r["full"]["verdict"] == "ok" for r in combos), len(combos)),
        "no_call_accuracy": ratio(
            sum(r["next"]["verdict"] == "ok" for r in no_calls), len(no_calls)
        ),
        "avg_sec": client.seconds / client.requests if client.requests else 0.0,
        "truncated": client.truncated,
        "tokens_per_s": sum(client.rates) / len(client.rates) if client.rates else None,
        "items": results,
    }
    print_summary(report)
    return report


# 명령줄 진입점. 평가셋 파일이 없거나 깨졌으면 오류를 stderr 에 찍고 1, 아니면 평가해 결과 JSON 을 쓰고 0.
# (요청 실패나 틀린 답은 점수에 반영될 뿐 종료코드를 바꾸지 않는다)
def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:8080")
    parser.add_argument("--eval", type=Path, default=Path("dataset/llm/eval_set.jsonl"))
    parser.add_argument("--tag", default="model")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--timeout", type=float, default=60)
    parser.add_argument("--max-steps", type=int, default=6)
    parser.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    rows, errors = read_rows(args.eval)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    tools, _, policy = load_all()
    report = evaluate(
        [row for _, row in rows],
        url=args.url,
        tag=args.tag,
        eval_path=str(args.eval),
        timeout=args.timeout,
        max_steps=args.max_steps,
        verbose=args.verbose,
        tools=tools,
        policy=policy,
    )
    out = args.out or Path(f"results_{args.tag}.json")
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
