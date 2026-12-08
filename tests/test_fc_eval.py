# llm/fc_eval.py 테스트. 가짜 llama-server(http.server, 포트 0)나 가짜 client 로만 채점한다. 실제 서버와 모델은 쓰지 않는다.
#
# 구조: 테스트마다 FakeServer(가짜 서버)를 띄우고, "요청이 오면 무슨 답을 줄지"를 함수(respond)로 정한다.
#   oracle      정답지를 보고 늘 정답을 말하는 서버 (평가기가 만점을 주는지 확인)
#   message(..) 그 밖에 일부러 틀리거나 이상한 답을 만들 때
# 확인하는 것은 평가기의 겉모습(판정, 보고서 값, 서버로 간 요청 모양, 종료코드)뿐이다.
#
# 실행: pytest tests/test_fc_eval.py
import copy
import json
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest

from llm import fc_eval
from llm.prompts import SYSTEM_PROMPT
from tools.check_policy import load_all, valid_scene

ROOT = Path(__file__).resolve().parent.parent
EVAL_PATH = ROOT / "dataset" / "llm" / "eval_set.jsonl"

Json = dict[str, Any]
# 가짜 서버의 응답 규칙: 요청 본문 -> (HTTP 상태코드, 응답 JSON). JSON 이 None 이면 JSON 이 아닌 글자("oops")를 보낸다.
Respond = Callable[[Json], tuple[int, Json | None]]

TOOLS, SCENE_SCHEMA, POLICY = load_all(ROOT)
EVAL_ITEMS: list[Json] = [json.loads(line) for line in EVAL_PATH.read_text("utf-8").splitlines()]


# 모든 테스트를 저장소 맨 위 폴더에서 실행 (평가기가 상대 경로를 쓰므로)
@pytest.fixture(autouse=True)
def in_root(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(ROOT)


# [응답 만들기]
# 서버가 돌려줄 응답 본문(choices[0].message 가 들어 있는 모양)을 만든다.
# calls 는 [(함수 이름, 인자)] 목록. 인자가 dict 면 JSON 문자열로 바꿔 넣고(OpenAI 형식), 문자열이면 그대로 둔다.
# 예: message(calls=[("notify", {"reason": "fall_check"})]) -> 호출 한 개짜리 응답
#     message("네", usage={"completion_tokens": 30}) -> 문장 응답 + 본문에 usage 추가 (extra 는 본문 맨 위에 붙음)
def message(content: str = "", calls: list[tuple[str, Any]] | None = None, **extra: Any) -> Json:
    msg: Json = {"role": "assistant", "content": content}
    if calls:
        msg["tool_calls"] = [
            {
                "id": f"srv_{i}",
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": args if isinstance(args, str) else json.dumps(args),
                },
            }
            for i, (name, args) in enumerate(calls)
        ]
    return {"choices": [{"message": msg}], **extra}


# 호출 없이 문장으로만 하는 응답 ("다 불렀고 끝났다"는 뜻으로도 씀)
def say() -> Json:
    return message("처리했습니다.")


# 정답 호출 하나 {"name", "arguments"} -> 그 호출을 하는 응답
def expect_call(call: Json) -> Json:
    return message(calls=[(call["name"], call["arguments"])])


# [가짜 서버]
# 127.0.0.1 의 빈 포트(0 = OS 가 골라 줌)에 뜨는 HTTP 서버. 요청 본문은 bodies 에 쌓아 두어서
# 테스트가 "평가기가 서버로 무엇을 보냈는지" 나중에 볼 수 있다. 답은 respond(body) 가 정한다.
class FakeServer:
    def __init__(self, respond: Respond):
        self.bodies: list[Json] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self) -> None:
                size = int(self.headers["Content-Length"])
                body = json.loads(self.rfile.read(size))
                outer.bodies.append(body)
                status, payload = respond(body)
                data = json.dumps(payload).encode() if payload is not None else b"oops"
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            # 요청 로그를 터미널에 찍지 않는다
            def log_message(self, *args: Any) -> None:
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.httpd.daemon_threads = True
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"


# with 블록 안에서만 서버를 띄운다 (다른 스레드에서 돌리고, 블록이 끝나면 끈다)
@contextmanager
def serving(respond: Respond) -> Iterator[FakeServer]:
    server = FakeServer(respond)
    thread = threading.Thread(
        target=server.httpd.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
    )
    thread.start()
    try:
        yield server
    finally:
        server.httpd.shutdown()
        server.httpd.server_close()


# 아무도 듣지 않는 주소. 포트를 잠깐 잡았다 놓아서 "서버가 꺼진 상태"를 만든다.
def closed_port_url() -> str:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return f"http://127.0.0.1:{sock.getsockname()[1]}"


# [오라클 가짜 서버] 정답지(EVAL_ITEMS 의 expect)를 보고 언제나 정답을 말하는 서버의 응답 규칙.
# 요청 messages 를 보고 "지금 어느 문항의 몇 번째 호출 차례인지"를 알아내서, expect 의 다음 호출을 돌려준다.
# 다 불렀으면 문장을 돌려준다. (평가기가 모델에게 가짜 결과를 붙여 다시 물을 때마다 차례가 하나씩 넘어감)
#   done: 지금까지 대화에 들어간 assistant 호출 수
#   문항 찾기: 이벤트 문항은 첫 user 가 늘 "[이벤트] 이상 감지" 로 같아서 get_scene 결과(장면)로 찾고,
#             나머지는 첫 user 문장으로 찾는다.
#   이벤트 문항은 대화에 get_scene 호출이 이미 들어 있고 expect 에는 없으므로 done 에서 1 을 뺀다.
#   only_first=True: 첫 호출만 하고 그다음부터는 문장으로 끝낸다 (조합을 덜 부르는 모델 흉내)
def oracle(body: Json, only_first: bool = False) -> Json:
    messages = body["messages"][1:]  # 맨 앞 system 은 뺀다
    done = sum(1 for m in messages if m["role"] == "assistant" and m.get("tool_calls"))
    first_tool = next((m["content"] for m in messages if m["role"] == "tool"), None)
    if messages[0]["content"] == "[이벤트] 이상 감지":
        done -= 1
        match = [
            i
            for i in EVAL_ITEMS
            if i["kind"] == "event" and i["messages"][2]["content"] == first_tool
        ]
    else:
        match = [i for i in EVAL_ITEMS if i["messages"][0]["content"] == messages[0]["content"]]
    expect = match[0]["expect"]
    if done < len(expect) and not (only_first and done >= 1):
        return expect_call(expect[done])
    return say()


# 응답 본문만 만드는 함수 -> 항상 상태 200 으로 보내는 respond
def respond_with(make: Callable[[Json], Json]) -> Respond:
    return lambda body: (200, make(body))


# 평가기(main)를 items 로 한 번 돌린다 -> (종료코드, 결과 JSON). extra 는 명령줄 옵션 (예: "--max-steps", "1").
# 결과 파일이 안 만들어졌으면 JSON 대신 {}.
def run(tmp_path: Path, url: str, items: list[Json], *extra: str) -> tuple[int, Json]:
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text("\n".join(json.dumps(i, ensure_ascii=False) for i in items), "utf-8")
    out = tmp_path / "out.json"
    code = fc_eval.main(
        ["--url", url, "--eval", str(eval_file), "--tag", "t", "--out", str(out), *extra]
    )
    return code, json.loads(out.read_text("utf-8")) if out.exists() else {}


# 평가셋에서 종류가 kind 이고 정답 호출이 n_expect 개인 문항 하나. 예: pick("event", 3) -> 호출 3개짜리 이벤트
def pick(kind: str, n_expect: int) -> Json:
    return next(i for i in EVAL_ITEMS if i["kind"] == kind and len(i["expect"]) == n_expect)


# [채점 결과]
# 늘 정답만 말하는 서버면 next, full, 조합, 호출 불필요가 전부 100%
def test_oracle_server_gets_everything_right(tmp_path: Path) -> None:
    with serving(respond_with(oracle)) as server:
        code, report = run(tmp_path, server.url, EVAL_ITEMS)
    assert code == 0
    assert report["n"] == 72
    assert report["next"]["accuracy"] == 1.0
    assert report["full"]["accuracy"] == 1.0
    assert report["combo_accuracy"] == 1.0
    assert report["no_call_accuracy"] == 1.0
    assert all(not r["full"]["hit_max_steps"] for r in report["items"])


# HTTP 없이 oracle 의 답을 바로 돌려주는 가짜 client
class OracleClient:
    def __init__(self) -> None:
        self.seconds = 0.0
        self.requests = 0
        self.truncated = 0
        self.rates: list[float] = []

    def ask(self, messages: list[Json]) -> fc_eval.Reply:
        self.requests += 1
        return fc_eval.parse_reply(oracle({"messages": messages}), 0.0)


# client 를 주면 서버(여기선 꺼진 주소)를 안 쓰고도 정답 서버와 같은 점수, 같은 요청 수
def test_given_client_scores_like_the_oracle_server(tmp_path: Path) -> None:
    with serving(respond_with(oracle)) as server:
        _, by_server = run(tmp_path, server.url, EVAL_ITEMS)
        requests = len(server.bodies)
    client = OracleClient()
    by_client = fc_eval.evaluate(
        EVAL_ITEMS,
        url=closed_port_url(),
        tag="t",
        eval_path="x",
        timeout=5,
        max_steps=6,
        verbose=False,
        tools=TOOLS,
        policy=POLICY,
        client=client,
    )
    for key in ("n", "next", "full", "combo_accuracy", "no_call_accuracy", "truncated"):
        assert by_client[key] == by_server[key]
    assert by_client["full"]["accuracy"] == 1.0
    assert client.requests == requests


# 문장으로만 답하는 서버: 호출이 필요 없는 19문항만 ok, 나머지 53문항은 no_call
def test_server_that_never_calls(tmp_path: Path) -> None:
    with serving(respond_with(lambda body: message("모르겠습니다."))) as server:
        code, report = run(tmp_path, server.url, EVAL_ITEMS)
    assert code == 0
    assert report["next"]["counts"] == {"ok": 19, "no_call": 53}
    assert report["next"]["accuracy"] == 19 / 72
    assert report["no_call_accuracy"] == 1.0
    assert all(r["next"]["verdict"] == "ok" for r in report["items"] if r["expect"] == [])
    assert all(r["next"]["content"] == "모르겠습니다." for r in report["items"])


# next 판정 종류별로 한 번씩. 서버가 같은 답만 되풀이하므로 --max-steps 1 로 첫 응답만 보고 끝낸다.
@pytest.mark.parametrize(
    ("item", "answer", "verdict"),
    [
        # 정답은 notify 인데 set_led 를 불렀다
        (pick("event", 3), message(calls=[("set_led", {"mode": "on"})]), "wrong_tool"),
        # 도구는 맞는데 reason 이 다르다
        (pick("event", 3), message(calls=[("notify", {"reason": "dark_noise"})]), "wrong_args"),
        # 호출이 필요 없는 문항인데 불렀다
        (
            pick("no_tool", 0),
            message(calls=[("notify", {"reason": "fall_check"})]),
            "unwanted_call",
        ),
        # 인자가 깨진 JSON ('{"reason": "fal') 이면 인자를 못 읽은 것으로 보고 wrong_args
        (pick("event", 3), message(calls=[("notify", '{"reason": "fal')]), "wrong_args"),
        # 상태 확인 문항은 get_scene 호출이 정답
        (pick("status", 1), message(calls=[("get_scene", {})]), "ok"),
    ],
)
def test_verdicts(tmp_path: Path, item: Json, answer: Json, verdict: str) -> None:
    with serving(respond_with(lambda body: answer)) as server:
        code, report = run(tmp_path, server.url, [item], "--max-steps", "1")
    assert code == 0
    assert report["items"][0]["next"]["verdict"] == verdict
    assert report["next"]["counts"] == {verdict: 1}


# 인자를 대소문자와 앞뒤 공백만 바꿔 보내도 정답 (예: "dark_noise" -> " DARK_NOISE ")
def test_case_and_spacing_do_not_matter(tmp_path: Path) -> None:
    # 오라클의 정답 호출에서 인자 값을 모두 대문자 + 앞뒤 공백으로 바꾼다
    def messy(body: Json) -> Json:
        reply = oracle(body)
        for call in reply["choices"][0]["message"].get("tool_calls", []):
            function = call["function"]
            args = json.loads(function["arguments"])
            function["arguments"] = json.dumps({k: f" {v.upper()} " for k, v in args.items()})
        return reply

    with serving(respond_with(messy)) as server:
        _, report = run(tmp_path, server.url, EVAL_ITEMS)
    assert report["next"]["accuracy"] == 1.0
    assert report["full"]["accuracy"] == 1.0


# 정답 level 이 숫자 3 일 때 모델이 문자열 "3" 으로 보내도 같게 본다
def test_numeric_strings_equal_numbers(tmp_path: Path) -> None:
    item = {
        "id": "n-1",
        "kind": "command",
        "messages": [{"role": "user", "content": "x"}],
        "expect": [{"name": "notify", "arguments": {"reason": "dark_noise", "level": 3}}],
    }
    answer = message(calls=[("notify", {"reason": "dark_noise", "level": "3"})])
    with serving(respond_with(lambda body: answer)) as server:
        _, report = run(tmp_path, server.url, [item], "--max-steps", "1")
    assert report["items"][0]["next"]["verdict"] == "ok"


# [full 채점 (끝까지)]
# 첫 호출만 맞히고 나머지를 안 부르면: next 는 ok, full 은 mismatch (3개 중 1개만 불렀으므로)
def test_only_first_call_then_stop(tmp_path: Path) -> None:
    item = pick("event", 3)
    with serving(respond_with(lambda body: oracle(body, only_first=True))) as server:
        _, report = run(tmp_path, server.url, [item])
    result = report["items"][0]
    assert result["next"]["verdict"] == "ok"
    assert result["full"]["verdict"] == "mismatch"
    assert len(result["full"]["calls"]) == 1
    assert report["full"]["accuracy"] == 0.0
    assert report["combo_accuracy"] == 0.0


# 서버가 호출만 끝없이 하면 --max-steps 번째 요청에서 멈춘다 (서버가 받은 요청 수 == 4)
def test_endless_calls_stop_at_max_steps(tmp_path: Path) -> None:
    item = pick("event", 3)
    answer = message(calls=[("notify", {"reason": "fall_check"})])
    with serving(respond_with(lambda body: answer)) as server:
        _, report = run(tmp_path, server.url, [item], "--max-steps", "4")
        assert len(server.bodies) == 4
    full = report["items"][0]["full"]
    assert full["hit_max_steps"] is True
    assert full["verdict"] == "mismatch"


# [가짜 도구 결과]
# 스키마에 안 맞는 호출 (set_led 의 mode 가 "purple"): 모델에게 {"ok": False, ...} 오류 결과를 돌려준다.
# 그 tool 메시지는 바로 앞 호출의 id 와 짝이 맞아야 한다.
def test_invalid_call_gets_error_result(tmp_path: Path) -> None:
    item = pick("command", 3)

    # 도구 결과가 붙은 요청이면 문장으로 끝내고, 아니면 잘못된 호출을 한다
    def answer(body: Json) -> Json:
        if body["messages"][-1]["role"] == "tool":
            return say()
        return message(calls=[("set_led", {"mode": "purple"})])

    with serving(respond_with(answer)) as server:
        _, report = run(tmp_path, server.url, [item])
    second = server.bodies[1]["messages"]  # 두 번째 요청 = 첫 호출에 오류 결과가 붙어서 온 것
    assert second[-1]["role"] == "tool"
    assert json.loads(second[-1]["content"])["ok"] is False
    assert second[-1]["tool_call_id"] == second[-2]["tool_calls"][0]["id"]
    assert report["items"][0]["full"]["verdict"] == "mismatch"


# 없는 함수 (open_door) 도 오류 결과를 돌려준다
def test_unknown_function_gets_error_result(tmp_path: Path) -> None:
    def answer(body: Json) -> Json:
        if body["messages"][-1]["role"] == "tool":
            return say()
        return message(calls=[("open_door", {})])

    with serving(respond_with(answer)) as server:
        run(tmp_path, server.url, [pick("no_tool", 0)])
    assert json.loads(server.bodies[1]["messages"][-1]["content"])["ok"] is False


# 올바른 호출의 결과는 정책대로: notify fall_unresponsive -> level emergency, 사이렌 -> pattern siren
def test_tool_results_follow_policy(tmp_path: Path) -> None:
    with serving(respond_with(oracle)) as server:
        run(tmp_path, server.url, [pick("event", 3)])
    tool_contents = [
        json.loads(b["messages"][-1]["content"])
        for b in server.bodies
        if b["messages"][-1]["role"] == "tool"
    ]
    assert {"ok": True, "level": "emergency"} in tool_contents
    assert {"ok": True, "pattern": "siren"} in tool_contents


# 상태 확인 문항은 대화에 장면이 없으므로, get_scene 결과로 평가기가 정한 장면(FIXED_SCENE)이 가고 그 장면은 유효해야 한다
def test_status_item_gets_valid_fixed_scene(tmp_path: Path) -> None:
    with serving(respond_with(oracle)) as server:
        run(tmp_path, server.url, [pick("status", 1)])
    scene = json.loads(server.bodies[1]["messages"][-1]["content"])
    assert valid_scene(scene, SCENE_SCHEMA, POLICY) == []


# [요청 실패 (request_failed)]
# 서버가 꺼져 있으면 모든 문항이 request_failed. 평가는 멈추지 않고 종료코드는 0.
def test_unreachable_server_is_request_failed(tmp_path: Path) -> None:
    code, report = run(tmp_path, closed_port_url(), EVAL_ITEMS[:3])
    assert code == 0
    assert report["next"]["counts"] == {"request_failed": 3}
    assert [r["full"]["verdict"] for r in report["items"]] == ["request_failed"] * 3


# HTTP 500 도 request_failed
def test_http_500_is_request_failed(tmp_path: Path) -> None:
    with serving(lambda body: (500, {"error": "boom"})) as server:
        code, report = run(tmp_path, server.url, EVAL_ITEMS[:3])
    assert code == 0
    assert report["next"]["counts"] == {"request_failed": 3}


# 응답이 --timeout 보다 늦으면 request_failed. 서버는 1초 자는데 0.2초만 기다리므로 평균 시간이 0.9초보다 짧다.
def test_timeout_is_request_failed(tmp_path: Path) -> None:
    def slow(body: Json) -> tuple[int, Json]:
        time.sleep(1)
        return 200, say()

    with serving(slow) as server:
        code, report = run(tmp_path, server.url, EVAL_ITEMS[:2], "--timeout", "0.2")
    assert code == 0
    assert report["next"]["counts"] == {"request_failed": 2}
    assert report["avg_sec"] < 0.9


# 응답이 JSON 이 아니면 ("oops") request_failed
def test_garbage_body_is_request_failed(tmp_path: Path) -> None:
    with serving(lambda body: (200, None)) as server:
        code, report = run(tmp_path, server.url, EVAL_ITEMS[:2])
    assert code == 0
    assert report["next"]["counts"] == {"request_failed": 2}


# 첫 요청만 실패(500)해도 그 문항만 request_failed 고 나머지 문항은 정상으로 채점된다
def test_failure_does_not_stop_other_items(tmp_path: Path) -> None:
    items = [pick("no_tool", 0), pick("command", 3), pick("status", 1)]
    seen = []

    def flaky(body: Json) -> tuple[int, Json | None]:
        seen.append(1)
        return (500, {}) if len(seen) == 1 else (200, oracle(body))

    with serving(flaky) as server:
        code, report = run(tmp_path, server.url, items)
    assert code == 0
    assert [r["next"]["verdict"] for r in report["items"]] == ["request_failed", "ok", "ok"]
    assert [r["full"]["verdict"] for r in report["items"]] == ["request_failed", "ok", "ok"]


# 첫 응답은 정상인데 도구 결과를 붙여 다시 물을 때 실패하면: next 는 ok, full 은 request_failed
def test_failure_in_later_step_is_request_failed(tmp_path: Path) -> None:
    def answer(body: Json) -> tuple[int, Json]:
        if body["messages"][-1]["role"] == "tool":
            return 500, {}
        return 200, oracle(body)

    with serving(answer) as server:
        _, report = run(tmp_path, server.url, [pick("command", 3)])
    result = report["items"][0]
    assert result["next"]["verdict"] == "ok"
    assert result["full"]["verdict"] == "request_failed"


# [서버로 간 요청의 모양]
# 서버가 받은 요청 본문을 전부 확인한다.
#   - 평가셋 문항은 평가 중에 바뀌지 않는다 (to_wire 가 사본을 쓴다)
#   - 맨 앞이 SYSTEM_PROMPT, tools / temperature 0 / thinking 끔
#   - OpenAI 형식: 호출의 arguments 는 JSON 문자열, 다음 메시지는 tool 이고 tool_call_id 가 호출 id 와 같다, id 는 겹치지 않는다
def test_request_body_shape(tmp_path: Path) -> None:
    items = [pick("event", 3), pick("command", 3), pick("status", 1)]
    snapshot = copy.deepcopy(items)
    with serving(respond_with(oracle)) as server:
        report = fc_eval.evaluate(
            items,
            url=server.url,
            tag="t",
            eval_path="x",
            timeout=5,
            max_steps=6,
            verbose=False,
            tools=TOOLS,
            policy=POLICY,
        )
    assert items == snapshot
    assert report["full"]["accuracy"] == 1.0
    assert len(server.bodies) > 3
    for body in server.bodies:
        assert body["messages"][0] == {"role": "system", "content": SYSTEM_PROMPT}
        assert body["tools"] == TOOLS
        assert body["temperature"] == 0
        assert body["chat_template_kwargs"]["enable_thinking"] is False
        ids = []
        messages = body["messages"]
        for i, msg in enumerate(messages):
            if msg["role"] == "assistant" and msg.get("tool_calls"):
                (tool_call,) = msg["tool_calls"]
                assert isinstance(tool_call["function"]["arguments"], str)
                json.loads(tool_call["function"]["arguments"])
                assert messages[i + 1]["role"] == "tool"
                assert messages[i + 1]["tool_call_id"] == tool_call["id"]
                ids.append(tool_call["id"])
        assert len(ids) == len(set(ids))
    assert any(len(b["messages"]) >= 5 for b in server.bodies)


# 첫 응답은 next 와 full 이 같이 쓰므로 다시 묻지 않는다.
# 요청 수: no_tool 문항 1번 + 이벤트 문항 4번 (호출 3번 + 마지막 문장 받기)
def test_first_request_is_reused(tmp_path: Path) -> None:
    items = [pick("no_tool", 0), pick("event", 3)]
    with serving(respond_with(oracle)) as server:
        run(tmp_path, server.url, items)
    assert len(server.bodies) == 1 + 4


# 한 응답에 호출이 둘이면 첫 번째만 채점에 쓰고, 나머지 개수는 extra_calls 에 센다
def test_extra_calls_are_counted_and_first_is_used(tmp_path: Path) -> None:
    item = pick("event", 3)
    first, second = item["expect"][:2]
    answer = message(
        calls=[(first["name"], first["arguments"]), (second["name"], second["arguments"])]
    )
    with serving(respond_with(lambda body: answer)) as server:
        _, report = run(tmp_path, server.url, [item], "--max-steps", "1")
    assert report["items"][0]["next"]["verdict"] == "ok"
    assert report["items"][0]["next"]["extra_calls"] == 1


# [보고서]
# 잘린 응답 (finish_reason == "length"): 응답이 하나라도 잘린 문항은 truncated True, 전체 잘린 응답 수는 report["truncated"].
# 아래는 command 문항(items[1])의 모든 응답을 잘린 것으로 만든다. no_tool 문항의 요청 1개를 뺀 나머지가 모두 그 문항의 것이다.
def test_truncated_replies_are_counted_and_marked(tmp_path: Path) -> None:
    items = [pick("no_tool", 0), pick("command", 3)]

    def cut(body: Json) -> Json:
        reply = oracle(body)
        if body["messages"][1]["content"] == items[1]["messages"][0]["content"]:
            reply["choices"][0]["finish_reason"] = "length"
        return reply

    with serving(respond_with(cut)) as server:
        _, report = run(tmp_path, server.url, items)
    assert [r["truncated"] for r in report["items"]] == [False, True]
    assert report["truncated"] == len(server.bodies) - 1 > 0


# 보고서와 문항 결과의 필드 이름·구조, 토큰/초는 서버가 준 timings(10.0, 20.0)의 평균 15.0
def test_report_fields_and_tokens_per_s_from_timings(tmp_path: Path) -> None:
    items = [i for i in EVAL_ITEMS if i["kind"] == "no_tool"][:2]
    rates = iter([10.0, 20.0])
    with serving(
        respond_with(lambda body: message("네", timings={"predicted_per_second": next(rates)}))
    ) as server:
        code, report = run(tmp_path, server.url, items)
    assert code == 0
    assert set(report) == {
        "tag", "url", "eval", "n", "next", "full", "combo_accuracy", "no_call_accuracy",
        "avg_sec", "tokens_per_s", "truncated", "items",
    }  # fmt: skip
    assert report["tag"] == "t"
    assert report["url"] == server.url
    assert set(report["next"]) == {"accuracy", "counts", "by_kind"}
    assert report["next"]["by_kind"] == {"no_tool": {"ok": 2, "n": 2, "accuracy": 1.0}}
    assert set(report["full"]) == {"accuracy", "by_kind"}
    assert report["combo_accuracy"] is None  # 호출 2개 이상인 문항이 없으면 계산할 수 없어 None
    assert report["tokens_per_s"] == 15.0
    assert report["avg_sec"] >= 0
    item = report["items"][0]
    assert set(item) == {"id", "kind", "expect", "next", "full", "truncated", "sec"}
    assert set(item["next"]) == {"verdict", "got", "content"}
    assert set(item["full"]) == {"verdict", "calls", "hit_max_steps"}


# timings 가 없으면 usage 의 토큰 수(30) / 걸린 시간으로 계산하고, usage 도 없으면 None
def test_tokens_per_s_falls_back_to_usage_then_none(tmp_path: Path) -> None:
    items = [pick("no_tool", 0)]
    with serving(
        respond_with(lambda body: message("네", usage={"completion_tokens": 30}))
    ) as server:
        _, report = run(tmp_path, server.url, items)
    assert report["tokens_per_s"] is not None and report["tokens_per_s"] > 0
    with serving(respond_with(lambda body: message("네"))) as server:
        _, report = run(tmp_path, server.url, items)
    assert report["tokens_per_s"] is None


# [명령줄 실행]
# python -m llm.fc_eval 로 실제로 실행: 결과 파일이 써지고 진행 줄("[ 1/1]")이 출력된다
def test_cli_writes_results_file(tmp_path: Path) -> None:
    eval_file = tmp_path / "eval.jsonl"
    eval_file.write_text(json.dumps(pick("no_tool", 0), ensure_ascii=False) + "\n", "utf-8")
    out = tmp_path / "result.json"
    with serving(respond_with(oracle)) as server:
        proc = subprocess.run(
            [
                sys.executable, "-m", "llm.fc_eval", "--url", server.url, "--tag", "t",
                "--eval", str(eval_file), "--out", str(out),
            ],
            cwd=ROOT, check=False, capture_output=True, text=True, timeout=60,
        )  # fmt: skip
    assert proc.returncode == 0, proc.stderr
    assert json.loads(out.read_text("utf-8"))["n"] == 1
    assert "[ 1/1]" in proc.stdout


# 평가셋 파일이 없으면 stderr 에 파일 이름을 찍고 종료코드 1, 결과 파일은 만들지 않는다
def test_cli_missing_eval_file_exits_1(tmp_path: Path) -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "llm.fc_eval", "--eval", str(tmp_path / "nope.jsonl"),
         "--out", str(tmp_path / "o.json")],
        cwd=ROOT, check=False, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert proc.returncode == 1
    assert "nope.jsonl" in proc.stderr
    assert not (tmp_path / "o.json").exists()
