# llm/finetune.py 테스트. 가짜 토크나이저·모델만 쓴다. (학습, 저장, 실제 모델은 확인하지 않음)
#
# 실행: pytest tests/test_finetune.py
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from llm import finetune

ROOT = Path(__file__).resolve().parent.parent

Json = dict[str, Any]

# 같은 호출을 파싱 결과, FunctionGemma 표기, Qwen3 표기로 적은 것
NOTIFY = ("notify", {"reason": "dark_noise"})
FG_NOTIFY = (
    "<start_function_call>call:notify{reason:<escape>dark_noise<escape>}<end_function_call>"
)
FG_LED = "<start_function_call>call:set_led{mode:<escape>on<escape>}<end_function_call>"
QWEN_NOTIFY = '<tool_call>\n{"name": "notify", "arguments": {"reason": "dark_noise"}}\n</tool_call>'
QWEN_LED = '<tool_call>\n{"name": "set_led", "arguments": {"mode": "on"}}\n</tool_call>'


# torch 같은 학습 패키지를 안 불러와야 함 (새 파이썬에서 확인)
def test_import_does_not_need_training_packages() -> None:
    code = (
        "import sys, llm.finetune\n"
        "heavy = {'torch', 'transformers', 'peft', 'huggingface_hub'}\n"
        "print(sorted(heavy & set(sys.modules)))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], cwd=ROOT, check=True, capture_output=True, text=True
    )
    assert result.stdout == "[]\n"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (FG_NOTIFY + "<start_function_response>", (NOTIFY, 0, "")),
        (QWEN_NOTIFY + "<|im_end|>", (NOTIFY, 0, "")),
        (
            "<start_function_call>call:get_scene{}<end_function_call>",
            (("get_scene", {}), 0, ""),
        ),
        ('<tool_call>{"name": "get_scene"}</tool_call>', (("get_scene", {}), 0, "")),
        (
            (
                "<start_function_call>call:notify{level:3,reason:<escape>a, b}<escape>}"
                "<end_function_call>"
            ),
            (("notify", {"level": "3", "reason": "a, b}"}), 0, ""),
        ),
        ("경보를 껐습니다.<|im_end|>", (None, 0, "경보를 껐습니다.")),
        ("경보를 껐습니다.<end_of_turn>", (None, 0, "경보를 껐습니다.")),
        (FG_NOTIFY + FG_LED, (NOTIFY, 1, "")),
        (f"알립니다.\n{QWEN_NOTIFY}\n{QWEN_LED}\n{QWEN_LED}<|im_end|>", (NOTIFY, 2, "알립니다.")),
    ],
)
# 두 형식, 인자 없는 호출, 호출 없는 문장, 여러 호출
def test_parse_output(text: str, expected: tuple[Any, int, str]) -> None:
    call, extra, content = finetune.parse_output(text)
    assert (call, extra, content.strip()) == expected


@pytest.mark.parametrize(
    ("body", "name"),
    [
        ('{"name": "notify", "arguments": {"reason": "dar', "notify"),
        ('{"name": "notify", "arguments": "dark_noise"}', "notify"),
        ("{깨진 호출", ""),
    ],
)
# 깨진 JSON, dict 아닌 인자 -> 원문을 _raw 로
def test_broken_qwen_call_keeps_raw_text(body: str, name: str) -> None:
    call, _, _ = finetune.parse_output(f"<tool_call>\n{body}\n</tool_call>")
    assert call == (name, {"_raw": body})


# 중괄호 안을 못 읽으면 _raw
def test_broken_functiongemma_arguments_keep_raw_text() -> None:
    call, _, _ = finetune.parse_output(
        '<start_function_call>call:get_scene{"x" 1}<end_function_call>'
    )
    assert call == ("get_scene", {"_raw": '"x" 1'})


# 가짜 토크나이저: 토큰 = 글자 하나. 템플릿은 "도구 이름 + 내용; ..." 이고 <model> 이 답변 시작 표시.
# header_after_tool=False 면 tool 결과 뒤에는 표시를 안 붙여서, 표시를 붙인 prefix 가 안 맞는 경우가 된다.
class TextTokenizer:
    def __init__(self, header_after_tool: bool = True):
        self.header_after_tool = header_after_tool

    def apply_chat_template(
        self,
        messages: list[Json],
        *,
        tools: list[Json],
        tokenize: bool,
        enable_thinking: bool,
        add_generation_prompt: bool = False,
    ) -> str:
        text = "".join(t["function"]["name"] for t in tools)
        previous = ""
        for message in messages:
            header = message["role"] == "assistant" and (
                self.header_after_tool or previous != "tool"
            )
            text += ("<model>" if header else "") + message["content"] + ";"
            previous = message["role"]
        if add_generation_prompt:
            text += "<model>"
        return text

    def __call__(self, text: str, add_special_tokens: bool) -> Json:
        return {"input_ids": [ord(c) for c in text]}


TOOLS_STUB: list[Json] = [{"type": "function", "function": {"name": "TOOL"}}]


# 토큰 id -> 글 (-100 은 뺌)
def decode(ids: list[int]) -> str:
    return "".join(chr(i) for i in ids if i != -100)


@pytest.mark.parametrize(
    ("header_after_tool", "prompt", "answer"),
    [(True, "TOOLq;r;<model>", "a;"), (False, "TOOLq;r;", "a;")],
)
# prefix 가 첫 시도에 맞는 경우와 두 번째에 맞는 경우
def test_encode_labels_only_the_last_answer(
    header_after_tool: bool, prompt: str, answer: str
) -> None:
    messages = [
        {"role": "user", "content": "q"},
        {"role": "tool", "content": "r"},
        {"role": "assistant", "content": "a"},
    ]
    ids, labels = finetune.encode(TextTokenizer(header_after_tool), messages, TOOLS_STUB)
    assert decode(ids) == prompt + answer
    assert labels == [-100] * len(prompt) + ids[len(prompt) :]
    assert decode(labels) == answer


# 두 시도 다 안 맞으면 ValueError
def test_encode_rejects_a_template_it_cannot_split() -> None:
    class Rewriting(TextTokenizer):
        def apply_chat_template(self, messages: list[Json], **kwargs: Any) -> str:
            return f"{len(messages)}개"

    messages = [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]
    with pytest.raises(ValueError):
        finetune.encode(Rewriting(), messages, TOOLS_STUB)


# 가짜 모델: 첫 응답은 5토큰짜리 호출, 두 번째는 최대 길이까지 생성 (torch 가 없으면 건너뜀)
def test_local_client_reads_calls_and_counts_cut_replies() -> None:
    torch = pytest.importorskip("torch")
    seen: list[str] = []

    class Inputs(dict[str, Any]):
        def to(self, device: str) -> "Inputs":
            return self

    class Tokenizer:
        def apply_chat_template(self, messages: list[Json], **kwargs: Any) -> Inputs:
            seen.append(json.dumps([messages, kwargs["tools"]], ensure_ascii=False))
            return Inputs(input_ids=torch.zeros((1, 3), dtype=torch.long))

        def decode(self, ids: Any, skip_special_tokens: bool) -> str:
            return QWEN_NOTIFY if set(ids.tolist()) == {1} else "잘림"

    class Model:
        def __init__(self) -> None:
            self.replies = [(1, 5), (2, 1000)]

        def eval(self) -> None:
            pass

        def generate(self, input_ids: Any, max_new_tokens: int, do_sample: bool) -> Any:
            token, length = self.replies.pop(0)
            new = torch.full((1, min(length, max_new_tokens)), token, dtype=torch.long)
            return torch.cat([input_ids, new], dim=1)

    messages = [{"role": "user", "content": "q"}]
    client = finetune.LocalClient(Model(), Tokenizer(), TOOLS_STUB, "cpu")

    first = client.ask(messages)
    assert (first.call, first.extra_calls, first.finish_reason) == (NOTIFY, 0, "stop")
    assert client.truncated == 0

    second = client.ask(messages)
    assert (second.call, second.content, second.finish_reason) == (None, "잘림", "length")
    assert (client.requests, client.truncated) == (2, 1)
    assert client.rates == [first.tokens_per_s, second.tokens_per_s]
    assert min(client.rates) > 0
    assert client.seconds > 0
    assert seen[0] == json.dumps([messages, TOOLS_STUB], ensure_ascii=False)
