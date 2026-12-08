import json
import os
import random
import re
import shutil
import time
from typing import Any

from llm.fc_eval import Reply
from tools.check_policy import load_all

Json = dict[str, Any]

# MODEL_CHOICE -> 설정. method: full = 단어 사전(임베딩) 빼고 전부 학습, lora = 작은 보조 가중치만 학습
CONFIGS: dict[str, Json] = {
    "functiongemma": {
        "model_id": "unsloth/functiongemma-270m-it",
        "method": "full",
        "lr": 5e-5,
        "out_dir": "functiongemma-fallcare",
    },
    "qwen3-0.6b": {
        "model_id": "Qwen/Qwen3-0.6B",
        "method": "lora",
        "lr": 2e-4,
        "out_dir": "qwen3-0.6b-fallcare",
    },
}
# BATCH 행씩 ACCUM 번 gradient 를 모은 뒤 한 번 갱신 (1 x 16 = 16행마다 1 step)
# train 은 한 행씩 계산하므로 BATCH 는 1 고정 (메모리 때문)
EPOCHS, BATCH, ACCUM = 2, 1, 16
# 데이터 섞기, LoRA 초기값·dropout 시드
SEED = 845
# 채점 때 응답 하나의 최대 토큰 수 (fc_eval.Client 의 max_tokens 와 같음)
MAX_NEW_TOKENS = 256
# save 가 원본 저장소에서 그대로 복사할 토크나이저 파일 이름 (저장소에 있는 것만)
TOKENIZER_FILES = {
    "tokenizer.json",
    "tokenizer.model",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "chat_template.jinja",
    "vocab.json",
    "merges.txt",
}

# [모델 출력 파싱용 정규식]
# FunctionGemma 호출 하나. (함수 이름, 중괄호 안)을 잡는다.
#   "<start_function_call>call:notify{reason:<escape>dark_noise<escape>}<end_function_call>"
#     -> ("notify", "reason:<escape>dark_noise<escape>")
FG_CALL = re.compile(r"<start_function_call>call:(\w+)\{(.*?)\}<end_function_call>", re.DOTALL)
# 중괄호 안의 인자 하나씩. (키, <escape> 안 값, <escape> 없는 값) 셋 중 값은 한쪽만 채워진다.
#   "level:3,reason:<escape>a, b<escape>" -> [("level", "", "3"), ("reason", "a, b", "")]
#   (<escape> 안에서는 쉼표, } 도 값의 일부)
FG_ARG = re.compile(r"(\w+):(?:<escape>(.*?)<escape>|([^,}]*))", re.DOTALL)
# Qwen3 호출 하나. 태그 안 원문을 잡는다 (JSON 이 깨졌어도 잡힘)
#   '<tool_call>\n{"name": "set_led", "arguments": {"mode": "on"}}\n</tool_call>'
QWEN_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
# 깨진 JSON 에서 함수 이름만이라도 건질 때 씀
QWEN_NAME = re.compile(r'"name"\s*:\s*"(\w+)"')
# 문장에서 지울 끝 표시 토큰들
END_MARKS = re.compile(
    r"<\|im_end\|>|<\|endoftext\|>|<end_of_turn>|<eos>|<pad>|<start_function_response>"
)


# MODEL_CHOICE -> (model, tok). 모델은 fp32 로 받아 device 에 올린다.
# (torch, transformers 는 함수 안에서 import: 없어도 이 파일은 import 됨)
def load(choice: str, device: str) -> tuple[Any, Any]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = CONFIGS[choice]["model_id"]
    tok = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=torch.float32)
    return model.to(device), tok


# 학습 행 하나 -> (토큰 id, labels). 정답(마지막 assistant 메시지)에만 loss 를 걸도록 앞부분은 -100.
#   full   = 전체 대화를 템플릿에 넣은 글
#   prefix = 정답을 뺀 대화를 넣은 글
# 예 (토큰을 글자로 적으면):
#   full   = [질문][답변 시작][정답]
#   prefix = [질문][답변 시작]
#   ids    = [질문][답변 시작][정답]
#   labels = [-100 ...    -100][정답]
def encode(tok: Any, messages: list[Json], tools: list[Json]) -> tuple[list[int], list[int]]:
    template: Json = {"tools": tools, "enable_thinking": False, "tokenize": False}
    full = tok.apply_chat_template(messages, **template)
    # 정답 앞에 "답변 시작" 표시를 붙인 prefix 를 먼저 해 보고, full 의 앞부분이 아니면 안 붙인 것으로 다시 한다.
    # (템플릿과 직전 메시지에 따라 표시가 붙는지가 다를 수 있음. 둘 다 아니면 ValueError)
    for generation in (True, False):
        prefix = tok.apply_chat_template(
            messages[:-1], add_generation_prompt=generation, **template
        )
        if full.startswith(prefix):
            break
    else:
        raise ValueError("프롬프트와 정답을 나눌 수 없음")
    prompt = tok(prefix, add_special_tokens=False)["input_ids"]
    answer = tok(full[len(prefix) :], add_special_tokens=False)["input_ids"]
    return prompt + answer, [-100] * len(prompt) + answer


# 학습하고 모델을 돌려준다. lora 면 PeftModel 로 감싼 것이라 반드시 돌려받은 것을 써야 한다.
# rows: train.jsonl 의 행들. max_rows, max_steps: 짧게 돌려 볼 때의 제한
# (EPOCHS x 행 수가 ACCUM 보다 작으면 한 번도 갱신하지 않음)
# tools 를 상대 경로로 읽으므로 저장소 맨 위 폴더에서 실행
def train(
    model: Any,
    tok: Any,
    rows: list[Json],
    cfg: Json,
    device: str,
    max_rows: int | None = None,
    max_steps: int | None = None,
) -> Any:
    import torch
    from transformers import get_cosine_schedule_with_warmup

    tools = load_all()[0]
    # 모든 행을 미리 토큰으로 바꿔 둔다
    data = [encode(tok, row["messages"], tools) for row in rows[:max_rows]]
    # LoRA 를 붙이기 전에 고정해야 보조 행렬 초기값이 매번 같음
    torch.manual_seed(SEED)
    if cfg["method"] == "full":
        # 단어 사전(임베딩)은 고정하고 나머지를 학습
        for parameter in model.get_input_embeddings().parameters():
            parameter.requires_grad = False
    else:
        # 원래 가중치는 고정하고 층마다 작은 보조 행렬(rank 16)을 붙여 그것만 학습
        from peft import LoraConfig, get_peft_model

        lora = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            task_type="CAUSAL_LM",
            target_modules=[
                "q_proj",
                "k_proj",
                "v_proj",
                "o_proj",
                "gate_proj",
                "up_proj",
                "down_proj",
            ],
        )
        model = get_peft_model(model, lora)
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"학습 파라미터 {sum(p.numel() for p in trainable) / 1e6:.1f}M")

    optimizer = torch.optim.AdamW(trainable, lr=cfg["lr"], weight_decay=0.0)
    # 전체 갱신 횟수. max_steps 로 줄이면 스케줄러도 그 길이에 맞춘다 (warmup 은 5%)
    steps = EPOCHS * len(data) // (BATCH * ACCUM)
    if max_steps is not None:
        steps = min(steps, max_steps)
    scheduler = get_cosine_schedule_with_warmup(optimizer, int(steps * 0.05), steps)
    # compute capability 8 이상 GPU 에서만 bf16 (T4 는 7.5 라 fp32)
    use_bf16 = device == "cuda" and torch.cuda.get_device_capability()[0] >= 8

    rng = random.Random(SEED)
    model.train()
    # batches 는 epoch 를 넘겨 계속 센다 (epoch 끝에 남은 gradient 는 다음으로 이어짐)
    step, batches, start = 0, 0, time.time()
    for epoch in range(EPOCHS):
        order = list(range(len(data)))
        rng.shuffle(order)
        for j in order:
            if step == steps:
                break
            x, y = data[j]
            ids = torch.tensor([x], device=device)
            # 정답 토큰 수. labels 는 앞이 -100, 뒤 k 개가 정답
            k = sum(label != -100 for label in y)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
                # 전체 위치의 logits(길이 x 어휘 262k)는 메모리가 넘쳐서 마지막 k+1 개만 받음.
                # i 번째 logits 는 i+1 번째 토큰을 맞히므로 맨 끝 하나는 버림
                #   x = [p1 p2 a1 a2], k = 2 -> logits 위치 [p2 a1 a2] -> [p2 a1] 로 [a1 a2] 를 맞힘
                logits = model(input_ids=ids, logits_to_keep=k + 1).logits
            loss = torch.nn.functional.cross_entropy(logits[0, :-1].float(), ids[0, -k:]) / ACCUM
            loss.backward()
            batches += 1
            if batches % ACCUM == 0:
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                step += 1
                if step % 10 == 0:
                    # 10 step 마다 출력. loss 는 마지막 행 하나의 값 (평균 아님)
                    print(
                        f"epoch {epoch + 1} step {step}/{steps} "
                        f"loss {loss.item() * ACCUM:.4f} ({time.time() - start:.0f}s)"
                    )
    return model


# cfg["out_dir"] 에 모델을 저장 (GGUF 변환의 입력). lora 면 보조 가중치를 합쳐서 저장한다.
# 토크나이저는 tok 을 다시 저장하지 않고 원본 파일을 복사
# (transformers 가 다시 저장한 것은 GGUF 변환에서 실패할 수 있어서. tok 은 쓰지 않음)
def save(model: Any, tok: Any, cfg: Json, model_id: str) -> None:
    from huggingface_hub import hf_hub_download, list_repo_files

    if cfg["method"] == "lora":
        model = model.merge_and_unload()
    model.save_pretrained(cfg["out_dir"])
    for name in list_repo_files(model_id):
        if name in TOKENIZER_FILES:
            shutil.copy(hf_hub_download(model_id, name), os.path.join(cfg["out_dir"], name))


# FG_CALL 결과 -> (이름, 인자). 값은 모두 문자열. 예: level:3 -> {"level": "3"}
# 중괄호 안에 뭔가 있는데 인자를 하나도 못 읽으면 {"_raw": 원문}
def _fg_call(match: re.Match[str]) -> tuple[str, Json]:
    name, body = match.group(1), match.group(2)
    arguments: Json = {key: text or raw.strip() for key, text, raw in FG_ARG.findall(body)}
    if body.strip() and not arguments:
        arguments = {"_raw": body}
    return name, arguments


# QWEN_CALL 결과 -> (이름, 인자). JSON 이 깨졌거나 모양이 다르면 인자는 {"_raw": 태그 안 원문},
# 이름은 원문에서 찾고 없으면 "" (채점에서 틀린 호출이 됨)
def _qwen_call(match: re.Match[str]) -> tuple[str, Json]:
    body = match.group(1)
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        data = None
    if isinstance(data, dict) and isinstance(data.get("name"), str):
        arguments = data.get("arguments") or {}
        if isinstance(arguments, dict):
            return data["name"], arguments
    found = QWEN_NAME.search(body)
    return found.group(1) if found else "", {"_raw": body}


# 모델이 생성한 글 -> (첫 호출 (이름, 인자) 또는 None, 그 밖의 호출 수, 호출·끝 표시를 뺀 문장)
# 예: "알립니다.<tool_call>{...notify...}</tool_call><|im_end|>" -> (("notify", {..}), 0, "알립니다.")
# 닫는 태그 없이 잘린 호출은 호출로 보지 않는다
def parse_output(text: str) -> tuple[tuple[str, Json] | None, int, str]:
    calls = [_fg_call(m) for m in FG_CALL.finditer(text)]
    calls += [_qwen_call(m) for m in QWEN_CALL.finditer(text)]
    content = END_MARKS.sub("", QWEN_CALL.sub("", FG_CALL.sub("", text))).strip()
    return (calls[0] if calls else None), max(len(calls) - 1, 0), content


# llama-server 없이 메모리의 모델에 바로 묻는 클라이언트. fc_eval.evaluate(client=...) 에 넣는다.
# fc_eval.Client 와 달리 오류를 RequestFailed 로 바꾸지 않아서, 생성 중 오류가 나면 채점이 멈춘다.
class LocalClient:
    def __init__(self, model: Any, tok: Any, tools: list[Json], device: str):
        self.model = model
        self.tok = tok
        self.tools = tools
        self.device = device
        self.seconds = 0.0
        self.requests = 0
        self.truncated = 0
        self.rates: list[float] = []

    # 메시지 목록(인자는 dict 그대로) -> fc_eval.Reply. greedy 로 생성
    def ask(self, messages: list[Json]) -> Reply:
        import torch

        inputs = self.tok.apply_chat_template(
            messages,
            tools=self.tools,
            enable_thinking=False,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
        ).to(self.device)
        self.model.eval()
        start = time.perf_counter()
        with torch.no_grad():
            output = self.model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
        sec = time.perf_counter() - start
        # 출력에서 입력 길이를 빼고 새로 생성한 토큰만
        new = output[0][inputs["input_ids"].shape[1] :]
        # 호출 표시가 특수 토큰일 수 있어서 특수 토큰을 남긴 채 글로 바꾼다
        call, extra, content = parse_output(self.tok.decode(new, skip_special_tokens=False))
        # 최대 토큰까지 갔으면 잘린 것으로 본다
        finish_reason = "length" if len(new) >= MAX_NEW_TOKENS else "stop"
        # 토큰/초. sec 는 generate 전체 시간이라 프롬프트 처리 시간도 들어 있음
        rate = len(new) / sec
        self.seconds += sec
        self.requests += 1
        self.truncated += finish_reason == "length"
        self.rates.append(rate)
        return Reply(call, extra, content, rate, finish_reason)
