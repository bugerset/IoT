# LLM 함수 호출 데이터셋

경보 장치의 LLM(FunctionGemma)을 파인튜닝하고 평가하는 데이터입니다. 모든 문장은 한국어입니다.

## 파일

| 파일 | 내용 |
|---|---|
| `train.jsonl` | 학습 데이터 1500행입니다. `python -m llm.make_train_data`가 만듭니다. |
| `eval_set.jsonl` | 평가 문항입니다. AI가 쓴 초안이므로 팀 검수가 필요합니다. (아래 검수 체크리스트) |

## 형식

### train.jsonl

한 줄에 `{"messages": [...]}` 하나입니다. messages는 system, user, (호출과 결과 쌍), 마지막 assistant 순서입니다.

- system: `llm/prompts.py`의 `SYSTEM_PROMPT` (모든 행이 같음)
- 호출: `{"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": ..., "arguments": {...}}}]}` (assistant 메시지 하나에 호출 하나)
- 결과: `{"role": "tool", "name": ..., "content": "<JSON 문자열>"}` (결과 모양은 `docs/alarm-policy.md` 4절)
- 말: `{"role": "assistant", "content": "문장"}`

Colab 노트북은 행 전체를 chat template에 넣고 마지막 assistant 메시지에만 loss를 계산합니다. 그래서 이벤트 하나(notify, set_led, sound_buzzer, 보고 문장)를 단계마다 다른 행으로 만들지 않고, 한 에피소드를 만든 뒤 단계 하나를 무작위로 골라 그 단계까지 자른 행 하나를 냅니다. 행끼리는 서로 독립이며 마지막 메시지가 그 행이 배울 출력입니다.

### eval_set.jsonl

한 줄에 문항 하나입니다.

```json
{"id": "ev-fall_check-01", "kind": "event", "messages": [...], "expect": [{"name": "notify", "arguments": {"reason": "fall_check"}}, ...]}
```

- messages에는 system이 없습니다. 평가 로더가 `SYSTEM_PROMPT`를 붙입니다.
- event: user `[이벤트] 이상 감지`, get_scene 호출, 장면 결과까지가 messages이고, expect는 장면 규칙의 호출 전체(get_scene 제외)입니다. 호출이 없는 규칙이면 `[]`입니다.
- command: messages는 user 하나, expect는 명령의 호출 전체입니다.
- status: messages는 user 하나, expect는 `[get_scene]`입니다.
- no_tool: messages는 user 하나, expect는 `[]`입니다.

## 만드는 명령

저장소 맨 위 폴더에서 실행합니다.

```
python -m llm.make_train_data        # dataset/llm/train.jsonl 생성 (기본 --n 1500 --seed 845)
python -m llm.check_dataset          # train과 eval이 정책과 맞는지, 서로 겹치지 않는지 검사
```

같은 seed와 같은 eval 파일이면 항상 같은 바이트의 파일이 나옵니다. eval 파일을 고치면 train을 다시 만들어야 겹침이 없습니다.

## 종류별 개수 (기본 1500행)

| 종류 | 행 수 | 내용 |
|---|---|---|
| event | 825 | 이벤트 감지 후 get_scene 결과를 보고 notify, set_led, sound_buzzer를 단계별로 부르고 보고합니다. |
| command | 300 | 경보 해제, 부저 끄기, LED 끄기 명령입니다. 말투는 존댓말, 반말, 짧은 말, 보호자 말("괜찮대")을 섞었습니다. |
| status | 120 | "지금 어때?" 같은 질문에 get_scene을 부르고 장면을 말로 알려 줍니다. |
| no_tool | 255 | 인사, 잡담, 장치에 대한 질문, 장치에 없는 기능 요청입니다. 도구 없이 문장으로만 답합니다. |

event의 장면 규칙별 개수입니다. 호출이 있는 6개 규칙은 같은 비중이고, 호출이 없는 `fall_wait`와 `normal`은 그 절반 비중입니다. `fall_wait`와 `normal`은 감지기 오탐에 경보를 울리지 않는 것을 배우게 하려는 행입니다.

| 규칙 | 행 수 |
|---|---|
| `fall_unresponsive` | 123 |
| `fall_acked` | 126 |
| `fall_check` | 104 |
| `fall_wait` | 62 |
| `fall_recovered` | 133 |
| `dark_noise` | 110 |
| `night_walk` | 119 |
| `normal` | 48 |

규칙이 읽지 않는 필드(people, action, conf, duration_s, lying_s, light, impact, imu_lying, wearable_ok)는 유효한 범위에서 무작위로 섞었습니다. 학습 장면은 모두 `valid_scene`을 통과하고, 규칙은 `match_rule`로 정합니다.

## 평가셋과 겹침

학습 문장 중 평가 문장과 같거나 비슷한 것은 만들 때 버립니다. 공백, 대소문자, 끝의 `?!.`를 무시하고 비교하며, `difflib.SequenceMatcher` 유사도가 0.8 이상이면 비슷하다고 봅니다. (예: 평가 "음악 틀어"와 학습 "음악 틀어줘") 이벤트는 user 문장이 항상 같으므로 평가 문항과 같은 장면 dict를 가진 행을 버립니다. 이렇게 해야 외운 것이 아니라 일반화했는지 평가할 수 있습니다. `llm.check_dataset`이 겹침이 0인지 다시 확인합니다.

## 채점

평가셋을 llama-server(OpenAI 호환 `/v1/chat/completions`)에 보내 함수 호출을 채점합니다. 실제 장치는 움직이지 않고, 모델이 부른 호출만 정답과 비교합니다. 서버는 `--jinja`로 띄워야 `tools`가 chat template에 들어갑니다.

```
llama-server -m <모델.gguf> --jinja --port 8080
python -m llm.fc_eval --tag my-model            # results_my-model.json 과 화면 요약
python -m llm.fc_eval --url http://localhost:8080 --eval dataset/llm/eval_set.jsonl --tag my-model --out r.json --timeout 60 --max-steps 6 --verbose
```

문항마다 두 가지로 채점합니다.

- next(다음 호출): 문항 messages 그대로 한 번 요청해 첫 호출 하나가 expect의 첫 호출과 같은지 봅니다. 판정은 `ok`, `no_call`(불러야 하는데 안 부름), `wrong_tool`, `wrong_args`, `unwanted_call`(부르면 안 되는데 부름), `request_failed`입니다. 인자는 대소문자, 앞뒤 공백, 숫자 문자열(`"45"`와 `45`)을 같게 봅니다.
- full(끝까지): 모델이 호출하면 가짜 도구 결과를 붙여 다시 요청하고, 호출 없는 응답이 오거나 `--max-steps`번 요청하면 멈춥니다. 모은 호출 목록이 expect 전체와 같으면 `ok`, 아니면 `mismatch`, 요청이 실패하면 `request_failed`입니다. 상한에서 멈췄으면 `hit_max_steps`가 true입니다.

요청 본문에 `chat_template_kwargs: {"enable_thinking": false}`를 넣어 Qwen3 같은 모델의 생각 모드를 끕니다(학습 데이터에 think가 없고, 켜 두면 `max_tokens` 256 안에 호출 전에 잘립니다).

가짜 도구 결과는 `docs/alarm-policy.md` 4절 모양입니다. 호출이 도구 스키마에 맞지 않으면 `{"ok": false, "error": ...}`를 줍니다. 서버가 꺼져 있거나 오류·시간 초과면 그 문항만 `request_failed`로 치고 나머지를 계속 채점하며, 종료 코드는 0입니다.

결과 파일(`results_<tag>.json`, git에 올리지 않음)의 필드입니다.

| 필드 | 뜻 |
|---|---|
| `tag`, `url`, `eval`, `n` | 모델 이름, 서버 주소, 평가 파일, 문항 수 |
| `next` | `accuracy`, `counts`(판정별 개수), `by_kind`(종류별 `ok`, `n`, `accuracy`) |
| `full` | `accuracy`, `by_kind` |
| `combo_accuracy` | expect 호출이 2개 이상인 문항의 full 정확도 |
| `no_call_accuracy` | expect가 `[]`인 문항의 next 정확도 |
| `avg_sec`, `tokens_per_s` | 요청 1번당 평균 시간, 평균 토큰/초(서버가 `timings`나 `usage`를 주지 않으면 null) |
| `truncated` | `finish_reason`이 `length`(잘림)였던 요청 수입니다. 문항별 `items[].truncated`는 그 문항의 요청 중 하나라도 잘렸는지입니다. 잘린 것과 `no_call`을 구분하는 데 씁니다. |
| `items` | 문항별 `id`, `kind`, `expect`, `next`(`verdict`, `got`, `content`), `full`(`verdict`, `calls`, `hit_max_steps`), `sec` |

## 평가셋 검수 체크리스트

`eval_set.jsonl`은 AI가 쓴 초안입니다. 정답(expect)은 `llm.check_dataset`이 정책으로 다시 계산해 맞는지 확인하지만, 아래는 사람이 직접 봐야 합니다.

- [ ] 장면이 현실적인가요? 경계값(쓰러진 지 정확히 3초와 10초, conf 0.7, 조도 300)에 걸리는 문항이 있는지, 현실에서 일어나지 않을 장면은 없는지 봅니다.
- [ ] 모든 장면 규칙이 문항에 들어 있고, 호출이 없는 규칙(`fall_wait`, `normal`)도 있나요?
- [ ] 우선순위가 헷갈리는 장면이 있나요? 예: 10초가 지난 뒤 응답한 장면, 카메라 밖 낙상, 어둡고 시끄러운데 방금 쓰러진 장면.
- [ ] 명령 문장이 학습 문장과 말투가 겹치지 않고 자연스러운가요? 존댓말, 반말, 짧은 말이 섞여 있는지 봅니다.
- [ ] "소리 꺼줘"처럼 부저인지 경보 전체인지 애매한 문장의 정답이 팀 판단과 같나요?
- [ ] no_tool 문항에 장치에 없는 기능 요청과 장치를 바꾸지 않는 질문이 모두 들어 있나요?
- [ ] 한국어가 어색하거나 오탈자가 있는 문장은 없나요?
- [ ] 팀원이 직접 새로 쓴 문항을 몇 개 섞었나요? (AI가 쓴 말투만 있으면 평가가 쉬워집니다)
- [ ] 고친 뒤 `python -m llm.check_dataset`이 통과하고, `python -m llm.make_train_data`로 train을 다시 만들었나요?
