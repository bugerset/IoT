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
{"id": "ev-violence-01", "kind": "event", "messages": [...], "expect": [{"name": "notify", "arguments": {"reason": "violence"}}, ...]}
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
| command | 300 | 경보 해제, 부저 끄기, LED 끄기 명령입니다. 말투는 존댓말, 반말, 짧은 말을 섞었습니다. |
| status | 120 | "지금 어때?" 같은 질문에 get_scene을 부르고 장면을 말로 알려 줍니다. |
| no_tool | 255 | 인사, 잡담, 장치에 대한 질문, 장치에 없는 기능 요청입니다. 도구 없이 문장으로만 답합니다. |

event의 장면 규칙별 개수입니다. 호출이 있는 6개 규칙은 같은 비중이고, 호출이 없는 `fall_wait`와 `normal`은 그 절반 비중입니다. `fall_wait`와 `normal`은 감지기 오탐에 경보를 울리지 않는 것을 배우게 하려는 행입니다.

| 규칙 | 행 수 |
|---|---|
| `fall_unresponsive` | 122 |
| `violence` | 123 |
| `fall_check` | 123 |
| `fall_wait` | 72 |
| `possible_violence` | 118 |
| `fall_recovered` | 103 |
| `dark_noise` | 105 |
| `normal` | 59 |

규칙이 읽지 않는 필드(people, conf, duration_s, posture, lying_s, light)는 유효한 범위에서 무작위로 섞었습니다. 학습 장면은 모두 `valid_scene`을 통과하고, 규칙은 `match_rule`로 정합니다.

## 평가셋과 겹침

학습 문장 중 평가 문장과 같거나 비슷한 것은 만들 때 버립니다. 공백, 대소문자, 끝의 `?!.`를 무시하고 비교하며, `difflib.SequenceMatcher` 유사도가 0.8 이상이면 비슷하다고 봅니다. (예: 평가 "음악 틀어"와 학습 "음악 틀어줘") 이벤트는 user 문장이 항상 같으므로 평가 문항과 같은 장면 dict를 가진 행을 버립니다. 이렇게 해야 외운 것이 아니라 일반화했는지 평가할 수 있습니다. `llm.check_dataset`이 겹침이 0인지 다시 확인합니다.

## 평가셋 검수 체크리스트

`eval_set.jsonl`은 AI가 쓴 초안입니다. 정답(expect)은 `llm.check_dataset`이 정책으로 다시 계산해 맞는지 확인하지만, 아래는 사람이 직접 봐야 합니다.

- [ ] 장면이 현실적인가요? 경계값(누운 지 정확히 3초와 10초, conf 0.7, 조도 300)에 걸리는 문항이 있는지, 현실에서 일어나지 않을 장면은 없는지 봅니다.
- [ ] 모든 장면 규칙이 문항에 들어 있고, 호출이 없는 규칙(`fall_wait`, `normal`)도 있나요?
- [ ] 우선순위가 헷갈리는 장면이 있나요? 예: 쓰러진 사람과 주먹질이 함께 있는 장면, 어둡고 시끄러운데 방금 쓰러진 장면.
- [ ] 명령 문장이 학습 문장과 말투가 겹치지 않고 자연스러운가요? 존댓말, 반말, 짧은 말이 섞여 있는지 봅니다.
- [ ] "소리 꺼줘"처럼 부저인지 경보 전체인지 애매한 문장의 정답이 팀 판단과 같나요?
- [ ] no_tool 문항에 장치에 없는 기능 요청과 장치를 바꾸지 않는 질문이 모두 들어 있나요?
- [ ] 한국어가 어색하거나 오탈자가 있는 문장은 없나요?
- [ ] 팀원이 직접 새로 쓴 문항을 몇 개 섞었나요? (AI가 쓴 말투만 있으면 평가가 쉬워집니다)
- [ ] 고친 뒤 `python -m llm.check_dataset`이 통과하고, `python -m llm.make_train_data`로 train을 다시 만들었나요?
