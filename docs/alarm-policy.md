# 경보 정책

이 문서는 `tools/alarm_policy.json`, `tools/schema.json`, `tools/scene_schema.json`의 내용을 사람이 읽기 쉽게 풀어 쓴 것입니다. 세 JSON이 서로 맞는지는 `python -m tools.check_policy`가 검사하고, 이 문서에 모든 규칙·명령 id가 적혀 있는지도 함께 확인합니다.

## 1. 한눈에

### 장면 규칙

위에서부터 차례로 보고 처음으로 맞는 규칙 하나만 적용합니다. 수준은 규칙의 첫 notify 사유에 해당하는 값이고, notify가 없으면 none입니다. 순서는 none < info < warning < emergency입니다.

| id | 조건 | 호출 (이 순서) | 수준 | 이유 |
|---|---|---|---|---|
| `fall_unresponsive` | fall_state=fallen, lying_level=long, ack=false | notify fall_unresponsive, set_led blink_fast, sound_buzzer siren | emergency | 쓰러지고 10초가 지나도 흔들어 응답하지 않으면 가장 위급합니다. |
| `fall_acked` | fall_state=fallen, ack=true | notify fall_acked, set_led on, sound_buzzer off | info | 착용자가 괜찮다고 응답하면 부저를 끄고 불은 켠 채 알립니다. |
| `fall_check` | fall_state=fallen, lying_level이 short 또는 long | notify fall_check, set_led on, sound_buzzer short | warning | 쓰러진 뒤 일정 시간이 지나면 괜찮은지 확인을 요청합니다. |
| `fall_wait` | fall_state=fallen | (없음) | none | 쓰러진 직후 3초 미만에는 아직 아무것도 하지 않고, 다른 규칙으로 새지 않게 막습니다. |
| `fall_recovered` | fall_state=recovered | notify fall_recovered | info | 쓰러졌던 사람이 일어났음을 알립니다. |
| `dark_noise` | is_dark=true, loud=true | notify dark_noise, set_led on | info | 어두운데 큰 소리가 나면 알리고 불을 켭니다. |
| `night_walk` | is_dark=true, posture=standing | set_led on | none | 어두운데 서서 움직이면 넘어지지 않도록 무드등을 켭니다. |
| `normal` | 무조건 | (없음) | none | 위 어느 것에도 해당하지 않으면 아무것도 하지 않습니다. |

`fall_wait`가 `dark_noise`보다 앞에 있는 이유는, 어둡고 시끄러운 곳에서 방금 쓰러진 사람이 `dark_noise`로 처리되는 것을 막기 위해서입니다.

카메라 밖 낙상도 별도 규칙 없이 위 규칙을 그대로 탑니다. 보고 문장에서 people이 0이면 "카메라 밖"이라고 말합니다.

### 사용자 명령

| id | 말 예시 | 호출 |
|---|---|---|
| `alarm_off` | 경보 꺼줘, 다 꺼, 괜찮아 경보 멈춰 | notify alarm_cleared, set_led off, sound_buzzer off |
| `buzzer_off` | 부저만 꺼, 소리 꺼줘 | sound_buzzer off |
| `led_off` | 불 꺼, LED 꺼줘 | set_led off |
| `status` | 지금 어때?, 상황 알려줘 | get_scene |

### 호출이 없는 말

도구가 필요 없는 말은 호출 없이 문장으로만 답하며, 정책 JSON의 commands에는 넣지 않습니다. 예를 들어 "안녕", "고마워" 같은 인사나 "에어컨 켜줘"처럼 없는 기능을 요청하는 말입니다.

### 호출 규칙

- 한 규칙·명령 안에서 같은 함수는 한 번만 부릅니다.
- 호출 순서는 get_scene, notify, set_led, sound_buzzer이며 있는 것만 이 상대 순서를 지킵니다.
- notify를 먼저 부르는 이유: LLM이 판단하는 것은 사유를 고르는 한 번뿐이고, 뒤의 LED·부저 호출은 그 사유를 따라 쓰기만 하면 됩니다. 작은 모델이 턴마다 따로 판단하다가 `blink_fast`와 `short`처럼 단계가 섞인 조합을 내는 것을 막습니다. 대신 부저는 LLM 한 턴만큼 늦게 울립니다.

## 2. 장면 필드와 시간 창

get_scene이 돌려주는 장면 JSON의 필드입니다. 전부 필수이고 다른 필드는 올 수 없습니다.

| 필드 | 타입 | 뜻 |
|---|---|---|
| people | 0 이상의 정수 | 보이는 사람 수입니다. |
| action | normal, fall | 최근 window_s초 안에서 가장 이상했던 동작입니다. (fall > normal) |
| conf | 0~1 실수 | 그 동작의 확신도입니다. |
| confident | 참거짓 | conf >= confident_conf입니다. (코드가 계산) |
| duration_s | 0 이상의 실수 | 그 동작이 이어진 시간입니다. |
| posture | none, standing, sitting, lying | 지금 자세입니다. (관절 좌표 규칙) 사람이 없으면 none입니다. |
| lying_s | 0 이상의 실수 | fall_state가 fallen이면 fallen이 된 시각부터 지난 초, 아니면 카메라에서 계속 누워 있은 시간입니다. |
| lying_level | none, short, long | lying_s >= lying_long_s이면 long, >= lying_short_s이면 short, 아니면 none입니다. (코드가 계산) |
| fall_state | none, fallen, recovered | fallen은 쓰러진 뒤 일어난 것이 확인되지 않은 상태, recovered는 쓰러진 뒤 일어나 recovered_hold_s초 동안 유지되는 상태입니다. |
| light | 0~1023 정수 | 조도 ADC 값입니다. (lux가 아님) |
| is_dark | 참거짓 | light < dark_below입니다. (코드가 계산) |
| loud | 참거짓 | 최근 window_s초 안에 큰 소리가 있었는지입니다. |
| impact | 참거짓 | 허리 IMU에 최근 몇 초 안에 충격이 있었는지입니다. |
| imu_lying | 참거짓 | 허리 IMU가 일정 시간 이상 누운 자세인지입니다. |
| wearable_ok | 참거짓 | 허리 IMU(BLE)가 연결돼 있는지입니다. |
| ack | 참거짓 | 착용자가 보드를 흔들어 괜찮다고 응답했는지입니다. |

impact, imu_lying, wearable_ok, ack는 착용자 한 명의 값입니다.

문턱값은 `alarm_policy.json`의 scene_thresholds에 있습니다. window_s=2, confident_conf=0.7, dark_below=300, lying_short_s=3, lying_long_s=10, recovered_hold_s=10입니다.

시간 창은 이렇습니다. action과 loud는 "최근 window_s초" 동안의 값이고, 이벤트용 장면은 이벤트가 난 순간의 스냅샷입니다. impact를 기억하는 시간은 imu_lying이 확정되는 시간보다 길어야 합니다.

규칙의 조건(when)은 같음 비교와 `{"in": [...]}` 두 가지뿐이고 숫자 비교는 없습니다. 숫자는 코드가 단계 필드(confident, lying_level, is_dark)로 바꿔서 줍니다.

장면은 서로 모순되면 안 되며, 이 일관성은 `valid_scene`이 검사합니다.

- people이 0이면 action은 normal, posture는 none입니다.
- wearable_ok가 false이면 impact, imu_lying은 false입니다. (ack는 이미 판정된 값이라 유지할 수 있음)
- ack가 true이면 fall_state는 fallen이고 lying_level은 none이 아닙니다.
- fall_state가 fallen이면 posture가 lying이거나 people이 0이거나 imu_lying이 true입니다.
- fall_state가 recovered이면 posture가 standing 또는 sitting이거나, people이 0이고 imu_lying이 false입니다.
- posture가 standing 또는 sitting이면 lying_s는 0입니다. 단, fall_state가 fallen이면 예외입니다.
- lying_level, is_dark, confident는 문턱값으로 계산한 값과 같습니다.

## 3. 이벤트 정의

이 부분은 조각 8과 13이 구현합니다.

- 감지 루프가 주기적으로 `match_rule(scene)`을 계산하고, 결과 규칙 id가 바뀐 순간이 이벤트 후보입니다.
- 이벤트의 user 문장은 `[이벤트] 이상 감지` 하나입니다.
- 경보는 걸어 둡니다(latch). warning 이상만 걸고 info는 걸지 않습니다.
- LLM을 부르는 조건은 아래 중 하나입니다.
  - 지금 걸린 경보 수준보다 높은 규칙
  - LED·부저를 건드리지 않고 notify만 하는 규칙 (`fall_recovered`)
  - 예외 `fall_acked`: 항상 부르고, 처리한 뒤 걸린 경보를 none으로 내립니다.
  - 예외 `night_walk`: 걸린 경보가 없고 LED가 꺼져 있을 때만 부릅니다.
- 낙상이 끝나면(fallen을 벗어나면) 부저가 siren이 아닌 한 걸린 경보를 풉니다.
- 낙상이 끝나는 것만으로는 사이렌이 꺼지지 않습니다. 사이렌은 alarm_off, buzzer_off 명령, 착용자 응답(`fall_acked`)으로 꺼집니다.
- 다만 `fall_recovered`(다시 일어남)를 처리하면 사이렌이 남아 있어도 걸린 경보를 none으로 내립니다. 그래야 사이렌 중에 일어났다가 다시 쓰러졌을 때 보호자가 "일어났습니다"를 마지막 알림으로 받은 채 남지 않고, 확인 단계(fall_check)부터 다시 알림을 받습니다.
- 경보 해제(`alarm_off`)는 명령의 호출 세 개가 모두 실행된 뒤에 걸린 경보를 풉니다. LLM이 중간에 멈추면 남은 호출을 코드가 정책대로 마저 실행합니다.
- 보호자의 "괜찮으신 거지?"처럼 묻는 말은 해제로 받지 않습니다. 끄라는 말("꺼 줄래?" 포함)이나 묻지 않고 괜찮다고 전하는 말("괜찮대")만 해제합니다.
- 불 끄기(`led_off`)·부저 끄기(`buzzer_off`)도 문장에 끄라는 말(꺼·끄·멈·그만 등)이 있어야 실행합니다. "불 켜줘"처럼 정책에 없는 말은 실행하지 않고 정해진 말로 다시 말해 달라고 답합니다.

## 4. 대화 모양

- 이벤트와 명령마다 system부터 새 대화를 시작합니다.
- 이벤트는 user `[이벤트] 이상 감지`, assistant의 get_scene 호출, tool(스냅샷)까지 코드가 넣습니다. 그다음부터 LLM이 notify, set_led, sound_buzzer를 하나씩 부르고(assistant 메시지 하나에 tool_call 하나), 마지막에 보고 문장을 말합니다.
- 입력은 큐 하나로 하나씩 처리하고, `alarm_off`는 진행 중인 이벤트를 취소합니다.

### 도구 결과 모양

도구를 부르면 tool 메시지에 아래 JSON 문자열(`ensure_ascii=False`)이 담깁니다. 학습 데이터(조각 9)와 실제 장치(조각 13)가 같은 모양을 돌려줘야 합니다.

| 도구 | 결과 |
|---|---|
| get_scene | 장면 dict (`tools/scene_schema.json` 모양) |
| notify | `{"ok": true, "level": "<notify_levels[reason]>"}` |
| set_led | `{"ok": true, "mode": "<mode>"}` |
| sound_buzzer | `{"ok": true, "pattern": "<pattern>"}` |

## 5. 평가 문항 모양

조각 9와 10이 씁니다.

```json
{"id": "문항 id", "kind": "event|command|status|no_tool", "messages": ["user", "(assistant get_scene, tool 결과)"], "expect": ["호출 목록 전체"]}
```

messages에는 system을 넣지 않습니다. 평가 로더가 `SYSTEM_PROMPT`를 맨 앞에 붙이므로, 프롬프트를 바꿔도 평가 파일은 그대로 둘 수 있습니다.

채점은 두 가지를 모두 합니다.

- 다음 호출 하나가 일치하는지 봅니다.
- 가짜 도구 결과로 끝까지 돌린 뒤 호출 목록 전체가 일치하는지 봅니다.

진행 중인 호출 목록이 정책과 어긋나지 않는지는 `consistent_prefix`로 확인합니다.

## 6. 여러 사람

사람마다 장면을 만들어 `match_rule`을 돌리고, `pick_scene`이 그중 한 장면을 고릅니다. 기준은 다음 순서입니다.

1. 걸린 규칙의 경보 수준이 가장 높은 사람의 장면 (none < info < warning < emergency)
2. 수준이 같으면 규칙 목록에서 더 앞선 규칙에 걸린 사람의 장면
3. 그것도 같으면 목록에서 먼저 나온 사람의 장면

"가장 앞 규칙"만 기준으로 삼지 않는 이유가 있습니다. 한 사람이 막 쓰러져 `fall_wait`(호출 없음)에 걸리면, 다른 사람의 `dark_noise`(info)가 가려져 알림이 나가지 않기 때문입니다.

이를 위해 사람별 상태 추적이 필요합니다(조각 7).

## 7. fall_state 전이

구현은 뒤 조각(3, 7, 12)에서 합니다.

- **fallen 진입:** 카메라가 급히 넘어진 뒤 누움을 보거나, 최근 몇 초 안에 impact가 있었고 imu_lying인 경우입니다. (people 수와 무관)
- **fallen 해제:** (a) 카메라에 standing/sitting이 보이고 imu_lying이 false(끊김 포함)이거나, (b) 웨어러블 연결 상태에서 imu_lying이 true였다가 false로 바뀌고 카메라가 lying이 아닐 때입니다.
- **fallen 유지:** 그 밖(사람 놓침, BLE 끊김, IMU가 누움을 아직 확정하지 못한 채 카메라가 lying)에는 유지합니다. 따라서 진입 직후의 imu_lying=false만으로는 풀리지 않습니다. 카메라는 standing인데 imu_lying=true인 fallen은 방문자가 서 있는 경우입니다.
- **ack:** fallen이고 lying_level이 short 이상이 된 뒤의 흔들기만 인정하고, 그 낙상이 끝날 때까지 유지합니다. 단, 아래 재확인이 되면 false로 돌아갑니다. impact와 무관합니다. (넘어질 때의 회전은 ack가 아님)
- **응답 후 재확인:** ack 뒤 60초가 지나도 fallen이면 ack를 false로, lying_s를 0으로 되돌려 확인 단계(3초 확인 부저, 10초 사이렌)를 다시 거칩니다.
- **센서 이상(보드 떨어뜨림):** 카메라는 standing인데 imu_lying=true인 상태가 5초 이어지면 센서 이상으로 보고, wearable_ok=false(impact, imu_lying도 false)로 두고 fallen을 풉니다. 위의 "방문자" 경우도 5초가 지나면 이 처리를 받습니다.
- fallen이 해제되면 recovered가 됩니다.
- recovered에서 recovered_hold_s가 지나면 none으로 돌아갑니다.

## 8. 쓰지 않는 필드

people, action, conf, confident, duration_s, lying_s, light, impact, imu_lying, wearable_ok는 규칙이 직접 읽지 않고, 보고 문장과 상태 질문에만 씁니다. 학습 데이터를 만들 때 이 필드들은 무작위로 섞어서 엉뚱한 상관을 배우지 않게 합니다.

## 9. 한계

- 소파에 털썩 눕는 동작은 낙상과 헷갈릴 수 있습니다.
- `night_walk`, `fall_acked`, `fall_check`, `dark_noise`가 켠 LED는 "불 꺼" 전까지 켜져 있습니다.
- 웨어러블이 끊기면 흔들어 응답(ack)할 수 없습니다.
- 응답(ack)한 뒤 60초 동안은 상태가 나빠져도 경보가 올라가지 않습니다.
- 화면 밖에서 쓰러졌는데 다른 사람이 카메라 앞에 서 있으면, 센서 이상으로 잘못 보고 낙상을 풀 수 있습니다.
- 보호자의 "괜찮대" 같은 전언은 사이렌까지 끕니다. 질문과 혼동하는지는 튜닝 후 평가셋 짝 문항 점수로 확인하고 유지할지 정합니다.
- 착용 센서 값은 한 사람의 것이라, 여러 사람이 있을 때 누가 착용자인지 가리지 않습니다.
- 벽에 기대 주저앉은 채 IMU가 눕지 않으면 낙상이 풀릴 수 있습니다.
