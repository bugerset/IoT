# PLAN — 기말 프로젝트: 1인 가구 어르신 낙상 돌봄 에이전트 (CSI 카메라 + 허리 IMU)

> **주제 변경 (11/30 제안, 12/3 PR #19로 `dev`에 머지):** "이상행동(쓰러짐·주먹 휘두름) 감지"를 **"밤에 혼자 화장실 가다 넘어지는 어르신" 낙상 돌봄**으로 바꿨습니다. 산 부품(사운드 센서·능동 부저)과 빌린 CSI 카메라는 그대로 쓰고, 15주차 BLE(Nano 33 BLE IMU)를 허리 착용 센서로 더했습니다. 주먹 휘두름과 행동 분류기 학습은 뺐습니다.
> **12/3 추가:** [하드웨어 결선](#하드웨어-결선-arduino-uno), [브랜치 정리](#브랜치-정리-124까지-조각-1-전에), [일정과 담당](#일정과-담당-123-기준-발표는-16주차) 절.
> 기준 문서: `지능형IoT통신시스템_2026_기말프로젝트_안내.pdf` (요약은 `기말_요약.md`)
> 강의 실습 저장소: https://github.com/bgloh/ai_iot (이하 `ai_iot`. BLE 코드는 `lab4-ble` 브랜치)

## 스토리

어르신이 혼자 사는 집. 거실·복도에는 카메라가 있지만 **화장실·침실에는 카메라를 달 수 없습니다.** 낙상은 밤에, 화장실 가는 길에 가장 많이 납니다.

| 부품 | 이 스토리에서의 이유 |
|---|---|
| CSI 카메라 + yolo11n-pose | 거실·복도에서 넘어짐과 누운 자세를 봄 |
| 허리 IMU (Nano 33 BLE, BLE) | 카메라가 없는 화장실·침실을 메움. 충격 + 누움 |
| 조도 센서 (키트) | 밤인지 판단 → 밤에 움직이면 **무드등을 켜서 낙상을 예방** |
| 사운드 센서 (구매) | 넘어질 때 "쿵". 어두워 카메라가 약할 때 보완 |
| 능동 부저 (구매) | 현장에서 "괜찮으세요?" 확인음 → 10초까지 응답 없으면 사이렌 |
| LED (키트) | 무드등 겸 경보 표시 |
| MQTT | 보호자(자녀) 폰 알림 + 보호자가 "엄마 지금 어때?" 질문 |
| 온디바이스 LLM | **집 안 영상이 밖으로 나가면 안 되므로** Jetson 안에서 처리. Wi-Fi가 끊겨도 현장 경보는 동작 (R1을 규칙이 아니라 이유로 설명) |

```
[센서] CSI 카메라 ─▶ [전문가 모델] yolo11n-pose (TensorRT) ─▶ 관절 규칙: 넘어짐 · 자세 · 누운 시간
[센서] 허리 IMU (Nano 33 BLE) ─BLE Notify─▶ 충격 · 누움 · 흔들어 응답(ack)
[센서] 조도 · 소리 (Arduino Uno) ─Serial─▶ 어두움 · 큰 소리
                                   │
                                   ▼  get_scene() (센서 결합)
이벤트 / 보호자 질문 ──▶ [LLM] 파인튜닝 모델 (GGUF, llama-server) ─ 함수 호출 → 실행 전 검증
                                   ▼
          [Arduino] 무드등·경보 LED, 부저 패턴      [MQTT] 보호자 폰 알림
                                   ▼
   [LLM] "카메라 밖에서 쓰러진 지 10초가 지나도 응답이 없어 긴급 알림을 보냈습니다"
```

**LLM이 하는 일**
1. **단계별 경보:** 쓰러진 지 3초 → 현장 확인(짧은 부저 + 불 켜기 + warning) → 착용자가 보드를 흔들면 부저 끄기 / 10초(`lying_long_s`)까지 응답 없으면 사이렌 + emergency. 시간은 Python이 재어 `lying_s`로 주고, 이벤트 문장은 `[이벤트] 이상 감지` 하나. LLM은 장면을 보고 단계를 고름
2. **여러 신호를 담은 장면 판단:** 낙상 여부(`fall_state`)는 Python이 카메라와 IMU를 합쳐 정하고, LLM은 장면에서 규칙을 고르고 상황(카메라 밖, 웨어러블 연결 끊김)을 보고함
3. **보호자 질문 요약:** "엄마 지금 어때?" → `get_scene()` → 자연어 요약 (함수 호출 없이 답하는 사례도 됨)

## 정해진 것

| 항목 | 결정 | 근거 |
|---|---|---|
| 주제 | 1인 가구 어르신 낙상 돌봄 | 11/30 제안, 12/3 PR #19 머지 (이전: 쓰러짐+주먹 휘두름) |
| 카메라 | IoT 실습용 CSI 카메라 + 22핀 케이블 대여 | 11/25 |
| 전문가 모델 | `yolo11n-pose`(사전학습) + **관절 좌표 규칙**(학습 없음) | 안내문 FAQ Q1: 사전학습 모델로 R2 충족. 분류기 학습을 빼서 촬영·학습 부담 제거 |
| LLM | Qwen3 0.6B(LoRA)와 FunctionGemma 270M(전체 학습)을 둘 다 튜닝해 비교, 시연 모델 하나 선택 | 14주차 `Finetune_Colab.ipynb` |
| 구매 | 사운드 센서 SZH-EK033, 능동 부저 SZH-SDBJ-006 (**구매 완료**) | 11/29 신청 |
| 보드 | Arduino Uno(Serial: LED·부저·조도·소리) + Nano 33 BLE(BLE: 허리 IMU) | 사운드 센서는 **DC 4~6V라 Uno(5V)에만** 연결. Nano 33 BLE는 3.3V |
| Jetson | Orin Nano 8GB, 팀 공용. llama-server는 한 번에 한 모델 | 13주차 |

- 필수 규칙: LLM·전문가 모델 추론은 Jetson 안에서만. 클라우드 API는 루프에 넣지 않음 (R1).
- 개인정보: 원본 영상은 저장소에 올리지 않고 관절 좌표만 올림. 이 원칙 자체가 스토리의 일부(온디바이스 이유).
- 증거 수집: AI 도구 내역 `docs/ai-usage.md`, 강좌 매핑 `docs/course-mapping.md`에 조각마다 한 줄씩 (B1, E4).

## 하드웨어 결선 (Arduino Uno)

LED·조도 핀은 강의 `led_serial.ino`와 같게 두어 강의 코드를 그대로 재사용합니다. 서보(D9)·스위치(D6)는 사용하지 않습니다. 브레드보드 배선 그림: [`docs/wiring-uno.svg`](docs/wiring-uno.svg)

| 부품 | 모듈 핀 | Uno 연결 | 비고 |
|---|---|---|---|
| LED (키트) | 애노드 / 캐소드 | D7 → 220 Ω → LED → GND | `set_led`: `on` = 무드등·확인 불빛, `blink_slow`·`blink_fast` = 경보 |
| 조도 센서 CdS (키트) | 분압 출력 | A0 | 강의 `light_filter.py` 이동평균. `dark_below`(현재 300)는 시연 장소에서 실측해 정함 |
| 사운드 센서 SZH-EK033 (구매) | VCC / GND / AO / DO | 5V / GND / A1 / D2 | DC 4~6V라 Uno 5V에만 연결. AO가 없으면 DO만 사용. 감도는 기판 가변저항으로 조정. DO가 큰 소리에서 HIGH인지 LOW인지는 실측으로 확인 후 펌웨어 상수로 지정 |
| 능동 부저 SZH-SDBJ-006 (구매, Low 트리거) | VCC / GND / I/O | 5V / GND / D8 | **I/O가 LOW이면 울리고 HIGH이면 꺼짐.** 부팅 직후 핀이 LOW로 떠서 울리지 않도록 `setup()`에서 `digitalWrite(8, HIGH)`를 `pinMode(8, OUTPUT)`보다 먼저 실행 |
| Nano 33 BLE (15주차 키트) | USB | 보조배터리 | 허리 벨트에 고정. Uno와 배선 없음. 3.3V 보드이므로 사운드 센서를 연결하지 않음 |

- 사운드 센서·부저는 2개씩 구매했으므로 1개는 예비로 보관합니다.
- 보고서 3장(하드웨어 구성)에 이 표와 결선 사진을 그대로 사용합니다. 결선도는 Fritzing 또는 손그림 스캔.

## 브랜치 정리 (12/4까지, 조각 1 전에)

12/3에 저장소를 확인한 결과, 이미 작성한 코드(조각 1·9·10, 테스트 124개)가 기본 브랜치 `dev`에 없습니다.

| 브랜치 | 들어 있는 것 |
|---|---|
| `dev` (기본) | 계획 문서 3개뿐. 코드 없음 |
| `main` | 조각 1 (PR #16) |
| `slice1-schema-policy` | 조각 1 + 조각 9 데이터셋 (PR #17이 이 브랜치로 머지됨) |
| `slice9-llm-dataset` | 조각 1 + 9 + 10 채점 (PR #18이 이 브랜치로 머지됨). **코드 전체가 있는 유일한 브랜치** |
| `slice10-fc-eval` | `slice9-llm-dataset`과 파일 내용 동일 |

- **원인:** PR을 앞 조각 브랜치 위에 쌓아 올린 상태에서 앞 PR이 먼저 머지되어, 뒤 PR이 기본 브랜치가 아닌 앞 조각 브랜치로 머지되었습니다.
- **조치:** PR #20(12/3, 조각 1·9·10 코드를 `dev`로 합치기, PLAN은 #19 버전 유지)이 이 작업입니다. 머지 후 `dev`에서 `pytest` 124개 통과를 확인합니다 (12/3 `slice10-fc-eval`에서 124 passed 확인).
- **이후 규칙:** 모든 PR의 base는 `dev`. 조각 하나에 브랜치 하나(`slice<번호>-<이름>`). 앞 조각이 필요하면 앞 PR이 `dev`에 머지된 뒤 `dev`에서 새로 분기합니다. `main`은 제출 직전에 `dev`를 머지해 제출본으로 사용합니다.
- 각자 자기 GitHub 계정으로 커밋합니다 (기여도 확인 자료, 안내문 6.3).

## 일정과 담당 (12/3 기준, 발표는 16주차)

- **기준:** 14주차 = 12/1 주, 15주차 = 12/8 주(BLE 실습, Nano 33 BLE 수령), **16주차 = 12/15 주(발표)**. 정확한 발표일과 제출 기한은 수업 공지로 확인 후 이 표의 날짜를 고칩니다.
- **담당:** A = Arduino·BLE, B = 카메라·pose, C = LLM. 4인 팀이면 D = 통합·문서(조각 7·12·14·15 보조, `docs/ai-usage.md`·`docs/course-mapping.md`·보고서 뼈대·결선도).

| 담당 | 이름 |
|---|---|
| A (Arduino·BLE) | (기입) |
| B (카메라·pose) | (기입) |
| C (LLM) | (기입) |
| D (통합·문서, 4인일 때) | (기입) |

| 기간 | A | B | C | 그날까지 완료 기준 |
|---|---|---|---|---|
| 12/3(목)~12/4(금) | 조각 0: 부품 수령, 사운드 센서 핀(AO 유무)·DO 극성 확인, 조교에게 Nano 33 BLE 대여 기간 문의 | 조각 0: CSI 카메라 모델명, Jetson JetPack·`trtexec --version` 기록 | PR #20 머지·pytest 확인, 조각 1 정책 확인(IMU 필드 4개, `fall_acked`·`night_walk` 규칙) | 담당 이름 기입, 조각 1 스키마를 팀 전원이 승인 |
| 12/5(토)~12/7(월) | 조각 2: `home.ino` + `serial_link.py`, 가짜 장치 pytest. 조각 3 판정 코드를 가짜 패킷으로 먼저 작성 | 조각 4 카메라 모듈 → 조각 5 FP32/FP16/INT8 엔진 빌드·지연 측정 | 조각 8 평가셋 팀 검수 → 조각 9 튜닝 전 채점(베이스 3종) | 실물 부저·LED·조도·소리 동작, 엔진 3종 지연 표, 튜닝 전 점수 표 |
| 12/8(화)~12/10(목) | 조각 3: 15주차 키트 수령 후 `ble_imu.ino` 업로드, 충격·누움·ack 문턱값 실측, 패킷 CSV 녹화 | 조각 6 낙상 감지기, 넘어짐·눕기·앉기·서기 각 10회 측정. 조각 5의 검출 정확도 열 채움 | 조각 10 Colab 두 모델 튜닝 → 조각 11 Jetson 배포·재채점·Pareto 그림 | 세 줄기가 각자 단독으로 동작 |
| 12/11(금)~12/12(토) | 조각 7 센서 결합(A·B 공동), B2 상황표 측정 | 조각 7 공동 | 조각 12 에이전트 루프, 조각 13 MQTT | 시연 시나리오 4개를 실물로 1회씩 성공 |
| 12/13(일) | 조각 14 전체 지연 20회 측정, 시연 시나리오 각 5회 | 같음 | 같음 | **코드 동결** (이후 버그 수정만), 1분 백업 영상 촬영 |
| 12/14(월) | 조각 15 README 교차 재현, 조각 16 보고서·발표자료, 7분 리허설 2회 | 같음 | 같음 | 기여도 % 합의, 보고서·발표 값 일치 확인 |
| 16주차 | 발표 7분 + 질의응답 3분 | | | |

**날짜별 대체 경로 (해당 날짜까지 안 되면 바로 전환)**

| 기한 | 확인할 것 | 안 되면 |
|---|---|---|
| 12/8 | Nano 33 BLE를 발표까지 쓸 수 있는지 | 조각 3 삭제, `wearable_ok=false` 고정, 시연 시나리오 2는 흔들어 응답 대신 "경보 꺼줘"로 해제, 3(화면 밖 낙상)은 뺌 |
| 12/9 | CSI 카메라가 GStreamer로 열리는지 | USB 카메라(`open_camera("usb")`)로 진행, CSI 시도 내역은 한계 절에 |
| 12/10 | 튜닝 모델 점수가 베이스보다 높은지 | 데이터 보강 후 재학습 1회만 수행, 그래도 낮으면 결과를 그대로 보고하고 원인 분석을 E5 한계 절에 |
| 12/10 | 카메라·보드 반납일 | 반납 전에 조각 5·6·3 측정을 끝냄 |
| 12/12 | 시연 시나리오 4개 실물 성공 | 성공한 시나리오만 라이브, 나머지는 백업 영상 |

## 강의 코드 재사용 지도

새로 짜는 양을 줄이고 E4(강좌 활용) 근거로 씁니다. 출처는 README·보고서·`NOTICE`에 밝힙니다.

| 강의 코드 (`ai_iot`) | 몇 주차 | 프로젝트에서 | 조각 |
|---|---|---|---|
| `Arduino/led_serial/led_serial.ino` (ON/OFF, LIGHT, STREAM, ACK/ERR 프로토콜) | 11 | `firmware/home/home.ino`: 같은 프로토콜에 `LED MODE`, `BUZZ <패턴>`, `SOUND` 추가. 서보·스위치는 뺌 | 2 |
| `Arduino/light_filter.py` (이동평균) | 11 | 조도 필터 그대로 | 2 |
| `FunctionCalling/fc_c_arduino_agent.py`의 `Arduino` · `FakeArduino` 클래스, `DARK_THRESHOLD` | 13 | `agent/serial_link.py`: 클래스 그대로, 명령만 추가. 가짜 장치로 pytest | 2 |
| `BLE/ble_imu/ble_imu.ino` | 15 | **수정 없이** 업로드 (`DEVICE_NAME`·`IMU_REV`만) | 3 |
| `BLE/ble_common.py` (`decode_imu`, `roll_pitch`, `find_device`), `imu_tilt.py` (Notify → 큐 → 판단, 히스테리시스) | 15 | `agent/ble_imu_link.py`: 같은 구조에 충격·누움·흔들림 판정 | 3 |
| 15주차 과제 3 `task3_shake.py` (자이로 흔들림) | 15 | "괜찮아요" 응답(ack) | 3 |
| `Camera/…YOLO_실습.md`의 `camera_stream.py` · `yolo_stream.py` (Flask 스트리밍) | 카메라 | `vision/camera.py`(CSI GStreamer로 교체) · 감지 화면 | 4·6 |
| `Camera/…YOLO_실습.md`의 ONNX·`trtexec` 절차, `jetson_timing_lab/part2_precision/eval_engine.py` | 카메라·정밀도 | pose 엔진 FP32/FP16/INT8 빌드·측정 | 5 |
| `Week4_Jetson_Pareto_Lab.md`, `Jetson_roofline.md` | 4·성능 | LLM 모델 선택 Pareto 그림, 토큰 생성 메모리 대역폭 병목 분석 | 11·14 |
| `FunctionCalling/make_train_data.py` | 14 | 새 도구·시나리오로 생성 규칙 교체 | 8 |
| `FunctionCalling/fc_eval.py`, `eval_set.jsonl` 형식 | 13·14 | 함수 조합 일치율·호출 불필요 정답률 추가 | 9 |
| `FunctionCalling/Finetune_Colab.ipynb` | 14 | 팀 데이터로 두 모델 학습 → GGUF | 10 |
| `FunctionCalling/start_server.sh` | 13 | 튜닝 모델 띄우기 | 11 |
| `fc_c_arduino_agent.py`의 루프(`answer()`, 최대 단계) | 13 | 에이전트 루프 뼈대 + 경보 단계 타이머 | 12 |
| `Arduino/mqtt_bridge.py` (토픽 설계, LWT `status`) | 12 | 보호자 알림·질문 토픽 | 13 |

> 참고: 강의 YOLO 실습 문서에 적힌 대로 `trtexec`로 엔진을 만든다고 Flask 코드가 저절로 엔진을 쓰지 않습니다. 가장 짧은 길은 `yolo export model=yolo11n-pose.pt format=engine half=True`(INT8은 `int8=True data=…`)로 만든 `.engine`을 `YOLO("yolo11n-pose.engine")`으로 바로 여는 것입니다. 정밀도별 순수 지연은 `trtexec`/`eval_engine.py` 방식으로 따로 잽니다.

## 도구(함수) 스키마 — 이미 있는 코드를 고쳐서 씀

조각 1·8·9 코드(도구 스키마, 경보 정책, 학습·평가 데이터, 채점)는 낙상 돌봄 규칙에 맞춰져 있습니다. 데이터 생성·검사·채점이 모두 `tools/alarm_policy.json`을 읽어 돌아가므로, 규칙을 바꿀 때는 **함수 이름은 그대로 두고 정책 파일 위주로 고칩니다.**

| 무엇 | 지금 |
|---|---|
| 함수 | `get_scene()`, `notify(reason)`, `set_led(mode: off/on/blink_slow/blink_fast)`, `sound_buzzer(pattern: off/short/siren)`. `set_led` `on` = 무드등 겸 확인 불빛 |
| `notify` 사유 | `fall_unresponsive`(emergency), `fall_check`(warning), `fall_acked`·`fall_recovered`·`dark_noise`·`alarm_cleared`(info) |
| 장면(`scene_schema.json`) | people, action(normal/fall), conf, confident, duration_s, posture, lying_s, lying_level, fall_state, light, is_dark, loud, impact, imu_lying, wearable_ok, ack. IMU 값은 착용자 한 명의 것. `wearable_ok=false`면 `impact`·`imu_lying`은 `false` |
| `lying_s` | `fall_state=fallen`이면 fallen이 된 시각부터 지난 초, 아니면 카메라 누움 시간 |

**경보 단계표 (정책 `scene_rules` 순서 = 우선순위)**

| 규칙 | 장면 조건 | 함수 조합 |
|---|---|---|
| fall_unresponsive | `fall_state=fallen`, `lying_level=long`, `ack=false` | `notify(fall_unresponsive)` + `set_led(blink_fast)` + `sound_buzzer(siren)` |
| fall_acked | `fall_state=fallen`, `ack=true` | `notify(fall_acked)` + `set_led(on)` + `sound_buzzer(off)` |
| fall_check | `fall_state=fallen`, `lying_level` short/long | `notify(fall_check)` + `set_led(on)` + `sound_buzzer(short)` |
| fall_wait | `fall_state=fallen` (3초 미만) | 호출 없음 |
| fall_recovered | `fall_state=recovered` | `notify(fall_recovered)` |
| dark_noise | `is_dark`, `loud` | `notify(dark_noise)` + `set_led(on)` |
| night_walk | `is_dark`, 카메라 standing | `set_led(on)` (무드등, 알림 없음) |
| normal | 그 밖 (카메라 lying인데 쓰러짐 아님 = 쉬는 중 포함) | 호출 없음 |

- 사용자 명령(`commands`)은 그대로: 경보 꺼줘 / 부저만 꺼 / 불 꺼 / 지금 어때?. 보호자 폰 MQTT 질문도 같은 명령으로 들어감
- 카메라 밖 낙상도 별도 규칙 없이 위 규칙을 탐. 보고에서 `people=0`이면 "카메라 밖", `wearable_ok=false`면 "웨어러블 연결 끊김"
- `fall_state` 진입·유지, ack, latch와 LLM 호출 조건은 `docs/alarm-policy.md` 3절·7절

## 조각 순서와 의존 관계

```
0 장비·부품 확인 ─┐
1 뼈대·스키마·단계표 ─┬─▶ A: 2 Arduino 펌웨어·Serial 드라이버 ──────────────┐
                      ├─▶ A: 3 BLE 허리 IMU 링크 ───────────────────────────┤
                      ├─▶ B: 4 CSI 카메라 ─▶ 5 pose TensorRT 측정 ─▶ 6 낙상 감지기 ─▶ 7 센서 결합 ─┐
                      └─▶ C: 8 LLM 데이터셋 ─┬▶ 9 튜닝 전 채점 ─┐                                   │
                                             └▶ 10 Colab 튜닝(2개) ┴▶ 11 Jetson 배포·재채점 ─────────┴▶ 12 에이전트 루프
                                                                                         13 MQTT 보호자 ◀─┤
                                                                                         14 전체 측정 ◀───┘
                                                                                         15 README ─▶ 16 보고서·발표·영상
```

- 1이 끝나면 A(2·3) · B(4→5→6) · C(8→9·10→11)는 서로 독립. 3명이 한 줄기씩 맡기 좋음.
- 4는 1을 기다리지 않음 (카메라 받는 날 시작).
- 7은 2·3·6을, 12는 7·11을 기다림. 13·14는 12 이후 서로 독립.

---

## 조각

### 0. 장비·부품 확인 (코드 없음)
- [x] 부품 구매: 사운드 센서 SZH-EK033 ×2 (2,420원), 능동 부저 SZH-SDBJ-006 ×2 (1,694원), 합계 4,114원
- [ ] Nano 33 BLE를 기말까지 쓸 수 있는지 조교에게 확인 (실습 키트라 예산 밖, FAQ Q8)
- [ ] 사운드 센서 핀 확인: 기판 인쇄가 AO·DO 둘 다면 AO로 크기도 읽고, DO만이면 가변저항 문턱값으로 `loud`만
- [ ] 사운드 센서 DO 극성 확인: 박수 칠 때 D2가 HIGH인지 LOW인지
- [ ] 부저 Low 트리거 확인: D8 LOW에서 울리고 HIGH에서 꺼지는지, Uno 리셋 직후 울리지 않는지
- [ ] CSI 카메라 모델명(IMX219 등)·케이블, Jetson `trtexec --version`
- [ ] 카메라·Nano 33 BLE 반납일 확인 (측정 일정 기준)
- [ ] 담당(A·B·C, 4인이면 D) 이름을 [일정과 담당](#일정과-담당-123-기준-발표는-16주차) 표에 기입
- **결과:** `docs/parts.md` (구매·대여 내역, 보고서 3장)

### 1. [공통] 저장소 뼈대 + 스키마 + 경보 단계표 — **위 표대로 반영, 팀 확인 전**
- **파일:** `tools/schema.json`, `docs/alarm-policy.md`(위 단계표), `requirements.txt`, `README.md`(안내문 7.2의 8개 절 제목), `docs/ai-usage.md`, `docs/course-mapping.md`, `NOTICE`, `.gitignore`(`*.gguf *.engine *.onnx *.mp4 *.jpg`), 디렉터리 `firmware/ vision/ llm/ agent/ dataset/ notebooks/ scripts/ tests/`
- **검증:** 단계표의 모든 줄이 스키마에 있는 함수만 씀. 스키마가 바뀌면 2·3·7~12를 다시 해야 하므로 팀 전원 확인 후 확정

### 2. [A] Arduino 펌웨어 + Serial 드라이버
- **출발:** `led_serial.ino`, `light_filter.py`, `fc_c`의 `Arduino`·`FakeArduino`
- **파일:** `firmware/home/home.ino`, `agent/serial_link.py`, `tests/test_serial_link.py`
- **변경:** 명령 `LED OFF|ON|BLINK_SLOW|BLINK_FAST`, `BUZZ OFF|SHORT|SIREN`(**Low 트리거**: LOW가 울림), `READ` → `{"light":312,"loud":1}`(키 이름은 장면 필드와 같게). 부저·깜빡임 패턴은 `millis()`로 돌려 Serial 응답이 막히지 않게. 소리는 마지막 `READ` 이후 한 번이라도 큰 소리였으면 `loud`(READ 때 지움 → 폴링 사이의 "쿵"도 잡음). 조도 `is_dark`는 이동평균 + hysteresis(`dark_below` 아래면 어두움, +20 넘어야 밝음)
- **결과:** `python -m agent.serial_link BUZZ SIREN` → 부저 + `ACK`
- **검증:** 실물에서 명령 전부 동작, 가짜 장치 pytest(모르는 명령 → `ERR`)

### 3. [A] BLE 허리 IMU 링크
- **출발:** `ble_imu.ino`(수정 없음), `ble_common.py`, `imu_tilt.py`, 과제 3 흔들림
- **파일:** `firmware/ble_imu/`(복사본), `agent/ble_imu_link.py`, `tests/test_ble_imu_link.py`
- **변경:** 허리 벨트에 보드 + 보조배터리. Notify → 큐 → 최신 상태 유지
  - `impact`: 가속도 크기가 문턱값(예: 2.5 g) 넘은 뒤 몇 초간 true. **유지 시간은 `imu_lying` 확정 시간보다 길게**(예: 확정 2초면 유지 5초) — 충격 직후 누움이 확정될 때까지 `impact`가 남아 있어야 fall_offscreen이 맞음
  - `imu_lying`: 시작할 때 잰 **선 자세 기준 중력 방향**과의 각도가 60° 넘게 2초 → true, 40° 아래 → false (`imu_tilt.py` 방식 히스테리시스). 허리에 차면 선 자세에서 보드가 세워져 있어 `roll_pitch` 수평 판정은 안 맞음
  - `ack`: 자이로 크기가 문턱값(과제 3 기준값 부근)을 넘는 흔들림. fallen이고 `lying_level`이 short 이상이 된 뒤의 것만 인정하고 그 낙상이 끝날 때까지 유지, 단 조각 7의 60초 재확인 때 false (`impact`와 무관, 넘어지는 회전은 ack 아님). fallen·`lying_level`은 조각 7이 앎
  - `impact` 기억 시간은 `imu_lying` 확정 시간보다 길게
  - `wearable_ok`: 마지막 패킷 1초 이내. 끊기면 보드 주소로만 재연결(백오프). seq로 손실 수 셈. 끊기면 `impact`·`imu_lying`은 false, **`ack`는 유지**(재확인 `request_ack` 때 false)
- **결과:** `python -m agent.ble_imu_link` → `{"impact":false,"imu_lying":false,"ack":false,"wearable_ok":true,"rate_hz":20.0,"lost":0}` 갱신
- **검증:** 매트 위 넘어짐 10회 검출 수, 털썩 앉기·보드 떨어뜨리기 오탐 수, 흔들어 응답 10회 인식 수. 전원 뽑으면 1초 안에 `wearable_ok=false`. 녹화한 패킷 CSV로 판정 pytest(보드 없이)
- **보안(E4):** 보드는 누구의 연결이든 받음(15주차 과제 6) → Jetson은 고정 주소로만 연결, 페어링·암호화는 한계 절에

### 4. [B] CSI 카메라 공용 모듈: **코드·테스트 작성(12/9), 12/11 Jetson 실행: CSI 없어 USB 웹캠(C270) 640×480, 5초 FPS 15.3**
- **출발:** `camera_stream.py`
- **파일:** `vision/camera.py`, `scripts/check_camera.sh`, `docs/camera-setup.md`, `tests/test_camera.py`
- **변경:** `open_camera(source)` 하나가 `csi`(`nvarguscamerasrc` → `nvvidconv` → BGR, `appsink drop=1 max-buffers=1`), `usb`, 파일 경로를 받음. 필요하면 `jetson-io.py`로 CSI 설정
- **조심:** `pip install ultralytics`가 GStreamer 없는 `opencv-python`을 깔아 시스템 OpenCV를 가릴 수 있음 → `check_camera.sh`가 `cv2.__file__`과 GStreamer 여부 출력
- **검증:** 1280×720 실제 FPS ≥ 25, 파일 입력도 같은 결과, 카메라 없으면 멈추지 않고 오류로 끝남

### 5. [B] pose TensorRT 변환 · 정밀도별 측정: **12/11 엔진 3종 빌드·측정 완료 (FP16 14.4 ms 최속, INT8 18.7 ms) → [results.md](docs/results.md), 메모리 재측정·`jetson_clocks` 고정 측정 전**
- **출발:** 강의 ONNX·`trtexec` 절차, `build_engine.py`·`eval_engine.py`
- **파일:** `scripts/build_engines.sh`, `vision/build_engine.py`, `vision/pose.py`, `vision/bench_pose.py`
- **구현:** 엔진 실행·INT8 캘리브레이션은 torch 대신 `cuda-python`으로 GPU 메모리를 다룸(Jetson의 pip torch가 CPU 전용일 수 있음). 후처리(letterbox·decode·NMS)는 PC에서 같은 ONNX로 ultralytics 결과와 대조함(박스 차이 0.6 px 이하)
- **변경:** FP32/FP16/INT8 엔진(INT8 캘리브레이션은 CSI로 찍은 집 안 프레임). `nvpmodel`·`jetson_clocks`로 고정 후 측정
- **결과:** 정밀도 3종 × (평균/p95 지연, 메모리, **6의 넘어짐 검출 정확도**) 표 → 시연 정밀도 선택 (E1 우수 구간 필수)

### 6. [B] 낙상 감지기 (관절 규칙, 학습 없음): **12/11 실측 영상 24개(동작별 6개) 녹화, 마지막 자세 24/24, 넘어짐 판정 FP16 기준 넘어짐 3/6·눕기 3/6 → 문턱값 조정 전**
- **출발:** `yolo_stream.py`(Flask 화면 `http://192.168.55.1:5000`)
- **파일:** `vision/detector.py`, `tests/test_detector.py`, `dataset/falls/`(관절 좌표 CSV만)
- **변경:** `open_camera("csi")` → pose 엔진 → 규칙
  - 자세: 어깨 중점–엉덩이 중점 선이 수평에 가깝거나 사람 박스 가로/세로 > 1 → `lying`, 엉덩이·무릎 높이 비슷 → `sitting`, 나머지 `standing`, 사람 없음 → `none`
  - `fell`: 엉덩이 중점이 짧은 시간(예: 1초) 안에 키의 일정 비율 이상 떨어진 뒤 `lying`
  - `lying_s`: `lying` 지속 시간. 몇 프레임짜리 튐은 무시(N프레임 연속일 때만)
  - 문턱값은 상수로 빼 두고 실측으로 정함
  - 조각 7 입력: `CameraDetector.read()` → `{"people", "posture", "fell", "conf", "lying_s"}` (`agent/scene.py`의 `camera.read()` 형식, `fell`은 읽을 때까지 유지)
- **검증:** 넘어짐·천천히 눕기·앉기·서기 각 6회 맞힌 수(12/11 실측, 계획은 10회였으나 필수 기준이 아니라 6회로 줄임). 짧은 검증 영상에서 뽑은 관절 좌표로 규칙 pytest(원본 영상은 올리지 않음)
  - 녹화: `--record dataset/falls/fall_01.csv`, 채점: `--eval "dataset/falls/*.csv"` (파일 이름 앞부분 `fall_`·`lie_`·`sit_`·`stand_`가 정답). 절차는 `docs/camera-setup.md` §5

### 7. 센서 결합 (`get_scene`) — **로직·테스트 있음, 조각 6 출력과 맞물려 확인(12/10), 한 사람만**
- **카메라 입력 약속 (조각 6이 맞출 것):** `camera.read() -> {people, posture, fell, conf, lying_s}`, `fell`은 다음 read까지 유지
- **파일:** `agent/scene.py`, `tests/test_scene.py`
- **변경:** 6 + 3 + 2를 합쳐 스키마 모양으로
  - fallen 진입: 카메라(급히 넘어진 뒤 누움) 또는 최근 몇 초 안의 `impact` + `imu_lying` (`people` 수와 무관)
  - fallen 해제: (a) 카메라에 standing/sitting이 보이고 imu_lying이 false(끊김 포함)이거나, (b) 웨어러블 연결 상태에서 imu_lying이 true였다가 false로 바뀌고 카메라가 lying이 아닐 때
  - fallen 유지: 그 밖(사람 놓침, BLE 끊김, IMU가 누움을 아직 확정하지 못한 채 카메라가 lying)에는 유지 (진입 직후 `imu_lying=false`만으로는 풀리지 않음). 카메라 standing + `imu_lying=true`인 fallen은 방문자가 서 있는 경우
  - 사이렌: 낙상 종료만으로는 안 꺼지고 alarm_off, buzzer_off 명령, 착용자 응답(`fall_acked`)으로 꺼짐
  - fallen이면 `lying_s`는 fallen이 된 시각부터 지난 초
  - 응답 후 재확인: ack 뒤 60초가 지나도 fallen이면 `ack=false`, `lying_s=0`으로 되돌림
  - 센서 이상: 카메라 standing + `imu_lying=true`가 5초 이어지면 `wearable_ok=false`로 두고 fallen 해제
- **검증 (B2 근거):** 상황표 — 카메라 앞 넘어짐 / 카메라 밖 넘어짐 / 천천히 눕기 / 털썩 앉기 / 보드 떨어뜨림 / 어두운 곳 넘어짐 — 각 5회 이상에서 **카메라 단독 vs IMU 단독 vs 카메라+IMU+소리+조도**의 오탐·미탐 수 비교

### 8. [C] LLM 함수 호출 데이터셋 — **새 규칙으로 다시 생성함, 평가셋 팀 검수 전**
- **출발:** 슬라이스의 `llm/make_train_data.py`·`check_dataset.py`·`prompts.py` (강의 `make_train_data.py` 확장본)
- **파일:** `llm/make_train_data.py`, `dataset/llm/train.jsonl`, `dataset/llm/eval_set.jsonl`, `dataset/llm/README.md`
- **변경:** 강의 `messages` 형식 그대로. 세 종류 입력
  - 이벤트: `[이벤트] 이상 감지` 하나 → `get_scene()` → 단계표대로. 카메라 밖 낙상 예, `wearable_ok=false` 예, "쉬는 중 → 호출 없음" 예를 포함
  - 보호자 명령: "경보 꺼줘", "불 꺼", "괜찮대" 등 다양한 말투
  - 보호자 질문·잡담: "엄마 지금 어때?"(get_scene 후 요약), "오늘 날씨 어때?"(호출 없이 범위 밖 안내)
- **결과:** train.jsonl(강의 기본 1,500개 수준), 손으로 쓴 eval_set.jsonl(학습 문장과 겹치지 않음)
- **검증:** 모든 정답 호출이 스키마·단계표와 맞는지 자동 검사, train/eval 중복 0건, 검수로 고친 건수를 `docs/ai-usage.md`에

### 9. [C] 채점 스크립트 + 튜닝 전 점수 — **이미 있음 (`slice10-fc-eval`, 옛 조각 10), 로직은 범용이라 거의 그대로**
- **출발:** 슬라이스의 `llm/fc_eval.py` (가짜 서버 테스트 포함)
- **파일:** `llm/fc_eval.py`, `tests/test_fc_eval.py`
- **변경:** 함수 조합 일치율, 호출 불필요 정답률 추가. 베이스 Qwen3 0.6B · FunctionGemma 270M · (참고) Qwen3 1.7B 채점
- **검증:** 정답 그대로 → 100%, 빈 응답 → 0% pytest

### 10. [C] Colab 파인튜닝 (두 모델) → GGUF
- **출발:** `Finetune_Colab.ipynb`
- **변경:** `MODEL_CHOICE`로 FunctionGemma(전체)·Qwen3 0.6B(LoRA) 학습 → GGUF **Q8_0과 Q4_K_M** 둘 다 (FAQ Q4, PTQ 매핑)
- **검증:** 런타임 초기화 후 모두 실행 통과, README의 Open in Colab 링크

### 11. [C] Jetson 배포 · 재채점 · 모델 선택 — **서버 스크립트 `scripts/start_server.sh`·README 5절 작성(12/10), Jetson 실행 전**
- **출발:** `start_server.sh`
- **파일:** `scripts/start_server.sh`, `docs/results.md`
- **결과:** (2모델 × 튜닝 전/후 × Q8/Q4) 정확도 + 토큰/초 + 메모리 표, **튜닝 0.6B vs 튜닝 안 한 1.7B** 비교, **Pareto 그림**으로 시연 모델 선택 (E2 우수 구간)
- **확인:** 평가셋 짝 문항("괜찮으셔?" 상태 확인 / "괜찮대" 경보 해제) 점수를 보고, 질문을 해제로 읽으면 전언 문장을 뺌
- **검증:** Wi-Fi 끈 상태로 채점 완주, pose 엔진과 동시에 띄웠을 때 tegrastats 메모리

### 12. 에이전트 루프 (Perceive → Plan → Act → 보고)
- **출발:** `fc_c_arduino_agent.py` 루프
- **파일:** `agent/main.py`, `agent/validate.py`, `agent/web.py`, `tests/test_agent.py`, `tests/test_web.py`
- **시연 실행(12/10):** `python -m agent.main --live [--camera 엔진] [--imu-addr 주소] [--mqtt-host 브로커 --team 팀] [--port 포트] --web` → 브라우저 `http://<jetson>:8000`에 카메라·규칙·센서·LED/부저·보호자 알림·로그·명령 입력. 옵션을 뺀 장치는 없이 돌고(끊김으로 봄), 장치 오류는 로그만 남기고 계속
- **안전장치(12/7 구현):** 이벤트 호출은 `match_rule` 정답의 앞부분만 실행. 막히거나 LLM이 멈추거나 서버가 죽으면 남은 호출을 정책대로 코드가 실행 → 경보 동작은 항상 정책과 같고 LLM은 사유·보고 문장 담당. 명령은 스키마 + 명령 호출 목록 + 경보 해제는 해제하는 말일 때만(튜닝 Qwen 오답 "오늘 좀 피곤하네"→해제 차단). 응답 후 60초 재확인은 `scenes.recheck()`(조각 7이 ack·lying_s를 되돌림)
- **변경:** 감지 이벤트·보호자 입력을 LLM에 → 함수 호출은 **스키마 검증 후에만** 실행 → 결과를 돌려 보고 문장. 규칙 id가 바뀌면 `[이벤트] 이상 감지`를 보냄 (10초까지 `ack`가 없으면 `lying_level=long`이 되어 `fall_unresponsive`). latch와 LLM 호출 조건은 `docs/alarm-policy.md` 3절로 중복 경보를 막음. 모든 단계 로그
- **검증:** 아래 시연 시나리오 4개를 실물에서 각 5회 성공 수. 스키마에 없는 함수·범위 밖 인자 거절 pytest

### 13. MQTT 보호자 알림·질문 — **링크·테스트 있음, `--live --mqtt-host`로 에이전트에 연결(12/10), 폰 수신 확인 전**
- **출발:** `mqtt_bridge.py` (토픽·LWT)
- **파일:** `agent/mqtt_link.py`
- **변경:** `aiot-hs/<팀>/guardian/alert`(Jetson → 폰), `aiot-hs/<팀>/guardian/ask`(폰 → Jetson, "지금 어때?"·"경보 꺼줘"), `reply`(Jetson → 폰, 질문의 답), `status`(LWT). 매핑표에 Edge AI 보안을 넣으려면 Jetson에 로컬 mosquitto + 사용자 인증
- **검증:** 폰에서 emergency 수신, 폰에서 질문 → 요약 답장. 브로커가 끊겨도 현장 경보 루프는 계속 (FAQ Q3)

### 14. 전체 성능 측정 — **측정 스크립트·테스트 작성(12/10), Jetson 측정 전**
- **실행:** `python3 scripts/measure_loop.py` → 규칙별 이벤트 처리(시작 → 부저 ACK, LLM 요청 수·시간, Serial, 정책 대체 횟수), Serial 왕복, 규칙 계산, BLE 간격·손실, tegrastats RAM·VDD_IN, Wi-Fi 상태. pose 구간은 `vision/bench_pose.py`
- **파일:** `scripts/measure_loop.py`, `docs/results.md`
- **변경:** 넘어짐 → 확인 부저까지 구간별(CSI 캡처 / pose / 규칙 / BLE 수신 / LLM / Serial) 지연, 전체 응답 시간, 메모리·전력. LLM 토큰 생성의 메모리 대역폭 병목을 `Jetson_roofline.md` 방식으로 한 문단
- **검증:** 20회 이상 평균·p95, Wi-Fi 끈 상태 표기

### 15. README 완성 · 제3자 재현
- 안내문 7.2의 8개 절 전부 (CSI·`jetson-io` 설정, Uno·Nano 33 BLE 핀 연결표, 엔진 빌드, Colab 링크, 설치·실행 순서, 검증 시나리오, 팀원 역할)
- **검증:** 그 부분을 맡지 않은 팀원이 README만 보고 따라 해 막힌 곳 0개

### 16. 보고서 · 발표자료 · 백업 영상
- 보고서(안내문 7.1 목차 15절, **하드웨어 결선도**, IEEE 참고문헌 실존 확인, 팀원 동의 서명), 발표자료(AI 도구·기여도 슬라이드), 1분 백업 영상
- **검증:** 안내문 7.3 체크리스트 12항목, 기여도 %가 보고서·발표 동일, 7분 리허설 2회, 팀원 전원이 전체 설명 가능. **각자 자기 계정으로 커밋**(기여도 확인 자료)

---

## 한계

- 소파에 털썩 눕는 동작은 낙상과 헷갈릴 수 있음
- `night_walk`·`fall_acked`·`fall_check`·`dark_noise`가 켠 LED는 "불 꺼" 전까지 켜져 있음
- 웨어러블이 끊기면 ack 불가
- 응답(ack)한 뒤 60초 동안은 경보가 다시 올라가지 않음
- 착용 센서 값은 한 사람 것이라, 여러 사람이 있을 때 누가 착용자인지 가리지 않음
- 벽에 기대 주저앉은 채 IMU가 눕지 않으면 낙상이 풀릴 수 있음

## 시연 시나리오 (3분)

1. **예방:** 조도 센서를 손으로 가려 밤으로 → 카메라 앞에서 걷기 → 무드등 켜짐
2. **확인 후 해제:** 카메라 앞 매트에서 넘어짐 → 확인 부저 + 불 + 보호자 폰 warning → 확인 부저 뒤(3초 이후, 10초 전)에 보드를 흔들어 응답 → 부저 꺼짐, "착용자가 괜찮다고 응답해 부저를 껐습니다"
3. **화면 밖 낙상:** 카메라 밖("화장실")에서 넘어지고 응답 없음 → 10초 뒤 사이렌 + 깜빡임 + 보호자 폰 emergency + LLM 보고
4. **보호자 질문:** 폰에서 "엄마 지금 어때?" → 상황 요약 답장, "경보 꺼줘" → 모두 꺼짐

시연 내내 Wi-Fi 해제(보호자 폰은 Jetson 핫스팟 또는 로컬 브로커), 옆 화면에 tegrastats와 단계별 지연 표시.

## 증명 안 된 것 (조각을 시작할 때 먼저 확인)

| 무엇 | 왜 모르나 | 조각 | 안 되면 |
|---|---|---|---|
| Nano 33 BLE를 기말까지 쓸 수 있는지 | 실습 키트 반납 조건 모름 | 0 | 3을 빼고 `wearable_ok=false` 고정. 화면 밖 낙상은 판정할 수 없음 (시연에서 뺌) |
| 사운드 센서에 AO가 있는지 | 상품 페이지에 핀 정보 없음 | 0·2 | DO + 가변저항 문턱값으로 `loud`만 (스키마 그대로) |
| 넘어질 때 BLE가 유지되는지 | 몸이 안테나를 가리고 충격이 큼 | 3 | `wearable_ok=false`로 카메라만 판단, 끊긴 횟수를 한계 절에 |
| 관절 규칙이 카메라 각도에서 맞는지 | 카메라 쪽으로 누우면 몸통 선이 짧게 보임 | 6 | 카메라를 옆·약간 위에 설치, 사람 박스 비율 규칙과 함께 씀 |
| 매트 위 "연기"로 충격 문턱값이 넘는지 | 실제 낙상보다 충격이 약할 수 있음 | 3 | 문턱값을 실측으로 낮추고 IMU 누움과 AND로 오탐 억제 |
| CSI 카메라 인식·GStreamer OpenCV | 팀 Jetson에서 안 돌려 봄 | 4 | 조교에게 설정 문의, 끝내 안 되면 USB 카메라(`vision/camera.py`의 `usb` 경로) |
| 시연 중 다른 기기가 보드에 먼저 연결 | 보드는 central 1대와만 연결 | 3·12 | 시연 전 팀원 기기 블루투스 끔, Jetson은 보드 주소로만 연결 |
| 카메라·보드를 발표까지 빌릴 수 있는지 | 대여 조건 모름 | 0 | 5·6의 측정을 반납 전에 끝냄 |
