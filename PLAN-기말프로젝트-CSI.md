# PLAN — 기말 프로젝트: 이상행동(쓰러짐·주먹 휘두름) 감지 경보 에이전트 (CSI 카메라판)

> 11/23 첫 계획을 대신하는 계획입니다. 주제·LLM·센서·액션 결정은 그대로이고, **카메라를 IoT 실습용 CSI 카메라(대여)로 바꾼 것**만 반영했습니다.
> **11/30 추가:** 15주차 BLE 실습(Nano 33 BLE 9축 IMU)을 **허리에 차는 낙상 센서**로 넣었습니다 (조각 3-1, 아래 "11/30 BLE 추가" 표).
> 기준 문서: `지능형IoT통신시스템_2026_기말프로젝트_안내.pdf` (요약은 `기말_요약.md`)
> 강의 실습 저장소: https://github.com/bgloh/ai_iot (이하 `ai_iot`)
> 날짜는 고려하지 않습니다. 단, 부품 신청 마감(**11/29**)은 조각 0에 남깁니다.

## 무엇이 바뀌나

빈 저장소에서 시작해, 아래 루프가 Jetson Orin Nano(8GB) 한 대 안에서 도는 시스템과 제출물 3종(보고서·발표자료·GitHub)을 만듭니다.

```
[센서] CSI 카메라 ─(nvarguscamerasrc, 하드웨어 ISP)─▶ [전문가 모델 1] yolo11n-pose (TensorRT)  관절 17개 좌표
                                                     ─▶ [전문가 모델 2] 행동 분류기 (팀 영상으로 학습)
                                                              │  {"action": "punch", "conf": 0.88, "duration_s": 1.5}
[센서] 조도 · 소리 (Arduino, Serial) ─────────────────────────┤
[센서] 허리 착용 IMU (Nano 33 BLE, BLE Notify) ─▶ 충격·누움 판정 ┤
                                                              ▼
                                                   get_scene() 반환값 (센서 결합)
                                                              │
이벤트 / 사용자 명령 ──▶ [LLM] 파인튜닝 모델 (GGUF, llama-server)
("경보 꺼줘", "지금 어때?")      │  함수 호출 (JSON) → 실행 전 검증
                                ▼
                 [Arduino] LED 모드 · 부저 패턴   +   MQTT 원격 알림
                                │
                                ▼
         [LLM] "어두운 곳에서 주먹 휘두름과 큰 소리가 함께 감지되어 사이렌을 울렸습니다" 보고
```

LLM이 하는 일은 **경보 수준 판단**입니다. "감지하면 무조건 부저"가 되면 LLM이 하는 일이 없어 R2·E1에서 감점되므로, 같은 감지라도 조도·소리·지속 시간·사용자 명령에 따라 다른 함수 조합을 고르게 합니다.

### 11/23 계획에서 달라진 것

| 무엇 | 11/23 계획 | 이 계획 |
|---|---|---|
| 카메라 | USB 카메라(구할 수 있는지 미정) | **CSI 카메라 + 22핀 케이블 대여** |
| 카메라 여는 법 | `cv2.VideoCapture(0)` (강의 실습 그대로) | GStreamer `nvarguscamerasrc` 파이프라인. 모든 코드가 `vision/camera.py` 한 곳으로만 카메라를 엶 |
| 새 조각 | 없음 | **조각 2: CSI 카메라 연결 · 공용 카메라 모듈** (B 줄기의 맨 앞) |
| 촬영(조각 4) | 카메라 미정 | 시연과 같은 **CSI 카메라로 촬영**(각도·화각을 시연과 맞춤). 폰 영상은 train에만 보탬 |
| 측정(조각 15) | pose / 분류기 / LLM / Serial | 맨 앞에 **카메라 캡처 구간**을 더함 |
| 누워 있음 | 판정 없음 (분류기는 움직임만 봄) | 관절 좌표 규칙으로 **자세(서 있음/앉음/누워 있음)**를 따로 판정. 쓰러진 뒤 누운 시간으로 경보 수준을 나눔 (조각 1·7·9) |
| 구매 | 소리 센서, 부저 | 같음. 카메라·케이블은 사지 않음 |
| 조각 번호 | 0~16 | 0~17 (새 조각 2가 들어가 옛 2~16이 3~17로 밀림) |

### 11/30 BLE 추가 (15주차 실습 반영)

| 무엇 | 이전 | 이후 |
|---|---|---|
| 센서 | 카메라 · 조도 · 소리 | + **허리 착용 IMU** (Nano 33 BLE, 실습 키트라 예산 밖, 안내문 FAQ Q8) |
| 통신 | Serial · MQTT | Serial(액추에이터·조도·소리) + **BLE(웨어러블 센서 노드)** + MQTT(원격 알림). 15주차 "세 방식은 조합 대상" 구조 그대로 |
| 펌웨어 | — | 15주차 `ble_imu.ino`를 **고치지 않고** 씀 (20 byte `<H9h` 패킷 Notify). 판정은 Jetson 쪽 Python |
| 스키마 | — | `get_scene()`에 `impact` · `imu_lying` · `wearable_ok` 세 필드 추가 (조각 1). 선택으로 `ack` (흔들어서 "괜찮아요") |
| 새 조각 | — | **조각 3-1: BLE 웨어러블 IMU 링크** (A 줄기, 조각 3과 병렬). 번호를 밀지 않으려고 3-1로 둠 |
| 결합 효과(B2) | 카메라 vs 카메라+소리+조도 | + IMU. 카메라 사각지대(화면 밖·가려짐·어두움)와 IMU 오탐(털썩 앉기·보드 떨어뜨림)을 서로 메움 (조각 8) |
| 측정(조각 15) | 캡처 / pose / 분류기 / LLM / Serial | + **BLE 구간**(충격 → Jetson 수신 지연, 수신율·손실) |

## 정해진 것 (조각을 `/b25`로 넘길 때 다시 묻지 않음)

| 항목 | 결정 | 근거 |
|---|---|---|
| 주제 | 이상행동 감지 경보 (쓰러짐 + 주먹 휘두름) | 사용자 결정 (11/23, 11/25 다시 확인) |
| 카메라 | IoT 실습용 **CSI 카메라를 22핀 케이블까지 함께 대여**. 구매하지 않음 | 사용자 답변 (11/25) |
| 전문가 모델 | `yolo11n-pose`(사전학습) + 관절 좌표 흐름으로 `normal / fall / punch`를 가르는 작은 분류기(팀이 찍은 영상으로 학습) | 사용자 결정. 강의 YOLO 실습 파이프라인을 그대로 씀 |
| LLM | **Qwen3 0.6B(LoRA)와 FunctionGemma 270M(전체 학습)을 둘 다 튜닝해 비교**, 정확도·속도로 시연 모델 하나를 고름 | 사용자 결정. 강의 `Finetune_Colab.ipynb`가 두 모델을 모두 지원 |
| 센서 | CSI 카메라 · 조도 센서(실습 키트) · **소리 감지 센서(구매)** · **허리 착용 IMU(Nano 33 BLE, 실습 키트)** | 서로 다른 센서 4종 → B2. IMU는 15주차 BLE 실습을 그대로 씀 (11/30 추가) |
| 액션 | LED(키트) · **능동 부저 모듈(구매)** · MQTT 알림 | 액션 여러 개 조합 → B2 |
| 범위 | 팀 전체 계획, 담당자는 나중에 정함 (A/B/C 세 줄기는 3명이 나누기 좋게 나눠 둠) | 사용자 결정 |
| Jetson | Orin Nano 8GB(통합 메모리 약 7.6GB), 팀 공용. llama-server는 8080 포트 하나라 **한 번에 한 모델**만 켬 | 13주차 자료 |
| 출발 코드 | `ai_iot`의 `FunctionCalling/`, `Camera/` YOLO 실습, `jetson_timing_lab/part2_precision/`, `Arduino/`, **`BLE/`(`lab4-ble` 브랜치)** | 그대로 가져다 확장하면 작업량이 줄고 E4 근거가 됨. 출처는 README·보고서에 밝힘 |

- 필수 규칙: LLM·전문가 모델 추론은 Jetson 안에서만 합니다. 클라우드 API는 루프에 넣지 않습니다 (R1 위반 시 E1·E3 0점).
- 개인정보: 팀원 얼굴이 나오는 원본 영상은 저장소에 올리지 않고, **관절 좌표 파일만** 올립니다.
- 증거 수집: 조각마다 AI 도구 사용 내역은 `docs/ai-usage.md`, 강좌 기술 적용은 `docs/course-mapping.md`에 그때그때 한 줄씩 적습니다 (B1 +10, E4 근거).
- 가정: 대여한 카메라는 발표(16주차)까지 팀이 계속 씁니다. 더 일찍 돌려줘야 하면 조각 4(촬영)를 먼저 끝내야 합니다.
- 가정: 카메라가 한 대뿐이라 Jetson과 카메라를 쓰는 조각(2·4·6·7·8·13·15)은 같은 시간에 한 사람만 돌릴 수 있습니다. 녹화 파일(조각 4)이 생기면 6·7은 녹화 파일로 대신 돌릴 수 있게 `vision/camera.py`가 파일 입력도 받습니다.

## 조각 순서와 의존 관계

```
0 장비·부품 ──┐
1 뼈대·스키마·경보 규칙 ─┬─▶ A: 3 Arduino 펌웨어·드라이버 ──────────────────────────────────────┐
                         ├─▶ A: 3-1 BLE 웨어러블 IMU ────────────────────────────────────────────┤
                         ├─▶ B: 2 CSI 카메라 연결 ─▶ 4 촬영·좌표 추출 ─┬▶ 5 행동 분류기 학습 ─┐     │
                         │                                              └▶ 6 pose TensorRT 측정 ┴▶ 7 실시간 감지기 ─▶ 8 센서 결합 ─┐
                         └─▶ C: 9 LLM 데이터셋 ─┬▶ 10 튜닝 전 채점 ─┐                                                           │
                                                └▶ 11 Colab 튜닝(2개) ┴▶ 12 Jetson 배포·재채점 ──────────────────────────────────┴▶ 13 에이전트 루프
                                                                                                                                   │
                                                                     14 MQTT ◀────────────────────────────────────────────────────┤
                                                                     15 전체 측정 ◀───────────────────────────────────────────────┘
                                                                     16 README 재현 ─▶ 17 보고서·발표·영상
```

- 1이 끝나면 **A(3) · B(2→4→5·6→7) · C(9→10·11→12)는 서로 독립**입니다. 5와 6도 서로 독립입니다.
- **2는 1을 기다리지 않습니다.** 카메라를 받는 날 바로 시작할 수 있습니다 (스키마와 상관없음).
- 3과 3-1은 서로 독립입니다 (3은 USB Serial, 3-1은 BLE 무선). 3-1은 Jetson과 Nano 33 BLE만 있으면 카메라 없이 시작할 수 있습니다.
- 8은 3·3-1·7을, 13은 8·12를 기다립니다. 14·15는 13 이후 서로 독립입니다.

---

## 조각

### 0. 장비 확인 · 부품 신청 (코드 없음)
- [ ] **의존:** 없음
- **할 일:**
  1. CSI 카메라 대여 신청. 받을 때 **카메라 모델명**(예: IMX219, IMX477)과 **22핀 케이블**이 들어 있는지 확인
  2. 아래 부품을 구글시트에 신청 (**11/29 마감**, 디바이스마트만, 팀당 2만 원·부가세 포함)
  3. 팀 Jetson에서 `~/fc_lab`, `trtexec --version` 확인
- **신청할 부품** (11/25 디바이스마트 상품 페이지 기준. 신청 직전에 가격·재고를 한 번 더 확인):

  | 품목 | 상품 | 단가(부가세 포함) | 준비기간 | 수량 | 금액 |
  |---|---|---|---|---|---|
  | 소리 감지 센서 | [아두이노 사운드 센서모듈 SZH-EK033](https://www.devicemart.co.kr/goods/view?no=1279095) | 1,210원 | 1~2일 | 2 | 2,420원 |
  | 능동 부저 모듈 | [아두이노 부저 모듈 Low + Active SZH-SDBJ-006](https://www.devicemart.co.kr/goods/view?no=1326921) | 847원 | 2~3일 | 2 | 1,694원 |
  | | | | | **합계** | **4,114원** |

  - 수량을 2개씩 잡은 이유: 마감 뒤에는 더 살 수 없고, 한 개가 고장 나도 시연이 멈추지 않게 하기 위해서입니다. 1개씩이면 2,057원입니다.
  - 부저 모듈을 고른 이유: 트랜지스터가 달린 모듈이라 Arduino 핀에 바로 꽂습니다. 부저 단품(400~750원, 준비 1~2일)도 있지만 브레드보드와 트랜지스터 회로를 따로 꾸며야 합니다.
  - 부저 모듈은 **Low 트리거**입니다. 핀을 `LOW`로 내려야 울리므로 펌웨어(조각 3)에서 반대로 써야 합니다.
- **결과:** `docs/parts.md`에 품목·수량·금액·합계 표와 대여 장비(CSI 카메라 모델, 케이블) (보고서 3장에 그대로 씀)
- **검증:** 합계 ≤ 20,000원, 신청 시점에 품절 아님

### 1. 저장소 뼈대 + 도구 스키마 + 경보 규칙표
- [ ] **의존:** 없음
- **건드릴 파일:** `tools/schema.json`, `docs/alarm-policy.md`, `requirements.txt`, `README.md`(안내문 7.2의 8개 절 제목만), `docs/ai-usage.md`, `docs/course-mapping.md`, `NOTICE`(ai_iot 출처), 디렉터리(`firmware/ vision/ llm/ agent/ dataset/ notebooks/ scripts/`)
- **변경:** 데이터셋·에이전트·채점이 모두 읽는 도구 목록 하나와, LLM이 배울 판단 기준표를 정합니다. 도구 초안:
  - `get_scene()` → `{"people": int, "action": "normal"|"fall"|"punch", "conf": float, "duration_s": float, "posture": "standing"|"sitting"|"lying", "lying_s": float, "fell_before_lying": bool, "lux": int, "is_dark": bool, "loud": bool, "impact": bool, "imu_lying": bool, "wearable_ok": bool}`
    - `action`은 1~2초 **움직임**(분류기), `posture`는 지금 **자세**(관절 좌표 규칙). `lying_s`는 지금까지 누워 있은 시간, `fell_before_lying`은 눕기 직전에 쓰러짐이 있었는지
    - `impact`는 최근 몇 초 안에 허리 IMU 충격 피크가 있었는지, `imu_lying`은 허리 IMU가 수평에 가까운지, `wearable_ok`는 BLE 연결이 살아 있는지(끊기면 앞의 둘은 `false`이고 LLM은 카메라만으로 판단)
  - `set_led(mode: "off"|"on"|"blink_slow"|"blink_fast")`
  - `sound_buzzer(pattern: "off"|"short"|"long"|"siren")`
  - `notify(level: "info"|"warning"|"emergency", message: str)` (MQTT)
  - 호출이 필요 없는 입력(잡담, 범위 밖 요청)에는 함수 없이 답함
- **경보 규칙표 예:**
  - 주먹 + 큰 소리 → LED 빠른 깜빡임 + 사이렌 + emergency
  - 쓰러짐 → 바로 일어남 → info("쓰러졌다 일어남")
  - 쓰러짐 → 3초 이상 누워 있음 → LED + 짧은 부저 + warning("확인 필요")
  - 쓰러짐 → 10초 이상 누워 있음 + 조용함 → LED 빠른 깜빡임 + 사이렌 + emergency("의식 확인 필요")
  - 쓰러짐 없이 천천히 누움 → 아무것도 안 함 (쉬는 중)
  - 어두움 + 큰 소리만 → LED 켜서 확인 + info
  - 카메라 누움 + IMU 충격 없음 → 쉬는 중으로 보고 아무것도 안 함 (카메라 `fall` 오탐 억제)
  - 카메라에 사람 없음 + IMU 충격 + IMU 누움 → 화면 밖 낙상: LED + 짧은 부저 + warning("카메라 밖에서 쓰러짐 감지")
  - IMU 충격만 있고 IMU·카메라 모두 서 있음 → info만 (보드 떨어뜨림·부딪힘)
  - 웨어러블 끊김(`wearable_ok=false`) → 카메라 규칙만 적용하고 보고에 "웨어러블 연결 끊김"을 덧붙임
  - "경보 꺼줘" → 모두 off
- **결과:** 스키마가 JSON으로 읽히고, 규칙표의 모든 줄이 스키마에 있는 함수만 씀
- **검증:** 스키마가 바뀌면 3·8~13을 모두 다시 해야 하므로 이 조각에서 `b25-reviewer` 반박을 한 번 받습니다

### 2. [B] CSI 카메라 연결 · 공용 카메라 모듈 (새 조각)
- [ ] **의존:** 0 (카메라 대여), Jetson
- **건드릴 파일:** `vision/camera.py`, `scripts/check_camera.sh`, `tests/test_camera.py`, `docs/camera-setup.md`
- **변경:**
  1. Jetson에 카메라 연결 → 필요하면 `sudo /opt/nvidia/jetson-io/jetson-io.py`에서 카메라 모델에 맞는 CSI 설정을 켜고 재부팅 (Orin Nano 개발 키트는 이 설정을 켜야 카메라가 잡히는 경우가 있음)
  2. `scripts/check_camera.sh`: `ls /dev/video*` → `gst-launch-1.0 nvarguscamerasrc sensor-id=0 num-buffers=60 ! ... ! fakesink`로 화면 없이 2초간 프레임을 받아 보고, `cv2.getBuildInformation()`에 `GStreamer: YES`가 있는지 확인
  3. `vision/camera.py`: 프로젝트의 모든 코드가 카메라를 여는 **유일한 곳**. `open_camera(source)` 하나가 `csi`(GStreamer 파이프라인, `nvvidconv`로 BGR 변환, `appsink drop=1 max-buffers=1`로 밀린 프레임 버림), `usb`(장치 번호), `파일 경로`(녹화 영상) 세 가지를 받음. 해상도·FPS·`flip-method`는 인자로
- **조심할 점:** 강의 절차는 `apt`의 `python3-opencv`(GStreamer 포함)를 `--system-site-packages` 가상환경에서 씁니다. 그런데 `pip install ultralytics`가 GStreamer가 빠진 `opencv-python`을 같이 깔아 시스템 OpenCV를 가릴 수 있습니다. 그러면 CSI 파이프라인이 열리지 않으므로, `check_camera.sh`가 `cv2.__file__` 경로와 GStreamer 여부를 함께 출력하게 하고, 해결 절차를 `docs/camera-setup.md`에 적습니다
- **결과:** Jetson에서 `python -m vision.camera --source csi --seconds 5` → 받은 프레임 수·실제 FPS·해상도 한 줄, 첫 프레임을 `/tmp/csi_test.jpg`로 저장
- **검증:** 1280×720에서 실제 FPS ≥ 25. 같은 명령에 `--source sample.mp4`를 주면 파일로도 같은 형식의 결과가 나옴. pytest는 녹화 파일 입력만으로 돌아감(카메라 없이). 카메라를 뽑은 채 `--source csi` → 멈추지 않고 "카메라를 열 수 없습니다" 오류로 끝남

### 3. [A] Arduino 펌웨어 + Serial 드라이버
- [ ] **의존:** 1 (부품은 0)
- **건드릴 파일:** `firmware/alarm/alarm.ino`(ai_iot `led_serial.ino` 확장), `agent/serial_link.py`(ai_iot `fc_c_arduino_agent.py`의 Arduino 클래스 확장), `tests/test_serial_link.py`
- **변경:** 명령 프로토콜(`LED BLINK_FAST`, `BUZZ SIREN`, `READ` → `{"lux":312,"sound":580}`)과 실물 없이 도는 가짜 장치 모드(fc_c의 가짜 모드 방식). 부저 모듈은 Low 트리거(조각 0)
- **결과:** `python -m agent.serial_link BUZZ SIREN` → 부저가 울리고 `ACK`, `READ` → 조도·소리 값
- **검증:** 실물에서 명령 전부 동작 + 가짜 장치로 pytest(모르는 명령 → `ERR`). 조도는 ai_iot `light_filter.py`처럼 이동평균 필터, 소리는 짧은 시간 창의 최댓값으로 판정 (Lab.1 디바운싱·필터링 매핑). 소리 센서에 아날로그 출력(AO)이 없으면 디지털 출력(DO)과 모듈의 가변저항 문턱값으로 `loud`만 냄

### 3-1. [A] BLE 웨어러블 IMU 링크 (11/30 추가, 15주차 BLE 실습 확장)
- [ ] **의존:** 1 (스키마). 부품은 실습 키트 Nano 33 BLE + 보조배터리
- **건드릴 파일:** `firmware/ble_imu/ble_imu.ino`(ai_iot `BLE/ble_imu` 그대로 복사, `DEVICE_NAME`·`IMU_REV`만 팀 값), `agent/ble_imu_link.py`(ai_iot `BLE/imu_receive.py` · `imu_tilt.py` · `ble_common.py` 기반), `tests/test_ble_imu_link.py`
- **변경:**
  1. 보드를 **허리 벨트(배꼽 쪽)**에 고정하고 보조배터리로 전원. 펌웨어는 15주차 그대로라 새로 짤 것이 없음
  2. `agent/ble_imu_link.py`: bleak로 Notify 구독(`<H9h`, 가속도 ×0.001 g) → 백그라운드에서 최신 상태만 유지
     - `impact`: 가속도 크기 √(ax²+ay²+az²)가 문턱값(예: 2.5 g)을 넘은 뒤 몇 초간 `true`
     - `imu_lying`: 15주차 상보 필터 pitch(또는 roll)가 수평 근처(예: |pitch| > 60°)로 일정 시간 이상
     - `wearable_ok`: 마지막 패킷이 1초 안에 왔는지. 끊기면 자동 재연결(백오프), 그동안 `impact`·`imu_lying`은 `false`
     - seq 번호로 손실 수를 셈 (15주차 Part C 방식)
  3. **(선택) 흔들어서 응답:** 경고 뒤 착용자가 보드를 흔들면(15주차 과제 3, 자이로 크기 문턱값) `ack=true` → LLM이 경보를 낮추고 "본인이 괜찮다고 응답"이라고 보고. 시간이 남으면 함
  - 문턱값(g, 각도, 유지 시간)은 상수로 빼 두고 실측으로 정함 (팀원이 매트 위에서 쓰러짐·앉기·눕기 각 10회)
- **결과:** `python -m agent.ble_imu_link` → 한 줄에 `{"impact":false,"imu_lying":false,"wearable_ok":true,"rate_hz":20.0,"lost":0}`가 계속 갱신
- **검증:** 매트 위 쓰러짐 10회 중 `impact` 검출 횟수, 털썩 앉기·보드 떨어뜨리기에서 오탐 횟수 기록. 보드 전원을 뽑으면 1초 안에 `wearable_ok=false`, 다시 켜면 자동 재연결. 녹화한 패킷 CSV로 판정 로직 pytest(보드 없이)
- **강좌 매핑:** BLE(Peripheral/Central, GATT Notify, 20 byte 이진 패킷, MTU), 상보 필터, 수신율·손실 측정. 보안: 보드가 누구의 연결이든 받는 위험 → 연결할 보드 주소를 고정(화이트리스트)하고 보고서 한계 절에 페어링·암호화를 적음 (Edge AI 보안 매핑)

### 4. [B] 행동 영상 촬영 · 관절 좌표 추출
- [ ] **의존:** 1, 2
- **건드릴 파일:** `vision/record.py`, `vision/extract_keypoints.py`, `dataset/actions/README.md`, `dataset/actions/*.npz`(좌표만)
- **변경:** **시연 때와 같은 자리·높이·각도에 CSI 카메라를 두고** `vision/record.py`(조각 2의 `open_camera` 사용)로 팀원 3명이 `정상(걷기·앉기·손 흔들기) / 쓰러짐 / 주먹 휘두름`을 조명·거리를 바꿔 가며 촬영 → yolo11n-pose로 프레임별 관절 17개 좌표 추출 → 일정 길이(예: 1~2초) 창으로 잘라 라벨. 원본 영상은 Jetson/개인 PC에만 두고 저장소에는 올리지 않음
- **폰 영상:** 카메라를 못 쓰는 시간에 찍은 폰 영상은 **train에만** 보탭니다. test는 CSI로 찍은 것만 씁니다 (시연 환경 정확도를 재야 하므로)
- **결과:** 클래스별 창 개수 표(CSI / 폰 구분). **촬영한 사람 기준으로 train/test 분할**(한 명은 test 전용)
- **검증:** 좌표를 영상 위에 다시 그린 샘플 몇 개를 눈으로 확인, 라벨 오류 0건. "손 흔들기·팔 뻗기"처럼 주먹과 헷갈리는 정상 동작이 정상 클래스에 들어 있음. 어두운 조명에서 찍은 창도 들어 있음 (CSI 소형 센서는 어두우면 노이즈가 커져 관절이 흔들림 → 조각 8의 근거)

### 5. [B] 행동 분류기 학습
- [ ] **의존:** 4
- **건드릴 파일:** `vision/train_action.py`(또는 `notebooks/train_action.ipynb`), `vision/action_model.py`, `tests/test_action_model.py`
- **변경:** 관절 좌표 흐름 → 3클래스를 내는 작은 모델(MLP/1D-CNN/GRU 중 test 결과로 선택) 학습, 좌표 정규화(사람 위치·크기 영향 제거), ONNX 내보내기
- **결과:** `python -m vision.train_action` → test셋 정확도·클래스별 재현율·혼동행렬, `action.onnx`
- **검증:** test 전용 팀원의 CSI 영상에서 쓰러짐·주먹 재현율을 따로 확인. 이 숫자가 낮으면 4로 돌아가 촬영을 늘림

### 6. [B] yolo11n-pose TensorRT 변환 · 정밀도별 측정
- [ ] **의존:** 4 (INT8 캘리브레이션 이미지 = CSI로 찍은 프레임), Jetson
- **건드릴 파일:** `scripts/build_engines.sh`, `vision/bench_pose.py`
- **변경:** ai_iot `Camera/` 실습 절차(ONNX 내보내기 → Jetson `trtexec`)로 FP32/FP16/INT8 엔진을 만들고, ai_iot `part2_precision/eval_engine.py` 방식으로 측정
- **결과:** `python -m vision.bench_pose` → 정밀도 3종 × (평균/p95 지연 ms, 메모리 MB, **5의 분류기를 붙였을 때 최종 행동 정확도**) 표 (E1 우수 구간 필수 근거)
- **검증:** `nvpmodel`·`jetson_clocks`로 전력 모드·클럭을 고정한 뒤 측정했음을 표에 표기. INT8에서 행동 정확도가 얼마나 떨어지는지 숫자로 확인 → 시연에 쓸 정밀도를 이 표로 고름

### 7. [B] 실시간 이상행동 감지기 (Jetson)
- [ ] **의존:** 5, 6
- **건드릴 파일:** `vision/detector.py`, `tests/test_detector.py`
- **변경:** `open_camera("csi")` → pose 엔진 → 좌표 창 → 분류기 → `{"people","action","conf","duration_s","posture","lying_s","fell_before_lying"}`. 한두 프레임짜리 오탐은 무시하도록 N프레임 이상 이어질 때만 이상으로 판정.
  - **자세 규칙(학습 없음):** 어깨 중점–엉덩이 중점 선이 수평에 가깝거나(예: 수평과 30° 이내) 사람 박스의 가로/세로 비가 1보다 크면 `lying`, 엉덩이와 무릎 높이가 비슷하면 `sitting`, 나머지는 `standing`. 각도·비율 문턱값은 상수로 빼 두고 실측으로 정함
  - **상태 추적:** `lying`이 이어진 시간을 `lying_s`로 재고, 눕기 직전 몇 초 안에 `fall`이 있었으면 `fell_before_lying=true`. 일어나면 둘 다 초기화 Jetson에 모니터가 없을 때는 강의 `yolo_stream.py`처럼 Flask로 결과 화면을 `http://192.168.55.1:5000`에 띄움
- **결과:** Jetson에서 `python -m vision.detector --source csi --show` → 화면에 관절과 판정, 초당 처리 프레임 표시
- **검증:** 팀원이 카메라 앞에서 동작별 10회씩 해서 맞힌 횟수 기록. 자세도 서기·앉기·눕기(카메라 쪽으로 / 옆으로) 각 10회 맞힌 횟수 기록, "쓰러져서 누움"과 "천천히 누움"이 `fell_before_lying`으로 갈리는지 확인. 녹화 파일 입력(`--source 파일`)으로도 돌려 같은 결과가 나오는지 pytest, 자세 규칙은 손으로 만든 관절 좌표로 pytest

### 8. 센서 결합 (`get_scene`)
- [ ] **의존:** 3, 3-1, 7
- **건드릴 파일:** `agent/scene.py`, `tests/test_scene.py`
- **변경:** 감지기 결과 + 조도 + 소리 + 허리 IMU를 합쳐 스키마의 반환 모양으로 만듦
- **결과:** 실물 앞에서 `python -m agent.scene` → 스키마 모양 JSON 한 줄
- **검증:** 상황표(밝음/어두움 × 정상/쓰러짐/주먹 × 조용함/시끄러움)에서 **카메라 단독 vs 카메라+소리+조도**의 오탐·미탐 수 비교 → B2 "단일 센서 대비 효과" 근거 (예: 손 흔들기 오탐이 소리 조건으로 줄어듦, 어두워 카메라 conf가 낮을 때 소리로 보완). 쓰러짐은 **카메라 단독 / IMU 단독 / 카메라+IMU** 세 줄로 따로 비교하고, 상황표에 "화면 밖에서 쓰러짐"·"천천히 누움"·"털썩 앉기"·"보드 떨어뜨림"을 넣음

### 9. [C] LLM 함수 호출 데이터셋
- [ ] **의존:** 1
- **건드릴 파일:** `llm/make_train_data.py`(ai_iot 파일 확장), `dataset/llm/train.jsonl`, `dataset/llm/eval_set.jsonl`, `dataset/llm/README.md`
- **변경:** 강의 형식(`messages` = system, user, 도구 호출·결과…, 정답 assistant)을 그대로 쓰고, 새 도구와 두 종류의 입력을 담음
  - 이벤트 입력: `[이벤트] 이상행동 감지` → `get_scene()` → 결과에 따라 규칙표대로 `set_led`·`sound_buzzer`·`notify` 조합. 쓰러짐 뒤 누운 시간(`lying_s`)·`fell_before_lying`·소리 조합이 다른 예를 고르게 넣고, "천천히 누움 → 호출 없음" 예도 넣음. 허리 IMU 필드(`impact`·`imu_lying`)가 카메라와 엇갈리는 예와 `wearable_ok=false` 예도 고르게 넣음
  - 사용자 명령: "경보 꺼줘", "지금 상황 어때?", "부저만 꺼" 등 다양한 말투 + 호출이 필요 없는 문장
- **결과:** `python -m llm.make_train_data` → train.jsonl(강의 기본 1,500개 수준), 손으로 쓴 eval_set.jsonl(학습 문장과 겹치지 않음)
- **검증:** 모든 정답 호출이 `tools/schema.json`과 규칙표에 맞는지 자동 검사 통과, eval과 train 사이 같은 문장 0건. 검수로 고친 건수를 `docs/ai-usage.md`에 기록

### 10. [C] 채점 스크립트 + 튜닝 전 점수
- [ ] **의존:** 9
- **건드릴 파일:** `llm/fc_eval.py`(ai_iot 파일 확장), `tests/test_fc_eval.py`
- **변경:** 강의 채점 방식에 **함수 조합 일치율**(이벤트 하나에 여러 함수를 부르는 경우)과 **호출 불필요 정답률**을 더함
- **결과:** Jetson에서 베이스 Qwen3 0.6B · FunctionGemma 270M 각각 `python -m llm.fc_eval --tag base-q06` → 정확도·평균 응답 시간·토큰/초가 담긴 결과 JSON
- **검증:** 정답을 그대로 넣은 가짜 응답 → 100%, 빈 응답 → 0%가 나오는 pytest

### 11. [C] Colab 파인튜닝 (두 모델) → GGUF
- [ ] **의존:** 9
- **건드릴 파일:** `notebooks/Finetune_Colab.ipynb`(ai_iot 노트북 확장)
- **변경:** `MODEL_CHOICE`를 바꿔 FunctionGemma(전체 학습)와 Qwen3 0.6B(LoRA)를 각각 학습 → GGUF(Q8_0) 변환. 하이퍼파라미터와 loss를 노트북 출력으로 남김
- **결과:** README의 "Open in Colab" 링크로 처음부터 실행하면 `.gguf` 두 개가 나옴
- **검증:** "런타임 초기화 후 모두 실행" 통과. 노트북 안의 학습 전/후 채점이 두 모델 모두 올라감

### 12. [C] Jetson 배포 · 튜닝 후 재채점 · 모델 선택
- [ ] **의존:** 10, 11, Jetson
- **건드릴 파일:** `scripts/start_server.sh`(ai_iot 파일 기반), `docs/results.md`
- **변경:** 튜닝 모델 두 개를 차례로 띄워 10의 스크립트로 같은 eval셋을 다시 채점
- **결과:** **2모델 × 튜닝 전/후 정확도 + 토큰/초 + 메모리** 표 (E2 우수 구간 필수 근거) → 정확도·속도로 시연 모델을 고르고 이유를 적음
- **검증:** Wi-Fi를 끈 상태에서 채점 완주. pose 엔진 + CSI 캡처와 동시에 띄웠을 때 tegrastats 메모리 기록

### 13. 에이전트 루프 통합 (Perceive → Plan → Act → 보고)
- [ ] **의존:** 8, 12
- **건드릴 파일:** `agent/main.py`(ai_iot `fc_c_arduino_agent.py`의 루프 구조 기반), `agent/validate.py`, `tests/test_validate.py`
- **변경:** 감지기가 이상을 판정하면 이벤트 메시지를, 사용자가 입력하면 명령을 LLM에 보냄 → 함수 호출을 **스키마 검증 후에만** 실행 → 결과를 LLM에 돌려 보고 문장 생성. 같은 이벤트가 연달아 와도 경보를 중복으로 울리지 않음. 모든 단계를 로그로 남김
- **결과:** `python -m agent.main` 후 CSI 카메라 앞에서 주먹 휘두름 + 박수 → 로그에 `감지 → get_scene → set_led/sound_buzzer/notify → 보고`가 찍히고 실제 LED·부저 동작. "경보 꺼줘" → 모두 꺼짐
- **검증:** 시연 시나리오 3개 이상을 실물에서 각 5회 반복해 성공 횟수 기록. 스키마에 없는 함수나 범위 밖 인자는 실행하지 않고 거절하는 pytest

### 14. MQTT 원격 알림 · 명령
- [ ] **의존:** 13
- **건드릴 파일:** `agent/mqtt_link.py`(ai_iot `mqtt_bridge.py` 기반)
- **변경:** `notify()`를 MQTT publish로 연결, 폰/PC에서 보낸 명령을 에이전트 입력으로 받음. 브로커 사용자 인증 설정 (Edge AI 보안 강좌 매핑)
- **결과:** 폰 MQTT 앱에 emergency 알림 수신, 앱에서 "경보 꺼줘" → 부저 꺼짐
- **검증:** 브로커를 끊어도 감지·LLM·액추에이터 루프는 계속 동작

### 15. 전체 성능 측정
- [ ] **의존:** 6, 13
- **건드릴 파일:** `scripts/measure_loop.py`, `docs/results.md`
- **변경:** 동작 발생 → 부저가 울리기까지 구간별(**CSI 캡처** / pose / 분류기 / **BLE 수신** / LLM / Serial) 지연과 전체 응답 시간, 메모리·전력 측정
- **결과:** `docs/results.md`에 표 (보고서 9장, 발표 핵심 결과 슬라이드)
- **검증:** 20회 이상 반복한 평균·p95, Wi-Fi 끈 상태 표기

### 16. README 완성 · 제3자 재현
- [ ] **의존:** 2~15
- **건드릴 파일:** `README.md`
- **변경:** 안내문 7.2의 8개 절 전부 (CSI 카메라 연결·`jetson-io` 설정, 핀 연결표, 모델 다운로드·엔진 빌드, Colab 링크, 설치·실행 순서, 검증 시나리오, 팀원 역할)
- **결과:** 시연 영상 링크가 붙은 README
- **검증:** 그 부분을 맡지 않은 팀원이 **README만 보고** 설치→실행→검증을 따라 해 막힌 곳 0개 (E6)

### 17. 보고서 · 발표자료 · 백업 영상 (코드 없음)
- [ ] **의존:** 16
- **결과:** 보고서 PDF(안내문 7.1 목차 15절, 3장 부품 내역에 대여 장비도 표기), 발표자료(AI 도구 슬라이드·기여도 슬라이드 포함), 1분 백업 시연 영상
- **검증:** 안내문 7.3 체크리스트 12항목 전부 체크 · 기여도 %가 보고서와 발표자료에서 같음 · AI가 제안한 참고문헌 실존 확인 · 7분 리허설 2회 이상 · 팀원 전원이 시스템 전체를 설명 가능

---

## 증명 안 된 것 (조각을 시작할 때 먼저 확인)

| 무엇 | 왜 모르나 | 확인하는 조각 | 안 되면 |
|---|---|---|---|
| 대여 카메라 모델과 Jetson 인식 여부 | 모델명을 아직 모름. 모델에 따라 `jetson-io` 설정이 다름 | 2 | 조교에게 Orin Nano에서 쓴 설정을 물음. 끝내 안 되면 USB 카메라 대여를 요청 (`vision/camera.py`의 `usb` 경로가 이미 있음) |
| `ultralytics` 설치 뒤에도 OpenCV가 GStreamer를 쓰는지 | 팀 Jetson에서 돌려 보지 않음 | 2 | pip로 깔린 `opencv-python`을 지우고 시스템 OpenCV를 씀 |
| 1280×720 · 25 FPS 이상이 나오는지 | 카메라 모델에 따라 지원 모드가 다름 | 2 | 해상도를 낮춤 (pose 입력은 어차피 640) |
| 소리 센서에 아날로그 출력(AO)이 있는지 | 상품 페이지에 핀 정보가 없음 | 3 | DO + 가변저항 문턱값으로 `loud`만 씀 (스키마는 그대로) |
| 부저 모듈 준비기간 | 페이지 요약은 2~3일인데, 페이지 아래쪽에 해외구매 10~15일 안내문이 있음 (이 상품에 해당하는지 불분명) | 0 | 신청 전에 페이지를 직접 열어 확인. 해외구매면 부저 단품(예: GEC05S 능동 부저, 약 1일)과 트랜지스터 회로로 바꿈 |
| 자세 규칙이 카메라 각도에서 맞는지 | 카메라 쪽으로 누우면 몸통 선이 짧게 보여 각도로 가르기 어려울 수 있음 | 7 | 카메라를 옆·약간 위에서 비추게 설치하고, 그래도 틀리면 분류기에 `lying` 클래스를 추가(B안) |
| Nano 33 BLE를 기말까지 쓸 수 있는지 | 15주차 실습 키트(팀당 1개), 반납 조건을 모름 | 0 | 조교에게 확인. 못 쓰면 3-1을 빼고 스키마의 IMU 필드를 항상 `wearable_ok=false`로 둠 (나머지 조각은 그대로) |
| 쓰러질 때 BLE 연결이 유지되는지 | 몸이 안테나를 가리고 충격이 큼. 실내 약 10 m라 시연장 거리는 문제없을 것으로 봄 | 3-1 | 연결이 끊겨도 `wearable_ok=false`로 카메라만 판단하게 해 두었으므로 시연은 계속됨. 끊긴 횟수를 한계 절에 기록 |
| 시연 중 다른 기기가 보드에 먼저 연결하는지 | 보드는 한 번에 central 1대와만 연결 | 3-1, 13 | 시연 전 팀원 노트북·폰 블루투스 끔, Jetson이 보드 주소로만 연결 |
| 카메라를 발표까지 빌릴 수 있는지 | 대여 조건을 모름 | 0 | 조각 4(촬영)를 반납 전에 끝냄 |
