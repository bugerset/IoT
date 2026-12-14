# 1인 가구 어르신 낙상 돌봄 에이전트

Jetson Orin Nano 한 대에서 CSI 카메라와 허리 IMU로 어르신의 낙상을 감지하고, 로컬 LLM이 조도·소리와 함께 경보 수준을 판단해 LED·부저·MQTT 보호자 알림을 실행하는 에이전트입니다.

시연 영상: (작성 예정)

## 1. 시스템 구성

- [x] Jetson 모델 / JetPack 버전: Jetson Orin Nano 8GB, L4T R36.4.3(JetPack 6.2), Ubuntu 22.04, Python 3.10.12, CUDA 12.6, TensorRT 10.3, OpenCV 4.5.4(GStreamer). 전원 모드 `MAXN_SUPER` (12/11 실측 기기)
- [x] LLM 오케스트레이터와 전문가 모델(딥러닝) 역할

  ```
  카메라 ─▶ [전문가 모델] yolo11n-pose TensorRT FP16 ─▶ 관절 17개 → 자세·넘어짐 규칙(vision/detector.py) ─┐
  허리 IMU(Nano 33 BLE) ─▶ 충격·누움·흔들어 응답(agent/ble_imu_link.py) ──────────────────────────────┤
  Arduino 조도·소리 ─▶ 어두움·큰 소리(agent/serial_link.py) ────────────────────────────────────────────┤
                                                                       장면 결합(agent/scene.py) ◀──┘
                                                                              │ get_scene
                                       [LLM 오케스트레이터] 튜닝 Qwen3 0.6B (llama.cpp, Jetson 온디바이스)
                                              │ notify · set_led · sound_buzzer (실행 전 검사 agent/validate.py)
                                              ▼
                                  LED·부저(Arduino) · 보호자 폰(MQTT) · 시연 화면(:8000)
  ```
  - 전문가 모델(pose)은 사람·관절을 찾고, 규칙이 자세(standing·sitting·lying)와 넘어짐(fell)을 정해 `get_scene`의 `posture`·`action`·`lying_s`로 LLM에 넘깁니다 (필수 요구 R2).
  - LLM은 장면을 읽고 경보 규칙(`docs/alarm-policy.md`)에 맞는 함수를 순서대로 부르고, 보호자에게 보낼 보고 문장을 씁니다. 보호자 명령("경보 꺼줘", "지금 어때?")도 함수 호출로 처리합니다.
  - 안전장치: 이벤트 호출은 정책 정답의 앞부분만 실행하고, LLM이 멈추거나 서버가 죽으면 남은 호출을 코드가 정책대로 실행합니다. 그래서 경보 동작은 항상 정책과 같고, LLM은 판단 설명과 문장을 맡습니다.
- [x] LLM에 제공하는 함수(도구) 목록 (`tools/schema.json`)
  - `get_scene`: 지금 장면(사람 수, 동작, 자세, 누운 단계, 낙상 상태, 밝기, 소리, 허리 센서의 충격·누움·연결, 흔들어 응답)을 읽습니다.
  - `notify`: 휴대폰으로 알림을 보냅니다. 알림 수준과 문장은 사유에 따라 장치가 정합니다.
  - `set_led`: LED 모드를 바꿉니다 (`off`, `on`, `blink_slow`, `blink_fast`).
  - `sound_buzzer`: 부저를 울립니다 (`off`, `short`, `siren`).
- [x] 센서·액추에이터 목록과 핀 연결표 (배선도 `docs/wiring-uno.svg`)

  | 장치 | 종류 | 연결 | 펌웨어·코드 |
  |---|---|---|---|
  | 카메라 | 센서 | CSI(`--source csi`) 또는 USB 웹캠(`--source usb`, 12/11 실측은 Logitech C270 640×480) | `vision/camera.py` |
  | 허리 IMU (Arduino Nano 33 BLE, BMI270) | 센서 | BLE, 이름 `N33-1279`, IMU Notify 20 byte(20 Hz), 보조배터리로 허리 벨트에 | `firmware/ble_imu/ble_imu.ino`, `agent/ble_imu_link.py` |
  | 조도 센서 (CdS 분압) | 센서 | Uno A0 | `firmware/home/home.ino` |
  | 소리 센서 (SZH-EK033, DO) | 센서 | Uno D2, 5V | 〃 |
  | LED | 액추에이터 | Uno D7 → 220 Ω → LED → GND | 〃 |
  | 능동 부저 (SZH-SDBJ-006, Low 트리거) | 액추에이터 | Uno D8 | 〃 |
  | Arduino Uno | 제어 보드 | Jetson USB(Serial 9600), 명령 `LED …`·`BUZZ …`·`READ` | `agent/serial_link.py` |

  - 어두움 기준은 장소마다 다릅니다. `python3 -m agent.serial_link --watch`로 밝을 때와 센서를 가렸을 때 값을 보고 그 사이로 `fallcare.json`의 `dark_below`(또는 `--dark-below`)를 정합니다. 12/11 시연 장소는 밝을 때 약 115, 가렸을 때 약 28이라 60입니다.
  - 소리 센서는 모듈의 가변저항으로 감도를 맞춥니다. 조용할 때 `loud`가 계속 1이면 감도를 낮춥니다.

## 2. 디렉터리 구조

- [x] 디렉터리 목록
  - `firmware/`: Arduino 펌웨어 (LED, 부저, 조도·소리 센서, BLE 허리 IMU)
  - `vision/`: CSI 카메라 모듈, 관절 좌표 규칙 기반 낙상 감지기
  - `llm/`: LLM 학습 데이터 생성, 함수 호출 채점
  - `agent/`: Serial 드라이버, BLE IMU 링크, 장면 결합, 에이전트 루프, MQTT 연결
  - `dataset/`: 낙상 영상에서 뽑은 관절 좌표, LLM 학습·평가 데이터
  - `notebooks/`: Colab 파인튜닝 노트북
  - `scripts/`: 엔진 빌드, 서버 실행, 측정 스크립트
  - `tools/`: LLM 도구 목록과 경보 규칙 파일, 검사 스크립트
  - `tests/`: pytest 테스트
  - `docs/`: 경보 규칙, AI 도구 사용 내역, 강좌 매핑표 등 문서

## 3. 전문가 모델 준비

- [x] 모델 파일 다운로드 경로
  - `yolo11n-pose.pt`(사전학습, COCO 관절 17개)는 `yolo export` 실행 시 ultralytics가 자동으로 내려받습니다. 엔진·ONNX는 `models/`에 생성되며 저장소에 올리지 않습니다.
- [x] ONNX 변환 · TensorRT 엔진 빌드 명령 (Jetson 실행 전, 상세는 `docs/camera-setup.md`)
  ```bash
  sudo nvpmodel -m 0 && sudo jetson_clocks
  scripts/build_engines.sh        # ONNX 내보내기 → INT8 캘리브레이션 프레임 촬영 → FP32/FP16/INT8 엔진
  ```
  - 카메라 없이 녹화 영상으로 캘리브레이션: `python3 scripts/calib_from_clips.py "clips/takes/*.mp4" calib_frames` 뒤 `build_engines.sh` (12/11 실측 방법)
  - venv에 CUDA 13용 torch가 깔려 엔진 실행이 `cudaErrorInsufficientDriver`로 실패하면 `docs/camera-setup.md` 1절의 `~/pylib_cu126` 우회
  - 12/11 Jetson 결과: FP32 26.0 ms, **FP16 14.4 ms(69.6 FPS, 시연 사용)**, INT8 18.7 ms (`docs/results.md`)

## 4. LLM Fine-tuning (Colab)

- [x] 노트북 경로 및 "Open in Colab" 링크
  - 노트북: `notebooks/finetune_colab.ipynb` (Colab에서 `파일 → 노트 업로드`로 엽니다)
  - [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/bugerset/IoT/blob/dev/notebooks/finetune_colab.ipynb) (비공개 저장소라 Colab에서 GitHub 로그인·저장소 접근 허용이 필요합니다. 안 되면 업로드로 엽니다)
- [x] 데이터셋 위치·형식
  - 학습 `dataset/llm/train.jsonl`(1500행), 평가 `dataset/llm/eval_set.jsonl`(72문항). 형식은 `dataset/llm/README.md`
- [x] 실행 순서, GGUF 파일 다운로드·Jetson 전송 방법 (Colab에서는 아직 실행하지 않았고, 학습 시간은 측정 전입니다)
  1. 저장소 맨 위 폴더에서 `scripts/pack_colab.sh`를 실행해 `colab_bundle.zip`을 만듭니다. 커밋한 내용만 들어갑니다.
  2. Colab에서 노트북을 열고 런타임을 T4 GPU로 바꿉니다.
  3. 셀을 위에서부터 실행합니다: `colab_bundle.zip` 업로드 → `MODEL_CHOICE`(`functiongemma` 또는 `qwen3-0.6b`) 선택 → 데이터 검사 → 학습 전 채점 → 학습 → 학습 후 채점 → GGUF 변환 → 다운로드
  4. 다른 모델은 `런타임 → 세션 다시 시작` 뒤 `MODEL_CHOICE`만 바꿔 다시 실행합니다.
  - 노트북은 파이썬 패키지 버전과 llama.cpp 커밋을 고정해 설치합니다.
  - 받는 파일(`functiongemma`의 예): `functiongemma-fallcare-Q8_0.gguf`, `functiongemma-fallcare-Q4_K_M.gguf`, `results_functiongemma_before.json`, `results_functiongemma_after.json`. Qwen3는 이름이 `qwen3-0.6b-fallcare-*.gguf`, `results_qwen3-0.6b_*.json`입니다.
  - Jetson 전송: `scp <파일이름>.gguf <사용자>@<JETSON_IP>:~/models/`

## 5. Jetson 환경 설치

- [x] 의존성 설치 (Jetson Orin Nano, JetPack 6 기준. 명령은 저장소 맨 위 폴더에서)
  ```bash
  python3 -m venv --system-site-packages ~/venvs/iot     # JetPack의 TensorRT·OpenCV(GStreamer)가 보이게
  source ~/venvs/iot/bin/activate
  pip install -r requirements.txt                       # jsonschema·pytest·bleak·pyserial·paho-mqtt·numpy
  sudo usermod -aG dialout $USER                        # Arduino Serial 권한 (한 번, 다시 로그인)
  ```
  - 카메라·pose 쪽 추가 설치(`cuda-python`, `ultralytics`)와 OpenCV 충돌 해결은 `docs/camera-setup.md` 1절
  - 설치 확인: `python3 -m pytest -q` (장비 없이 전부 통과해야 함)
- [x] LLM 서버 (llama-server, 강의 Function Calling Lab.3의 Docker 이미지 `ghcr.io/nvidia-ai-iot/llama_cpp:r36.4-tegra-aarch64-cu126-22.04`)
  1. 모델 파일을 Jetson `~/models/`에 둡니다 (Mac에서)
     ```bash
     scp qwen3-0.6b-fallcare-Q8_0.gguf qwen3-0.6b-fallcare-Q4_K_M.gguf <사용자>@<JETSON_IP>:~/models/
     ```
  2. 서버를 켭니다. 첫 실행은 이미지를 받느라 오래 걸릴 수 있습니다.
     ```bash
     scripts/start_server.sh            # 튜닝 Qwen3 0.6B Q8_0 (시연 기본). qwen-q4 · gemma · base-qwen · stop · status
     ```
     - 옵션: `--jinja`(도구 호출용 chat template), `-ngl 99`(전부 GPU), `-c 4096`, `--port 8080`, Qwen3는 `--reasoning-budget 0`
     - 포트 8080을 강의 서버(`fc_llm`)가 쓰고 있으면 먼저 끄라고 알려 줍니다
  3. Jetson에서 GGUF 채점 (결과를 `docs/results.md`에 추가)
     ```bash
     python3 -m llm.fc_eval --tag qwen3-0.6b-Q8_0-jetson
     scripts/start_server.sh qwen-q4 && python3 -m llm.fc_eval --tag qwen3-0.6b-Q4_K_M-jetson
     ```

## 6. 실행 방법

- [x] 시연 실행 (Jetson, 저장소 맨 위 폴더). 장치가 없으면 그 장치 없이 돌고, 화면·로그에 끊김으로 나옵니다.
  1. 연결: Arduino Uno는 USB로 Jetson에(배선은 `docs/wiring-uno.svg`, 펌웨어 `firmware/home/home.ino`), Nano 33 BLE는 허리 벨트 파우치에 보조배터리와 함께, CSI 카메라
  2. LLM 서버를 띄웁니다 (조각 11, 기본 주소 `http://localhost:8080`). 꺼져 있어도 경보는 정책대로 나가고, 명령은 "경보 꺼줘"처럼 정해진 말만 처리합니다.
  3. 실행
     ```bash
     python3 -m agent.main --live
     ```
     - 기본값은 `fallcare.json`에서 읽습니다: Nano 이름 `N33-1279`(이름으로 찾아 연결, 끊기면 다시 연결), MQTT 브로커·팀(토픽 `aiot-hs/fallcare-1279/guardian/...`), 카메라 엔진 `models/yolo11n-pose_fp16.engine`(없으면 카메라 없이), 웹 화면 켬
     - Arduino 포트는 자동으로 찾습니다. 직접 정하려면 `--port /dev/ttyACM0`
     - 바꿀 값만 옵션으로 덮어씁니다. 장치를 빼려면 빈 값: `--camera "" --imu-name "" --mqtt-host ""`, 웹 화면 끄기 `--no-web`
     - 브로커 사용자 인증을 쓰면 `--mqtt-user <id>`와 환경 변수 `MQTT_PASSWORD` (비밀번호는 파일에 넣지 않습니다)
  4. Nano가 연결되면 처음 2초는 허리에 차고 바로 선 자세로 있습니다 (기준 자세 측정, `--calib`).
  5. 시연 화면: 터미널에 찍힌 `http://<Jetson IP>:8000`을 같은 Wi-Fi의 노트북·폰 브라우저로 엽니다. 카메라(관절·자세), 지금 규칙과 경보 단계, LED·부저, 센서, 보호자 알림, 로그가 나오고, 명령 버튼·입력창으로 "경보 꺼줘" 같은 말을 보낼 수 있습니다.
  6. 보호자 폰: MQTT 앱(안드로이드 IoT MQTT Panel, 아이폰 MQTTool 등)에서 브로커 `broker.hivemq.com:1883`, `aiot-hs/fallcare-1279/guardian/#` 구독 → 알림(`alert`)·답(`reply`)·연결 상태(`status`). 질문은 `aiot-hs/fallcare-1279/guardian/ask`에 "지금 어때?" 같은 말을 그대로 보냅니다.
     - 폰에서 "경보 꺼줘"까지 하려면 공개 브로커 대신 Jetson의 비밀번호 있는 mosquitto를 씁니다. 공개 브로커에서는 아무나 보낼 수 있어 상태 질문만 받습니다.
       ```bash
       sudo bash scripts/setup_mosquitto.sh            # 한 번만: 설치, guardian 계정(비밀번호는 무작위로 ~/.mqtt_guardian), 익명 접속 막기, 자체 시험
       export MQTT_PASSWORD=$(cat ~/.mqtt_guardian)    # 비밀번호가 셸 기록에 남지 않게
       python3 -m agent.main --live --mqtt-host localhost --mqtt-user guardian
       ```
       폰 앱은 브로커 `<Jetson IP>:1883`, 사용자 `guardian`, 비밀번호는 Jetson에서 `cat ~/.mqtt_guardian`. 폰과 Jetson이 같은 Wi-Fi여야 합니다(학교 Wi-Fi가 기기끼리 막으면 폰 핫스팟). 시연이 끝나면 `sudo systemctl disable --now mosquitto`
  7. 끝낼 때 `Ctrl+C` (LED·부저를 끄고 종료)
- [x] 장비 없이 연습: `python3 -m agent.main --live --fake-arduino --imu-name "" --mqtt-host ""` → 키보드나 웹 화면으로 명령을 보내 봅니다.
- [x] 장치별 단독 확인
  - Arduino: `python3 -m agent.serial_link --watch` (조도·소리 값), `python3 -m agent.serial_link BUZZ SIREN`
  - 허리 IMU: `python3 -m agent.ble_imu_link --name N33-1279`
  - 카메라·낙상 감지: `python3 -m vision.detector --model models/yolo11n-pose_fp16.engine --source csi --web`
  - MQTT: `python3 -m agent.mqtt_link --team fallcare-1279 --host broker.hivemq.com --test`
- [x] 시연 재시작 스크립트: `scripts/run_demo.sh` (켜져 있는 시연을 끄고, 남은 BLE 연결을 끊고, 새로 켠 뒤 로그를 `~/demo_live.log`에). 옵션은 `agent.main`에 그대로 넘깁니다. 시연 화면을 연 브라우저는 재시작 뒤 새로고침합니다.

## 7. 검증 방법

- [x] 테스트 시나리오: 입력(센서 조건/명령) -> 전문가 모델 결과 -> 기대 함수 호출 -> 기대 동작 (발표 시연 순서)

  | # | 입력 | 전문가 모델·센서 결과 | 기대 함수 호출 (정책 규칙) | 기대 동작 |
  |---|---|---|---|---|
  | 1 | 불을 끄고 걷기 | 어두움, 자세 standing | `set_led(on)` (`night_walk`) | 무드등 켜짐. 다시 밝아지면 코드가 끔 |
  | 2 | 카메라 앞에서 넘어짐 | fell=true → lying 3초 | `notify(fall_check)`, `set_led(on)`, `sound_buzzer(short)` (`fall_check`) | 3초 뒤 짧은 부저 + 불, 폰 warning |
  | 3 | 누운 채 허리 보드를 두 번 세게 흔듦 | IMU ack=true | `notify(fall_acked)`, `set_led(on)`, `sound_buzzer(off)` (`fall_acked`) | 부저 꺼짐, 보호자에게 "괜찮다고 응답" |
  | 4 | 카메라 밖에서 넘어지고 10초 무응답 | IMU 충격+누움, people 0, lying 10초 | `notify(fall_unresponsive)`, `set_led(blink_fast)`, `sound_buzzer(siren)` (`fall_unresponsive`) | 사이렌 + 빠른 깜빡임 + 폰 emergency |
  | 5 | 보호자 폰 "경보 꺼줘", "지금 어때?" | 명령 | `notify(alarm_cleared)`, `set_led(off)`, `sound_buzzer(off)` / `get_scene` | 전부 꺼짐 / 상태 답 |

  - 1~4는 Wi-Fi를 끈 상태(R1 네트워크 차단)에서, 5는 MQTT 때문에 Wi-Fi를 다시 연결합니다. 폰에서 "경보 꺼줘"는 로컬 mosquitto(계정 있음)일 때만 받습니다. 공개 브로커에서는 상태 질문만 받습니다.
  - 장비 없이 같은 흐름 확인: `python3 -m pytest -q` (`tests/test_agent.py`의 실행 모드 루프 테스트가 넘어짐 → 사이렌 → 원격 해제를 가짜 장치로 돌립니다)
- [x] 튜닝 전후 비교, FP32/FP16/INT8 정밀도별 추론 지연시간 측정 스크립트 실행법과 기대 결과 (조각 5·11·14, 값은 `docs/results.md`)
  - pose 정밀도별 측정: `python3 -m vision.bench_pose models/yolo11n-pose_{fp32,fp16,int8}.engine --frames <영상> --clips "clips/*.mp4"` (`docs/camera-setup.md` §6). 12/11 결과는 `docs/results.md`: 합계 FP32 26.0 / FP16 14.4 / INT8 18.7 ms, 마지막 자세 24/24, 넘어짐 판정은 문턱값 조정 전(FP16 넘어짐 3/6, 천천히 눕기 3/6)
  - 튜닝 전후 함수 호출 정확도: `python3 -m llm.fc_eval` → Qwen3 0.6B 26.4% → 93.1%, FunctionGemma 27.8% → 62.5% (Colab, `docs/results.md`)
  - Jetson GGUF 정확도·토큰/초 (§5 LLM 서버 3번): 12/12 결과 Qwen3 0.6B **Q8_0 90.3%, 56.5 토큰/초 (시연 사용)**, Q4_K_M 79.2%, 63.4 토큰/초
  - 낙상 규칙 채점: `python3 -m vision.detector --eval "dataset/falls/*.csv"` (§5)
  - 전체 루프 지연(조각 14): `sudo nvpmodel -m 0 && sudo jetson_clocks`, `scripts/start_server.sh` 뒤 `python3 scripts/measure_loop.py` → 규칙별 "시작 → 부저 ACK"·LLM·Serial 평균/p95, BLE 간격·손실, RAM·전력(tegrastats), Wi-Fi 상태. 넘어짐 → 확인 부저 = 카메라 감지(`bench_pose`) + 정책 대기 3초 + fall_check 처리 시간. 12/12 결과(`--fake-arduino`, Serial 제외): fall_check 처리 1340.6 ms, RAM 2,513 MB, 전력 15.5 W

## 8. 팀원 및 역할

- [ ] 팀원별 담당 역할과 기여도 (조각 16에서 작성, 기여도 %는 팀 합의 후)

  | 담당 | 이름 | 맡은 조각 | 기여도 |
  |---|---|---|---|
  | A Arduino·BLE | (기입) | 2, 3 | |
  | B 카메라·pose | 정태경 | 4, 5, 6 (PR #33, #42), 시연 연습 수정(흔들기 응답, 무드등 끄기) | |
  | C LLM | (기입) | 8, 9, 10, 11 | |
  | D 통합·문서 | (기입) | 7, 12, 13, 14, 15 | |
