# 1인 가구 어르신 낙상 돌봄 에이전트

Jetson Orin Nano 한 대에서 CSI 카메라와 허리 IMU로 어르신의 낙상을 감지하고, 로컬 LLM이 조도·소리와 함께 경보 수준을 판단해 LED·부저·MQTT 보호자 알림을 실행하는 에이전트입니다.

시연 영상: (작성 예정)

## 1. 시스템 구성

- [ ] Jetson 모델 / JetPack 버전: Jetson Orin Nano 8GB / JetPack 6.x 기준 (Ubuntu 22.04, Python 3.10 이상 필요). 정확한 버전은 조각 0에서 작성
- [ ] LLM 오케스트레이터와 전문가 모델(딥러닝) 역할 (조각 15에서 작성)
- [ ] LLM에 제공하는 함수(도구) 목록 (`tools/schema.json`)
  - `get_scene`: 지금 장면(사람 수, 동작, 자세, 누운 단계, 낙상 상태, 밝기, 소리, 허리 센서의 충격·누움·연결, 흔들어 응답)을 읽습니다.
  - `notify`: 휴대폰으로 알림을 보냅니다. 알림 수준과 문장은 사유에 따라 장치가 정합니다.
  - `set_led`: LED 모드를 바꿉니다 (`off`, `on`, `blink_slow`, `blink_fast`).
  - `sound_buzzer`: 부저를 울립니다 (`off`, `short`, `siren`).
- [ ] 센서·액추에이터 목록(CSI 카메라, 허리 IMU(Nano 33 BLE, BLE), 조도·소리 센서, LED, 능동 부저)과 핀 연결표 (조각 2·3에서 작성)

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

## 4. LLM Fine-tuning (Colab)

- [ ] 노트북 경로 및 "Open in Colab" 링크
  - 노트북: `notebooks/finetune_colab.ipynb` (Colab에서 `파일 → 노트 업로드`로 엽니다)
  - "Open in Colab" 링크: 작성 예정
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

- [ ] 의존성 설치 명령 (조각 4·11에서 작성)
- [ ] llama-server 실행 옵션, 모델 파일 배치 위치 (조각 11에서 작성)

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
  7. 끝낼 때 `Ctrl+C` (LED·부저를 끄고 종료)
- [x] 장비 없이 연습: `python3 -m agent.main --live --fake-arduino --imu-name "" --mqtt-host ""` → 키보드나 웹 화면으로 명령을 보내 봅니다.
- [x] 장치별 단독 확인
  - Arduino: `python3 -m agent.serial_link --watch` (조도·소리 값), `python3 -m agent.serial_link BUZZ SIREN`
  - 허리 IMU: `python3 -m agent.ble_imu_link --name N33-1279`
  - 카메라·낙상 감지: `python3 -m vision.detector --model models/yolo11n-pose_fp16.engine --source csi --web`
  - MQTT: `python3 -m agent.mqtt_link --team fallcare-1279 --host broker.hivemq.com --test`

## 7. 검증 방법

- [ ] 테스트 시나리오: 입력(센서 조건/명령) -> 전문가 모델 결과 -> 기대 함수 호출 -> 기대 동작 (조각 12에서 작성)
- [ ] 튜닝 전후 비교, FP32/FP16/INT8 정밀도별 추론 지연시간 측정 스크립트 실행법과 기대 결과 (조각 5·11에서 작성)
  - pose 정밀도별 측정: `python3 -m vision.bench_pose models/yolo11n-pose_{fp32,fp16,int8}.engine --frames <영상> --clips "clips/*.mp4"` (`docs/camera-setup.md` §6). Jetson 측정 전
  - 낙상 규칙 채점: `python3 -m vision.detector --eval "dataset/falls/*.csv"` (§5)

## 8. 팀원 및 역할

- [ ] 팀원별 담당 역할과 기여도 (조각 16에서 작성)
