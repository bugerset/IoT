# 강좌 내용 활용 매핑표

| 강좌 주제 | 적용 위치(파일·조각) | 적용 이유 | 상태 |
|---|---|---|---|
| Serial 통신 (Lab.1) | 조각 2: `firmware/home/home.ino`, `agent/serial_link.py` | Jetson과 Arduino가 LED·부저 명령과 조도·소리 값을 주고받고, 조도는 이동평균·hysteresis, 소리는 READ 사이 래치로 걸러 냄 | 진행 중 (가짜 장치 테스트 `tests/test_serial_link.py`, 실물·컴파일 전) |
| BLE (15주차) | 조각 3: `agent/ble_imu_link.py`, `tests/test_ble_imu_link.py` | 카메라를 달 수 없는 화장실·침실을 메우기 위해 허리 IMU 값(Notify, 20 byte, 20 Hz)을 받아 충격·누움·흔들어 응답(ack)·연결 상태를 판정. 판정 방식은 15주차 Part D hysteresis와 과제 3 흔들림 감지를 씀 | 진행 중 (판정 코드·가짜 패킷 테스트, 문턱값 실측 전) |
| MQTT (Lab.2) | 조각 13: `agent/mqtt_link.py` | `notify()` 알림을 휴대폰으로 보내고 원격 명령("경보 꺼줘")을 받음. LWT로 Jetson 연결 상태를 알리고, 브로커가 끊겨도 현장 경보는 계속 | 진행 중 (가짜 클라이언트 테스트 `tests/test_mqtt_link.py`, 폰 수신 확인 전) |
| Function Calling I | `tools/schema.json` (조각 1), 조각 12: `agent/main.py` | LLM에 줄 도구 4개를 정의하고 llama-server 함수 호출과 연동 | 진행 중 (조각 1: 낙상 돌봄 스키마·규칙 반영. 조각 12: 루프·실행 전 검사, 가짜 LLM 테스트 `tests/test_agent.py`, 실제 GGUF 연동 전) |
| Function Calling II · Fine-tuning | 조각 8: `llm/make_train_data.py`, 조각 9: `llm/fc_eval.py`, 조각 10: `llm/finetune.py`, `notebooks/finetune_colab.ipynb`, 조각 11: `scripts/start_server.sh` | 팀 데이터셋으로 Qwen3 0.6B(LoRA)와 FunctionGemma 270M(전체 학습)을 튜닝하고 GGUF로 변환해 Jetson에서 재채점 | 진행 중 (조각 8: 낙상 돌봄 데이터 재생성, 평가셋 팀 검수 전. 조각 9: 채점 코드 있음, 실제 모델 평가 전. 조각 10: 노트북 작성, Colab 실행 전) |
| AIoT 하드웨어·성능 지표 | 조각 11·14: `docs/results.md`, `scripts/measure_loop.py` | 정확도·지연·메모리·전력을 재서 시연 모델과 정밀도를 고름 | 계획 |
| AI 추론 최적화 | 조각 5·14: `vision/bench_pose.py`, `docs/results.md` | 구간별 지연 결과를 연산·메모리 병목 관점으로 해석 | 진행 중 (조각 5: 전처리·모델·후처리 구간별 측정 코드 작성, Jetson 측정 전) |
| 모델 경량화 · PTQ/QAT | 조각 5·6: `scripts/build_engines.sh` | yolo11n-pose를 INT8로 양자화하고 낙상 검출 정확도 변화를 확인 (PTQ만, QAT는 하지 않음). 캘리브레이션은 시연 장소에서 CSI로 촬영한 프레임 300장 (`vision/build_engine.py`) | 진행 중 (코드 작성, Jetson 빌드 전) |
| ONNX · TensorRT | 조각 5: `scripts/build_engines.sh` | pose 모델을 ONNX로 내보내고 TensorRT 엔진을 빌드. 강의 `build_engine.py`처럼 세 정밀도를 같은 함수로 만들고, 엔진 실행 코드(`vision/pose.py` `TrtPose`)를 직접 둠 | 진행 중 (후처리는 PC에서 ONNX로 ultralytics 결과와 대조 완료, Jetson 빌드 전) |
| Jetson 추론 시간 측정 | 조각 5: `vision/bench_pose.py` | 전력 모드·클럭을 고정하고 FP32/FP16/INT8별 지연시간·메모리·낙상 검출 정확도를 비교 | 진행 중 (측정 코드 작성, Jetson 측정 전) |
| 분산·연합학습 | - | 적용 안 함: 선택 항목이고, 학습 데이터가 팀이 만든 LLM 데이터뿐이고 한 곳에 모여 있어 나눠 학습할 이유가 없음 | 적용 안 함 |
| Edge AI 보안 · 적대적 공격 | 조각 3: `agent/ble_imu_link.py`, 조각 13: `agent/mqtt_link.py` | BLE는 보드의 고정 주소로만 연결하고(페어링·암호화는 한계), MQTT 브로커 사용자 인증을 설정. 입력 교란 강건성 점검은 계획에 없음 | 계획 |
