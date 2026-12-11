# AI 도구 활용 내역

작성 규칙 (과제 안내문)

- 보고서에 별도 절, 발표자료에 별도 슬라이드를 두고 아래 표 형식으로 작성합니다.
- 사용한 프롬프트 예시와 AI 결과물을 어떻게 검증·수정했는지 1건 이상 제시합니다.

| 단계 | 사용 도구 | 활용 방식 | 검증·수정 내용 |
|---|---|---|---|
| 조각 1 도구 스키마·경보 규칙 설계 | Claude Code (Claude Opus 5.5) | 설계 초안, 검사 스크립트·테스트 작성, 별도 검토 에이전트가 설계 반박 | 반박 10건 중 9건 반영(이벤트 시점 스냅샷, 경보 고정, 숫자 비교를 단계 필드로, 호출 순서 notify 먼저 등), check_policy·pytest로 확인 |
| 조각 9 LLM 학습·평가 데이터 | Claude Code (Claude Opus 5.5) | 학습 데이터 생성기·검사기 작성, 평가셋 60문항 초안 작성, 별도 검토 에이전트가 2바퀴 검토 | 검토로 시스템 프롬프트의 규칙 누락(fall_wait) 발견·수정, 평가 문장과 비슷한 학습 문장(유사도 0.8 이상) 34개 제외 추가. **평가셋 팀 검수 전** (dataset/llm/README.md 체크리스트) |
| 조각 10 함수 호출 평가 스크립트 | Claude Code (Claude Opus 5.5) | llama-server에 평가셋을 보내 채점하는 llm/fc_eval.py와 가짜 서버 테스트 작성 | 가짜 서버(정답만 내는 서버, 호출 안 하는 서버, 500·타임아웃·무한 호출 서버)로 pytest 확인. **실제 모델 평가는 아직 안 함** |
| 주제 변경(낙상 돌봄) 계획·문서 갱신 | Claude Code (Claude Opus 5.5) | 팀원 계획(PR #19)을 바탕으로 README·매핑표·정책 문서 안내 갱신 | check_policy·pytest로 문서 변경이 정책 검사를 깨지 않는지 확인 |
| 조각 1·8·9 낙상 돌봄 주제로 교체 | Claude Code (Claude Sonnet 5.5) | 정책·스키마·장면 검사, 학습 데이터 생성기, 평가셋 72문항, 테스트, 문서를 새 주제로 수정 | check_policy·check_dataset·pytest로 확인. **평가셋 팀 검수 전** |
| 조각 10 Colab 파인튜닝 노트북 | Claude Code (Claude Sonnet 5.5) | 강의 노트북을 바탕으로 llm/finetune.py, notebooks/finetune_colab.ipynb, scripts/pack_colab.sh 작성, 낙상이 아닌 보고에 붙던 웨어러블 문장 수정 후 train.jsonl 재생성 | pytest(가짜 토크나이저·모델)·ruff·mypy로 확인. **Colab 실행과 실제 모델 학습·채점·GGUF 변환은 미검증** |
| 조각 3 BLE 허리 IMU 판정 | Claude Code (Claude Opus 5.5) | `agent/ble_imu_link.py` 판정 로직(충격·누움·ack·연결)과 가짜 패킷 테스트 15개 작성 | 선 자세에서 보드가 세워져 있어 roll/pitch 대신 "기준 자세와의 각도"로 바꿈, 넘어지는 회전이 ack로 잡히지 않게 충격 후 2초 무시, 수신율 계산의 1초 창 경계 오류를 테스트로 발견·수정. **문턱값은 실측 전** |
| 조각 2 Arduino 펌웨어·Serial 드라이버 | Claude Code (Claude Opus 5.5) | 강의 led_serial 프로토콜을 확장한 `home.ino`(LED·Low 트리거 부저·조도·소리), `serial_link.py`의 Arduino·FakeArduino, 테스트 작성 | 가짜 장치 pytest로 확인. **펌웨어 컴파일·실물 동작은 키트 수령 후** |
| 조각 12 에이전트 루프·실행 전 검사 | Claude Code (Claude Opus 5.5) | `agent/main.py`(latch·재확인·정책 대체 실행), `agent/validate.py`, 가짜 LLM 테스트 작성. 튜닝 결과 json에서 Qwen 오답 5개를 찾아 막을 대상을 정함 | 가짜 LLM·가짜 Arduino pytest, LLM 서버 없이 장면 재생으로 정책 대체 동작 확인. **실제 GGUF·Jetson 연동 전** |
| 조각 12 시연 실행 모드·웹 화면 | Claude Code (Claude Opus 5.5) | `agent/main.py --live`(카메라·허리 IMU·Arduino·MQTT·키보드를 한 루프로), `agent/web.py` 시연 화면(표준 라이브러리 http.server), 테스트 3개 | 가짜 장치로 실시간 낙상 시나리오를 띄워 브라우저에서 위급 표시·경보 해제 버튼까지 확인. **실물 장치로는 확인 전** |
| 조각 11 LLM 서버 스크립트·설치 안내 | Claude Code (Claude Opus 5.5) | 강의 Lab.3 start_server.sh를 바탕으로 튜닝 GGUF용 `scripts/start_server.sh`와 README 5절(설치·모델 전송·서버·GGUF 채점) 작성 | 문법 검사와 오류 경로(모델 파일 없음, 잘못된 인자)만 확인. **Jetson·Docker 실행 전** |
| 조각 7 센서 결합 | Claude Code (Claude Opus 5.5) | `agent/scene.py`(카메라·허리 IMU·Arduino → 장면, alarm-policy §7 전이)와 테스트 8개 작성 | 모든 출력 장면을 valid_scene으로 검사, 확인 단계 전 흔들기가 ack로 잡히지 않는 것을 실제 ImuState로 확인. **카메라 입력(조각 6)은 PLAN 모양대로 가정, 실물 측정 전** |
| 조각 13 MQTT 보호자 링크 | Claude Code (Claude Opus 5.5) | 12주차 Lab2 방식으로 `agent/mqtt_link.py`(alert·ask·reply·status LWT, 사용자 인증)와 가짜 클라이언트 테스트 5개 작성 | 브로커가 끊겨도 예외가 현장 루프로 올라가지 않는 것과 paho 스레드의 질문을 큐로 넘기는 것을 테스트로 확인. **실제 브로커·폰 수신은 확인 전** |
| 조각 14 전체 루프 측정 스크립트 | Claude Code (Claude Opus 5.5) | `scripts/measure_loop.py`(실제 Agent로 규칙별 이벤트 처리 시간, Serial 왕복, 규칙 계산, BLE 간격·손실, tegrastats, Wi-Fi 상태)와 테스트 3개 | 정책대로 답하는 가짜 LLM과 꺼진 LLM으로 정상 경로·정책 대체 경로를 구분해 세는지 확인. **Jetson 측정 전** |
| 조각 4·5·6 카메라·pose·낙상 감지 | Claude Code (Claude Opus 5.5) | 강의 카메라·YOLO 실습과 정밀도 실습(build_engine·eval_engine)을 바탕으로 `vision/` 모듈 5개, 엔진 빌드·카메라 점검 스크립트, 합성 관절 좌표 테스트 작성 | 같은 ONNX로 ultralytics 출력과 대조해 화면 밖 관절 좌표를 자르지 않던 차이 발견·수정. 천천히 눕기가 넘어짐으로 판정되는 오류(기준 키를 누운 박스로 덮어씀)를 테스트로 발견·수정. **Jetson·TensorRT 실행과 실측 문턱값은 미검증** |
| #30·#31·#32 리뷰 지적 수정 (안전) | Claude Code (Claude Opus 5.5) | 안부 질문으로 경보 해제 차단, 명령이 중간에 멈추면 남은 호출 실행·부저가 꺼진 뒤 latch 해제, 사이렌 중 재낙상 재알림, 재확인 시계 초기화, 확인 요청 tick의 예전 흔들기 무시, 인증 없는 MQTT는 상태 질문만, MQTT 접속 이름·거절 처리, `--say` 크래시 수정과 테스트 25개 작성 | 새 테스트가 고치기 전 코드에서 18개 실패하고 고친 뒤 통과하는 것을 확인, 평가셋·train의 해제 문장 151개는 그대로 해제되고 상태 질문은 해제되지 않음을 확인. **실물 장치·실제 브로커에서는 미확인** |
| 조각 5·6 Jetson 실측 (12/11) | Claude Code (Claude Opus 5.5) | 녹화 웹 화면(`scripts/record_clips.py`)·영상 자르기(`cut_clips.py`)·캘리브레이션 사진 추출(`calib_from_clips.py`) 작성, Jetson에서 엔진 3종 빌드·`bench_pose` 실행, 긴 녹화를 1초 간격 사진으로 보고 동작 구간을 정해 자름, cuda-bindings 13 충돌 원인 찾기 | 2초 녹화로 저장 FPS가 실제 프레임 속도와 다른 문제(재생 시간 2배)를 찾아 실제 FPS로 다시 쓰게 고침, 스크립트 3개를 Jetson 임시 폴더에서 다시 실행해 확인, 자른 구간은 사람이 영상과 대조. **fell 문턱값 조정은 전** |
| 시연 연습 수정·README (12/11) | Claude Code (Claude Opus 5.5) | 시연 로그·실시간 상태(`/state`)로 흔들어도 부저가 안 꺼지는 원인(흔들기를 새 충격·일어남으로 읽음)과 밝아도 무드등이 켜져 있는 원인(끄는 규칙 없음, 어두움 기준 300이 장소와 안 맞음)을 찾아 `agent/ble_imu_link.py`·`agent/main.py` 수정, `--dark-below`, `scripts/run_demo.sh`, README 빈칸 작성 | 고치기 전 코드에서 실패하는 회귀 테스트 4개 추가 후 통과 확인, Jetson에서 조도 센서를 가린 값(28)·밝은 값(115)을 실측해 기준 60을 정함, 무드등이 꺼지는 것을 시연 화면 상태로 확인. **흔들기 수정은 Jetson 반영 뒤 실제로 흔들어 부저가 꺼지는 것을 확인했지만 run_demo.sh는 Jetson에서 실행해 보지 못함** |
| 조각 11·14 Jetson LLM 실측 (12/12) | Claude Code (Claude Opus 5.5) | USB 연결이 몇 초마다 끊기는 상황에서 SSH 한 번으로 측정 전체를 백그라운드로 돌리는 스크립트 작성, GGUF Q8_0·Q4_K_M 채점과 `measure_loop.py` 결과 정리, 틀린 문항을 평가셋과 대조해 `docs/results.md`에 기록 | 수치는 Jetson 원본 결과 파일(`docs/llm_eval_jetson_*.json`, `docs/loop_jetson.json`)에서 그대로 옮김, '실행 전 검증이 막는다'는 서술은 `is_clear_text`·`match_rule` 코드와 직접 실행으로 확인. **Serial 포함 루프, pose+LLM 동시 메모리·전력은 미측정** |
| | | | |
