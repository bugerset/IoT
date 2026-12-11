# 카메라·pose 설정 (조각 4·5·6)

Jetson Orin Nano(JetPack 6, L4T R36.x, CUDA 12.6, TensorRT 10.3 기준)에서 CSI 카메라, pose TensorRT 엔진, 낙상 감지기를 실행하는 순서입니다. 명령은 저장소 맨 위 폴더에서 실행합니다.

## 1. Python 환경

TensorRT와 GStreamer가 포함된 OpenCV는 JetPack 시스템 패키지입니다. 가상환경을 만들 때 `--system-site-packages`를 지정해야 두 패키지가 보입니다.

```bash
python3 -m venv --system-site-packages ~/venvs/iot
source ~/venvs/iot/bin/activate
pip install -r requirements.txt
pip install "cuda-python>=12.6,<12.7"     # TensorRT 엔진의 GPU 메모리 관리 (torch 불필요)
pip install ultralytics flask             # ONNX 내보내기와 감지 화면
pip install "numpy>=1.24,<2" "onnx>=1.12,<1.18" "ml_dtypes<0.5" "onnxruntime<1.20" onnxslim
pip install --no-deps "cuda-bindings>=12.9,<13"   # ultralytics가 받는 torch가 cuda-bindings 13(CUDA 13)을 깔면 JetPack 6.2(CUDA 12.6)에서 cudaErrorInsufficientDriver
                                          # ultralytics가 받는 최신 onnx는 numpy 2를 끌어와 시스템 OpenCV가 깨짐 (Jetson 12/11 확인)
```

### cuda-bindings 13 충돌 (12/11 실측)

venv에 CUDA 13용 torch(`torch 2.x+cu130`)를 깔면 `cuda-bindings 13.x`가 함께 들어와 `cuda-python 12.6`의 `cuda` 패키지를 덮어씁니다. 그러면 엔진 실행·INT8 캘리브레이션이 `cudaErrorInsufficientDriver`(35)로 실패합니다(CUDA 12.6 드라이버). pip에는 `cuda-bindings 12.6`이 없으므로, 같이 쓰는 venv를 건드리지 않고 `cuda-python 12.6`만 따로 설치해 앞에 둡니다.

```bash
~/venvs/iot/bin/python3 -m pip install --no-deps --target ~/pylib_cu126 "cuda-python==12.6.2.post1"
export PYTHONPATH=~/pylib_cu126:.          # 엔진 빌드·실행·측정 전에
python3 -c "from vision.pose import DeviceMemory; DeviceMemory(); print('ok')"
```

### OpenCV 충돌

`pip install ultralytics`는 GStreamer 없이 빌드된 `opencv-python`을 함께 설치하며, 이 패키지가 시스템 OpenCV를 가립니다. 이 상태에서는 CSI 카메라가 열리지 않습니다.

```bash
python3 -m vision.camera --info           # GStreamer: NO 이면 아래 실행
pip uninstall -y opencv-python opencv-python-headless
python3 -m vision.camera --info           # cv2 경로가 /usr/lib/python3/dist-packages 이고 GStreamer: YES
```

### PyTorch

Jetson에서 `pip install torch`로 받은 패키지는 CPU 전용인 경우가 많습니다(강의 YOLO 실습 §11). 이 저장소의 TensorRT 실행(`vision/pose.py`의 `TrtPose`)과 INT8 캘리브레이션(`vision/build_engine.py`)은 torch 없이 `cuda-python`으로 GPU 메모리를 다루므로, torch는 ONNX 내보내기에만 사용합니다.

## 2. CSI 카메라 확인

```bash
scripts/check_camera.sh                  # Jetson·TensorRT 버전, 카메라 장치, OpenCV, 5초 FPS
```

- 목표: 1280×720에서 실제 FPS 25 이상
- `nvarguscamerasrc` 오류가 출력되면 `sudo /opt/nvidia/jetson-io/jetson-io.py`에서 CSI 카메라(IMX219 등)를 선택하고 재부팅합니다.
- 화면이 뒤집혀 출력되면 `--flip 2`(180°)를 지정합니다.
- CSI가 끝내 동작하지 않으면 USB 카메라로 진행합니다: `--source usb`

## 3. TensorRT 엔진 (FP32 / FP16 / INT8)

```bash
sudo nvpmodel -m 0 && sudo jetson_clocks  # 측정 전 전력 모드·클럭 고정
scripts/build_engines.sh                 # models/yolo11n-pose_{fp32,fp16,int8}.engine
```

- ONNX가 없으면 `yolo export`로 먼저 생성합니다(CPU torch로 충분).
- INT8 캘리브레이션 프레임(`calib_frames/`)이 없으면 CSI로 300장을 0.3초 간격으로 촬영합니다. 촬영하는 동안 시연 장소를 비추고, 사람이 서기·앉기·눕기를 섞어 움직여야 실제 입력과 activation 범위가 비슷해집니다.
- 엔진은 빌드한 TensorRT 버전에서만 실행됩니다. 엔진·ONNX·캘리브레이션 사진은 저장소에 올리지 않습니다(`.gitignore`).

## 4. 낙상 감지기 실행

```bash
python3 -m vision.detector --model models/yolo11n-pose_fp16.engine --source csi --web
```

- 0.5초마다 `{"people", "posture", "fell", "conf", "lying_s"}`와 구간별 지연(ms)이 출력됩니다.
- `--web`: 같은 네트워크에서 `http://<Jetson IP>:5000`(USB 연결이면 `http://192.168.55.1:5000`)에 관절·자세 화면이 출력됩니다.

## 5. 검증 데이터 녹화와 채점 (조각 6)

원본 영상은 저장소에 올리지 않고 관절 좌표 CSV만 올립니다. 파일 이름 앞부분이 정답 동작입니다.

| 앞부분 | 동작 | 정답 |
|---|---|---|
| `fall_` | 매트 위에서 넘어짐 | 넘어짐 판정 true, 마지막 자세 lying |
| `lie_` | 천천히 눕기 | 넘어짐 판정 false, 마지막 자세 lying |
| `sit_` | 의자에 앉기 | 넘어짐 판정 false, 마지막 자세 sitting |
| `stand_` | 서기·걷기 | 넘어짐 판정 false, 마지막 자세 standing |

### 영상으로 먼저 녹화 (12/11 실측 방법)

카메라를 반납하기 전에 원본 영상을 먼저 남기고, 관절 좌표 CSV·정밀도별 정확도는 나중에 영상에서 뽑습니다(`--source`에 영상 파일을 주면 같은 규칙이 영상 FPS 기준 시각으로 돕니다).

```bash
/usr/bin/python3 scripts/record_clips.py                     # http://<jetson>:5001 미리보기·녹화 (노트북에서는 ssh -N -L 5001:localhost:5001)
python3 scripts/cut_clips.py clips/takes/take_02.mp4 fall_02:0:10.5 lie_02:13:25.5   # 표시 없이 찍은 긴 녹화 자르기
```

- 동작마다: 2~3초 서 있기 → 동작 → 끝 자세로 5초 이상 가만히 → (일어나는 장면은 자름). `fell`은 누운 시점 직전 `FALL_LOOKBACK_S`(3초) 안의 낙차를 보므로 앞의 서 있는 시간이 필요합니다.
- 12/11에는 긴 녹화 6개에서 동작별 6개씩 24개를 잘랐습니다. 자른 구간은 `dataset/falls/clips_log.csv`.
- USB 웹캠(Logitech C270)은 밝기에 따라 20~30 fps로 바뀌므로, `record_clips.py`는 실제로 받은 프레임 수/시간으로 FPS를 다시 써서 저장합니다.

### 카메라에서 바로 관절 좌표 녹화

```bash
python3 -m vision.detector --model models/yolo11n-pose_fp16.engine --source csi --record dataset/falls/fall_01.csv
python3 -m vision.detector --eval "dataset/falls/*.csv"       # 동작별 맞힌 수 (모델 없이 규칙만)
python3 -m vision.detector --replay dataset/falls/fall_01.csv # 프레임별 상태 (문턱값 조정용)
```

문턱값은 `vision/detector.py` 상단 상수입니다. 값을 바꾼 뒤 `--eval`을 다시 실행해 동작별 맞힌 수를 비교합니다.

## 6. 정밀도별 측정 (조각 5 결과표)

```bash
python3 -m vision.bench_pose models/yolo11n-pose_fp32.engine models/yolo11n-pose_fp16.engine \
    models/yolo11n-pose_int8.engine --frames clips/stand_01.mp4 --clips "clips/*.mp4"
```

- 구간별(전처리, 모델, 후처리) 평균·p95 지연, FPS, 메모리(MemAvailable 차이), 동작별 맞힌 수가 Markdown 표로 출력되고 `results_pose.json`에 저장됩니다.
- INT8 캘리브레이션 사진은 카메라로 새로 찍지 않고 녹화 영상에서 뽑을 수 있습니다: `python3 scripts/calib_from_clips.py "clips/takes/*.mp4" calib_frames` (12/11 실측은 이 방법, 300장). `calib_frames/`가 차 있으면 `build_engines.sh`는 촬영을 건너뜁니다.
- 12/11 Jetson 결과는 [results.md](results.md#전문가-모델-pose-정밀도별-측정-1211-jetson)와 `docs/pose_bench_jetson.json`.
- 정확도용 `clips/*.mp4`는 시연 장소에서 같은 이름 규칙(`fall_01.mp4` 등)으로 촬영한 영상입니다. 영상은 로컬에만 두고, 같은 동작의 관절 좌표 CSV를 `dataset/falls/`에 올립니다.
