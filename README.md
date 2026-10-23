# Edge AI Toolkit (CIFAR-100, Jetson)

모델은 각자 만들고, **KD / pruning / 양자화 / ONNX 변환 / TensorRT 빌드 / 평가·측정**은 이 도구를 같이 쓴다.
접근법과 일정은 `how.md`, 실험 기록 표는 `results.md`. 모든 코드에는 한국어 주석이 달려 있다. 각 파일 맨 위 주석에 그 파일의 역할과 실행 예가 있다.

## 설치

```bash
pip install -r requirements.txt
```

`torch 2.2.x`는 NumPy 2와 충돌한다. 그 버전을 쓴다면 `numpy<2`로 맞춘다.

## 폴더 구조

```
main.py            학습 (AugMix, 노이즈/블러/밝기 augmentation, KD)
prune.py           pruning (구조적 / 비구조적) + fine-tune
export_onnx.py     ONNX 변환 + PyTorch 와 결과 비교
quantize.py        INT8 양자화 (PTQ) + fp32 / int8 비교
build_engine.py    TensorRT 엔진 빌드 (trtexec 래퍼, Jetson 에서 실행)
eval.py            정확도 평가 (clean + 변형)
bench.py           속도 측정 (mean / p50 / p95, img/s)
predict.py         이미지 폴더 -> pred.csv  (시연용 한 줄 실행)
data/              데이터셋, 변형(corruption), AugMix, 가짜 비공개 셋 생성
models/            내장 모델 (resnet18, mobilenetv2, wrn28_10)
train/             한 epoch 학습 함수와 손실 (JSD, KD)
utils/             시드, 장치, 모델 불러오기(load_model), 평가 함수, main.py 옵션(parser), ONNX 추론 래퍼(ort_model)
requirements.txt   패키지 목록
how.md, results.md 접근법 메모 / 실험 기록 표
context.md         수업 일정과 과제 설명 메모

(datasets/ 는 내려받은 CIFAR-100, checkpoints/ 는 학습 후 생기며 둘 다 git 에서 제외된다)
```

## 모델 계약 (내 모델을 도구에 연결하는 법)

1. `factory(num_classes = 100)`를 가진 파이썬 파일을 만든다. `nn.Module`을 반환하면 된다.

   ```python
   # team_models/my_model.py
   def build(num_classes = 100):
       return MyNet(num_classes)
   ```

2. 입력은 **[0, 1] 범위 float RGB, NCHW `(B, 3, 32, 32)`**, 출력은 logits `(B, 100)`.
3. 모델이 mean/std 정규화된 입력을 가정하고 **모델 안에 정규화가 없다면** `--normalize`를 붙인다. CIFAR-100 mean/std 정규화를 모델 앞에 붙여 준다. 이렇게 하면 ONNX / TensorRT 입력도 [0, 1] 그대로라서 배포 때 정규화 불일치가 생기지 않는다.
   - `--normalize`는 `.pt`를 읽는 도구에 쓴다: `main.py`, `prune.py`, `export_onnx.py`, `eval.py`, `bench.py`, `predict.py`. KD의 teacher는 따로 `--teacher-normalize`를 쓴다.
   - ONNX로 내보내면 정규화가 모델 안에 포함되므로 `quantize.py`, `build_engine.py`, `.onnx` 입력에는 붙이지 않는다.
   - 내장 모델(`resnet18` 등)은 이미 정규화가 들어 있으니 붙이지 않는다 (두 번 정규화된다).
4. `--model`은 아래 중 하나를 받는다.
   - 내장 이름: `resnet18`, `mobilenetv2`, `wrn28_10`
   - 파일: `team_models/my_model.py:build`
   - 모듈: `package.module:build`
5. 가중치 파일은 **모델의 `state_dict`** 이다. (`{"state_dict": ...}`, `{"model_state_dict": ...}`, `module.` 접두사도 처리한다.) `--normalize`를 써도 체크포인트는 정규화 래퍼 없이 저장한다.
6. 가중치를 넘기는 옵션 이름은 도구마다 다르다. `export_onnx.py` / `eval.py` / `prune.py`는 `--ckpt`, `bench.py` / `predict.py`는 `--weights`이다.

팀원 모델 파일을 둘 때 주의할 점:
- **프로젝트 최상위 폴더가 아니라 별도 폴더**(예: `team_models/`)에 둔다.
- 그 파일이 가져다 쓰는 모듈 이름이 이 프로젝트의 폴더 이름(`utils`, `models`, `data`, `train`)과 겹치면 안 된다.
- 모델 파일이 옆 파일을 import 해도 된다. 외부 모델 2개(예: student와 teacher)를 같이 불러도 서로의 파일이 섞이지 않는다.

## 파이프라인 예시

```bash
# 1. 학습 (AugMix, 노이즈/블러/밝기 augmentation 선택)
python main.py --model team_models/my_model.py:build --normalize --name my --augmix --noise-aug 0.5

# 2. KD: 큰 teacher -> 작은 student
python main.py --model team_models/student.py:build --normalize --name student \
    --teacher team_models/teacher.py:build --teacher-normalize --teacher-ckpt checkpoints/teacher/last.pt \
    --kd-alpha 0.9 --kd-temp 4

# 3. Pruning (구조적: 채널을 실제로 줄임 / 비구조적: 보고서 비교용)
python prune.py --model team_models/my_model.py:build --normalize --ckpt checkpoints/my/last.pt \
    --method structured --ratio 0.3 --epoch 20 --kd --out checkpoints/pruned.pt

# 4. ONNX 변환 (+ PyTorch 와 top-1 일치율 확인)
python export_onnx.py --model team_models/my_model.py:build --normalize --ckpt checkpoints/pruned.pt --out model.onnx

# 5. INT8 양자화 (+ fp32 / int8 정확도 비교표)
python quantize.py --onnx model.onnx --out model_int8.onnx

# 6. 평가, 속도 측정
python eval.py --onnx model_int8.onnx --synthetic
python bench.py --weights model_int8.onnx --batch-size 64

# 7. Jetson 에서 TensorRT 엔진 빌드
python build_engine.py --onnx model_int8.onnx --precision int8 --engine model_int8.engine

# 8. 시연 리허설: 가짜 비공개 셋을 만들어 처음부터 끝까지 시간 재기
python -m data.make_fake_private --out ./fake_private --n 1000
time python predict.py --data ./fake_private/images --weights model_int8.onnx --labels ./fake_private/labels.csv
```

pruning한 체크포인트는 이후 단계에서도 **같은 `--model`, `--normalize`** 와 함께 넘겨야 한다. 구조가 바뀐 모델을 원래 구조로 되살릴 때 그 값이 필요하다.

## 도구

| 파일 | 하는 일 |
|---|---|
| `main.py` | 학습. AugMix + JSD, 노이즈/블러/밝기 augmentation, KD(`--teacher`) |
| `prune.py` | 구조적 pruning(torch-pruning, 채널 수는 `--round-to`의 배수로 유지) / 비구조적 pruning. fine-tune(`--epoch`), 원본을 teacher로 쓰는 KD(`--kd`). 전후 params, MACs, 정확도 출력 |
| `export_onnx.py` | ONNX 변환, dynamic / static 배치, PyTorch vs ONNX Runtime 출력 비교 |
| `quantize.py` | ONNX Runtime static INT8. 기본 QDQ 형식. calibration에 변형 이미지를 섞음(`--calib-corrupt-ratio`). `minmax` / `percentile` |
| `build_engine.py` | `trtexec` 래퍼 (fp32 / fp16 / int8, dynamic / static 배치, `--dry-run`) |
| `eval.py` | clean + CIFAR-100-C(`--download-c`) 또는 자체 변형(`--synthetic`) 평가. `--onnx`로 ONNX 평가 |
| `bench.py` | warm-up 후 mean / p50 / p95 ms, img/s, params, 파일 크기 |
| `predict.py` | 이미지 폴더 -> `pred.csv`, 진행 로그, `--tta` |
| `data/make_fake_private.py` | 비공개 셋 리허설용 가짜 데이터(변형 이미지 PNG + labels.csv) |

## 주의할 점

- **자체 변형은 CIFAR-100-C와 구현이 다르다.** 강도 수치 일부는 같은 값을 쓰지만 torch로 새로 만들었다. 그래도 `--synthetic` 점수는 학습 augmentation과 같은 함수를 쓰면 낙관적이다. 강건성은 실제 CIFAR-100-C(`eval.py --download-c`, 2.9GB)로 본다. `quantize.py`가 출력하는 `corrupted` 열도 자체 변형 평균이라, fp32와 int8을 **서로 비교**하는 용도로만 본다. 다만 int8은 calibration에도 같은 변형을 쓰므로(기본 비율 0.5) int8에 약간 유리하다. 공정한 비교는 `--calib-corrupt-ratio 0`으로도 돌려 본다.
- **TensorRT 엔진은 대회용 Jetson에서 빌드한다.** `build_engine.py`는 이 저장소의 개발 환경(맥)에서 `--dry-run`으로 명령 문자열만 확인했다. Jetson에서 실제로 돌려 본 것은 아니다.
  - INT8은 `quantize.py`가 만든 QDQ ONNX를 `trtexec --int8`로 읽는 방식이다. TensorRT는 zero-point가 0인 대칭 양자화만 받으므로 QDQ에서는 활성값·가중치를 대칭으로 양자화한다(생성된 모델의 zero-point가 전부 0임을 확인했다). 이 경로가 Jetson에서 실제로 되는지는 확인이 필요하다.
  - `--memPoolSize`는 TensorRT 8.4 이상의 `trtexec`에만 있다. 더 오래된 JetPack이면 `--workspace=<MiB>`를 써야 한다.
- **구조적 pruning만 TensorRT에서 속도 이득이 있다.** 비구조적(희소) pruning은 실험·보고서 비교용이다.
- **고정 배치로 만든 ONNX**(`export_onnx.py --no-dynamic-batch`)를 `quantize.py`에 넣으면 calibration / 평가 배치를 그 크기에 맞추고 이미지 수를 배치의 배수로 내린다.
- **calibration 방식**: ONNX Runtime의 `entropy` 방식은 이 사용 경로에서 구간(bin) 수를 바꿀 수 없어 `minmax`와 똑같은 결과가 나오므로 옵션에서 뺐다.
- **`predict.py`의 Total**은 추론 루프 시간이다. 파이썬 시작, import, 모델 로드 시간은 빠져 있으므로 시연 전체 시간은 `time python predict.py ...`로 따로 잰다.
- **QAT는 포함하지 않았다.** 임의의 모델에 일반적으로 적용하기 어렵고 TensorRT까지 이어지는 경로가 정해지지 않았다.
- 입력 크기 32x32, 클래스 수 100을 전제로 한다.
