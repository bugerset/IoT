# Edge AI Toolkit (CIFAR-100, Jetson) - 자세한 설명

> 짧은 사용법은 프로젝트 첫 화면의 [README](../README.md) 에 있다. 이 문서는 전체 설명이다.

모델은 각자 만들고, **KD / pruning / 양자화 / ONNX 변환 / TensorRT 빌드 / 평가·측정**은 이 도구를 같이 쓴다.
접근법과 일정은 `how.md`, 실험 기록 표는 `results.md`. 모든 코드에는 한국어 주석이 달려 있다. 각 파일 맨 위 주석에 그 파일의 역할과 실행 예가 있다.

## 설치

```bash
pip install -r requirements.txt
```

`torch 2.2.x`는 NumPy 2와 충돌한다. 그 버전을 쓴다면 `numpy<2`로 맞춘다.

## 폴더 구조

실행 파일은 **하는 일별로 3개 폴더**에 나눠 두었다. 순서대로 따라가면 파이프라인이 된다.

```
train/             1. 학습, 압축
  main.py            학습 (AugMix, 노이즈/블러/밝기 augmentation, KD)
  prune.py           pruning (구조적 / 비구조적) + fine-tune
  train.py           (라이브러리) 한 epoch 학습 함수와 손실 (JSD, KD)
deploy/            2. 변환, 양자화, 배포
  export_onnx.py     ONNX 변환 + PyTorch 와 결과 비교
  quantize.py        INT8 양자화 (PTQ) + fp32 / int8 비교
  build_engine.py    TensorRT 엔진 빌드 (trtexec 래퍼, Jetson 에서 실행)
evaluate/          3. 평가, 측정, 시연
  eval.py            정확도 평가 (clean + 변형)
  eval_hard.py       어려운 평가 세트 정확도 (종류별 / 변형별)
  bench.py           속도 측정 (mean / p50 / p95, img/s)
  predict.py         이미지 폴더 -> pred.csv  (시연용 한 줄 실행)

data/              (라이브러리) 데이터셋, 변형(corruption), AugMix, 가짜 비공개 셋 / 어려운 평가 세트 생성
models/            (라이브러리) 내장 모델 (resnet18, mobilenetv2, wrn28_10)
utils/             (라이브러리) 시드, 장치, 모델 불러오기(load_model), 평가 함수, train/main.py 옵션(parser), ONNX 추론 래퍼(ort_model)
requirements.txt   패키지 목록
how.md, results.md 접근법 메모 / 실험 기록 표

(datasets/ 는 내려받은 CIFAR-100, checkpoints/ 는 학습 후 생기며 둘 다 git 에서 제외된다)
```

**실행 방법**: 항상 **프로젝트 최상위 폴더에서** `python -m 폴더.파일이름` 으로 실행한다. (`.py` 는 붙이지 않는다)

```bash
python -m train.main                 # 학습
python -m deploy.quantize --help     # 옵션 보기
python -m evaluate.bench             # 속도 측정
```

`python train/main.py` 처럼 파일 경로로 직접 실행하면 `utils`, `data` 같은 폴더를 찾지 못해 에러가 난다.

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
- 그 파일이 가져다 쓰는 모듈 이름이 이 프로젝트의 폴더 이름(`utils`, `models`, `data`, `train`, `deploy`, `evaluate`)과 겹치면 안 된다.
- 모델 파일이 옆 파일을 import 해도 된다. 외부 모델 2개(예: student와 teacher)를 같이 불러도 서로의 파일이 섞이지 않는다.

## 파이프라인 예시

```bash
# 1. 학습 (AugMix, 노이즈/블러/밝기 augmentation 선택)
python -m train.main --model team_models/my_model.py:build --normalize --name my --augmix --noise-aug 0.5

# 2. KD: 큰 teacher -> 작은 student
python -m train.main --model team_models/student.py:build --normalize --name student \
    --teacher team_models/teacher.py:build --teacher-normalize --teacher-ckpt checkpoints/teacher/last.pt \
    --kd-alpha 0.9 --kd-temp 4

# 3. Pruning (구조적: 채널을 실제로 줄임 / 비구조적: 보고서 비교용)
#    train.prune 은 augmentation 이 기본으로 꺼져 있다. 재학습에도 --augmix --noise-aug 를 켜야 강건성이 유지된다
python -m train.prune --model team_models/my_model.py:build --normalize --ckpt checkpoints/my/last.pt \
    --method structured --ratio 0.3 --epoch 20 --kd --augmix --noise-aug 0.5 --out checkpoints/pruned.pt

# 4. ONNX 변환 (+ PyTorch 와 top-1 일치율 확인)
python -m deploy.export_onnx --model team_models/my_model.py:build --normalize --ckpt checkpoints/pruned.pt --out model.onnx

# 5. INT8 양자화 (+ fp32 / int8 정확도 비교표)
python -m deploy.quantize --onnx model.onnx --out model_int8.onnx

# 6. 평가, 속도 측정
python -m evaluate.eval --onnx model_int8.onnx --synthetic
python -m evaluate.bench --weights model_int8.onnx --batch-size 64

# 7. Jetson 에서 TensorRT 엔진 빌드
python -m deploy.build_engine --onnx model_int8.onnx --precision int8 --engine model_int8.engine

# 8. 시연 리허설: 가짜 비공개 셋을 만들어 처음부터 끝까지 시간 재기
python -m data.make_fake_private --out ./fake_private --n 1000
time python -m evaluate.predict --data ./fake_private/images --weights model_int8.onnx --labels ./fake_private/labels.csv
```

pruning한 체크포인트는 이후 단계에서도 **같은 `--model`, `--normalize`** 와 함께 넘겨야 한다. 구조가 바뀐 모델을 원래 구조로 되살릴 때 그 값이 필요하다.

## 실험 가이드 (우리가 실험을 진행하는 방법)

"좋아진 것 같다"가 아니라 **숫자로 비교**하는 것이 목표다. 설명 자료도 평가 대상이라, 실험 근거를 남기는 것이 곧 점수다.
접근법과 일정은 `how.md`, 결과 기록 표는 `results.md`에 있다. 이 절은 그 둘을 실제 명령으로 연결한 실행 안내서다.

### 1. 기본 규칙 (모두 지킨다)

1. **한 번에 하나만 바꾼다.** AugMix를 켜면서 모델도 바꾸면, 뭐 때문에 달라졌는지 알 수 없다.
2. **seed는 845 그대로 둔다.** (기본값이라 따로 적을 필요 없다)
3. **같은 잣대로 잰다.** 정확도는 항상 `evaluate.eval`, 속도는 항상 `evaluate.bench`로 같은 옵션으로 잰다.
4. **실험마다 id를 붙인다.** `e01`, `e02`, ... 순서대로 쓰고, 체크포인트 이름도 `--name e01_resnet18`처럼 id로 시작하게 한다.
5. **돌린 즉시 `results.md`에 한 줄 적는다.** 나중에 몰아서 적으면 어떤 옵션이었는지 잊는다. 메모 칸에 **실행 명령, 커밋 해시(`git rev-parse --short HEAD`)** 를 같이 적는다.
6. **실패한 실험도 지우지 않는다.** "unstructured pruning이 왜 안 빨라졌나" 같은 실패 원인이 설명 자료의 좋은 재료다.

### 2. 역할과 인수인계

| 역할 | 하는 일 | 넘겨주는 것 |
|---|---|---|
| 학습 | 모델 만들기, augmentation, KD 학습 | `checkpoints/<id>/last.pt` + 모델 파일 경로 + 사용한 `--model`, `--normalize` |
| 경량화·배포 | pruning, ONNX, 양자화, Jetson 측정 | `.onnx`, `.engine`, 측정 결과 |
| 평가·문서 | CIFAR-100-C 평가, 리허설, 그래프, 설명 자료 | `results.md`, 그래프 |

체크포인트를 넘길 때는 **어떤 `--model`(그리고 `--normalize` 여부)로 만들었는지 꼭 같이 알려 준다.** pruning한 체크포인트는 같은 값이 없으면 복원되지 않는다.

### 3. 실험 한 건의 절차

모든 실험이 이 순서를 따른다. 예시는 id를 `e01`로 쓴다.

```bash
# (1) 학습 -> checkpoints/e01_resnet18/last.pt
python -m train.main --model resnet18 --name e01_resnet18 --epoch 100

# (2) 정확도: clean + 변형. 처음 한 번만 CIFAR-100-C 를 받는다 (2.9GB)
python -m evaluate.eval --download-c --model resnet18 --ckpt checkpoints/e01_resnet18/last.pt
python -m evaluate.eval --model resnet18 --ckpt checkpoints/e01_resnet18/last.pt     # 이후

# (3) 속도(이 컴퓨터에서의 참고용), 파라미터 수, 파일 크기
python -m evaluate.bench --model resnet18 --weights checkpoints/e01_resnet18/last.pt --batch-size 64

# (4) results.md 에 한 줄 기록
```

각 열의 숫자는 아래 출력에서 가져온다.

| results.md 열 | 어디서 나오나 |
|---|---|
| clean acc | `evaluate.eval` 의 `Clean acc` |
| C 평균 | `evaluate.eval` 요약의 `main_mean` (CIFAR-100-C 15종 평균. 4종 추가 파일도 받았으면 `all_mean`은 19종 평균이라 다르다) |
| 공지3종 | `evaluate.eval` 요약의 `announced` (Noise / Blur / 밝기 그룹 평균의 평균. 그룹별 값은 `noise`, `blur`, `brightness`) |
| 어려운 세트 | `evaluate.eval_hard` 의 `Hard set accuracy` (전체 정확도. 종류별 / 변형별 표는 메모나 별도 절에 적는다) |
| params | `evaluate.bench` 또는 `train.prune` 의 `Params` |
| 엔진 크기 | `.engine` 파일 크기 (`ls -lh model.engine`) |
| Jetson p50 ms, img/s | **Jetson 에서** 돌린 `evaluate.bench` 의 p50, img/s (맥에서 잰 값은 Jetson 값이 아니다) |

빠르게 훑어볼 때는 `--c-n 2000`(변형 강도마다 2000장만)을 붙이면 빨라진다. `results.md` 에 적는 **공식 숫자는 `--c-n` 없이 전체로** 잰다.

### 4. 실험 순서 (ablation 사다리)

한 칸씩 올라가며 **직전 행과만 비교**한다. 그러면 각 기법이 얼마나 기여했는지가 표 한 장으로 드러난다.

| 단계 | 바꾸는 것 | 핵심 명령 (앞의 학습 옵션은 그대로 유지) | 보는 것 |
|---|---|---|---|
| e01 baseline | 기본 학습 | `python -m train.main --model resnet18 --name e01 --epoch 30` | 기준선. 이후 모든 행의 비교 대상 |
| e02 노이즈 변형 | `--noise-aug 0.5` | e01 에 `--noise-aug 0.5` 만 추가 | clean 은 조금 떨어져도 C 평균 / 공지3종이 올라야 한다 |
| e03 AugMix | `--augmix` | e02 에 `--augmix` 만 추가 | C 평균 / 공지3종이 더 오르는지. 이 e03 가 경량화의 기준 모델 |
| e04 ~ e12 각자 실험 | 모델과 학습 방법은 자유 (한 번에 하나만 바꾸는 규칙은 지킨다) | 학습 후 `evaluate.eval` 과 `evaluate.eval_hard` 로 둘 다 측정 | 공식 CIFAR-100-C 와 어려운 세트에서 e03 보다 나은지 |
| 경량화 (마지막에 한 번) | 고른 모델 하나를 pruning -> ONNX -> INT8 -> (Jetson) TensorRT | 위 "파이프라인 예시" 3~7번 | 줄이기 전후의 params, MACs, 정확도와 강건성 하락 폭 |

참고
- e04 이후는 팀원이 모델과 학습 방법을 자유롭게 정한다. 경량화는 서두르지 않고, 마지막에 고른 모델 하나에 한 번 적용한다 (도구는 이미 있다).
- pruning 재학습의 KD(`--kd`)는 자르기 전의 원본 모델이 teacher 이다. 비구조적 pruning 은 보고서 비교용으로 한 번 더 돌려도 된다.
- pruning 과 이후 단계에는 **학습 때와 같은 `--model`, `--normalize`** 를 넘긴다.
- 양자화 비교는 `quantize.py` 가 출력하는 fp32 / int8 표를 쓴다. calibration 에도 변형 이미지를 섞으므로(기본 50%) int8 이 약간 유리하다. 공정하게 보려면 `--calib-corrupt-ratio 0` 결과도 한 번 적어 둔다.
- 후보 모델 비교(acc 대 latency 산점도, Pareto)를 위해 e01 단계에서 모델 2~3개를 **같은 조건**으로 돌려 둔다.

### 5. 강건성을 제대로 보는 법

- `--synthetic` 점수는 **학습 augmentation 과 같은 변형 함수**로 재므로 낙관적이다. 빠른 동작 확인용으로만 쓰고, 표에 적는 강건성 숫자는 **진짜 CIFAR-100-C** 로 잰다.
- **어려운 세트**(`data/make_hard_set.py`)는 공지 3종 말고 온갖 변형을 섞은 평가 세트다. 이미지 한 장마다 원본 10% / 공지 8종 15% / 진짜 CIFAR-100-C 19종 30% / 학습에 쓴 적 없는 새 변형 8종 20% / 변형 2~3개를 겹친 것 25% 중 하나를 무작위로 골라 만든다. `python -m data.make_hard_set --out ./hard_set --n 10000` 으로 한 번 만들고, 모델마다 `python -m evaluate.eval_hard --model ... --ckpt ... --data ./hard_set` 으로 잰다. 전체 / 종류별 / 변형별 정확도가 나오므로 "어떤 변형에 약한가"를 볼 수 있다.
  - **시드는 기본값(845) 그대로 둔다.** 시드가 같아야 모두 같은 세트로 비교된다.
  - **이 파일의 변형 함수를 학습 augmentation 에 쓰지 않는다.** 쓰면 처음 보는 변형이 아니게 되어 블랙박스 평가가 의미를 잃는다.
  - 변형 하나당 장수가 120~300장이라 몇 %p 차이는 잡음일 수 있다. 종류별 점수가 더 안정적이다.
- 학습 때 직접 넣는 변형은 gaussian / shot / impulse noise, defocus / gaussian / motion blur, brightness, contrast 이다. `evaluate.eval` 은 변형별 정확도를 한 줄씩 출력하므로, **학습에 넣지 않은 변형**(예: fog, snow, pixelate, jpeg_compression 등)에서 정확도가 어떻게 나오는지 따로 본다. 비공개 셋에 모르는 변형이 섞여도 버티는지 가늠하는 용도다.
- 그래프는 변형 종류별, 강도별 정확도로 그린다. "어디서 약한가"가 설명 자료의 핵심 내용이 된다.

### 6. Jetson 에서 측정하는 법

맥에서 잰 속도는 의미가 없다. 속도 숫자는 **대회에서 쓸 Jetson** 에서 잰 것만 표에 적는다.

1. 환경 고정: 전원 모드와 클럭을 고정한다. `sudo nvpmodel -m <모드>` 후 `sudo jetson_clocks` (어떤 모드를 쓸지는 9주차에 확인한다).
2. 엔진 빌드: 엔진은 **그 Jetson 에서** 빌드한다. 다른 기기, 다른 TensorRT 버전에서 만든 엔진은 쓸 수 없다.
   ```bash
   python -m deploy.build_engine --onnx model_int8.onnx --precision int8 --engine model_int8.engine --dry-run   # 명령 먼저 확인
   python -m deploy.build_engine --onnx model_int8.onnx --precision int8 --engine model_int8.engine
   ```
3. 정합성 확인: 변환 직후 `export_onnx` 가 PyTorch 와 ONNX 의 top-1 일치율(목표 99% 이상)을 출력한다. 값이 낮으면 정규화(mean/std), RGB/BGR, 크기 조절 방식을 의심한다.
4. 속도 측정: `evaluate.bench` 는 warm-up 50회 후 200회를 재서 mean / p50 / p95 와 img/s 를 낸다. **배치 크기를 1 과 64 (필요하면 더)** 로 각각 재서 둘 다 적는다. 32x32 는 배치 1 이면 GPU 가 놀기 때문에 처리량 기준이면 배치를 키운다.
5. 메모리, 전력: 측정하는 동안 `tegrastats`(또는 `jtop`) 를 켜 두고 메모리와 전력을 같이 기록한다. 배치를 키우다 메모리가 부족해지면(OOM) 그 직전 배치가 한계다.

### 7. 리허설 (시연 당일과 똑같이)

시연은 데이터가 공개된 순간부터 시간을 재므로, **당일에는 코드를 고치지 않고 한 줄만 실행**하는 것이 목표다.

```bash
python -m data.make_fake_private --out ./fake_private --n 1000          # 가짜 비공개 셋 (폴더 구조까지 흉내)
time python -m evaluate.predict --data ./fake_private/images --weights model_int8.onnx --labels ./fake_private/labels.csv
```

- `time` 으로 **파이썬 시작부터 CSV 저장까지** 전체 시간을 잰다. `predict` 가 출력하는 Total 은 추론 루프만이라서 더 짧게 나온다.
- 리허설은 **최소 2회**, 가능하면 Jetson 에서 한다. 매번 걸린 시간을 `results.md` 메모에 적는다.
- 리허설 체크: 폴더 경로만 바꿔서 끝나는가, 출력 CSV 형식(`filename,pred`)이 제출 형식과 맞는가, 처음 실행에서 모델 로딩이나 엔진 초기화가 얼마나 걸리는가.
- TTA(`--tta`)는 정확도가 오르는 대신 시간이 2배다. 점수 공식을 확인한 뒤 켤지 정한다.

### 8. 실험 전 체크리스트

- [ ] 바꾼 것이 정확히 하나인가
- [ ] 비교 대상(직전 행)과 epoch, 배치 크기, seed 가 같은가
- [ ] 정확도는 CIFAR-100-C 로 쟀는가 (`--synthetic` 아님). 어려운 세트(`eval_hard`)로도 쟀는가
- [ ] 속도는 Jetson 에서 쟀는가, 배치 크기를 적었는가
- [ ] `results.md` 에 명령과 커밋 해시를 적었는가
- [ ] 쓸 모델 파일과 체크포인트가 팀원이 받을 수 있는 곳에 있는가 (체크포인트는 git 에 올라가지 않으므로 공유 방법을 정해 둔다)

### 아직 정해지지 않은 것

- **`predict` 는 `.pt` 와 `.onnx` 만 읽는다.** TensorRT `.engine` 파일을 직접 읽는 경로는 아직 없다. Jetson 에서 `onnxruntime-gpu`(TensorRT provider 포함)를 쓸 수 있으면 `.onnx` 로 TensorRT 가속이 되지만, 불가능하면 `.engine` 용 추론 코드를 추가해야 한다. Jetson 환경을 확인한 뒤 정한다.
- 점수 공식, "시간 측정" 정의, 사전학습 허용 여부는 9주차 질문 결과에 따라 이 절의 우선순위(정확도 대 속도, teacher 크기)가 달라진다. 질문 목록은 `how.md` 0절에 있다.

## 도구

| 파일 | 하는 일 |
|---|---|
| `train/main.py` | 학습. AugMix + JSD, 노이즈/블러/밝기 augmentation, KD(`--teacher`) |
| `train/prune.py` | 구조적 pruning(torch-pruning, 채널 수는 `--round-to`의 배수로 유지) / 비구조적 pruning. fine-tune(`--epoch`), 원본을 teacher로 쓰는 KD(`--kd`). 전후 params, MACs, 정확도 출력 |
| `deploy/export_onnx.py` | ONNX 변환, dynamic / static 배치, PyTorch vs ONNX Runtime 출력 비교 |
| `deploy/quantize.py` | ONNX Runtime static INT8. 기본 QDQ 형식. calibration에 변형 이미지를 섞음(`--calib-corrupt-ratio`). `minmax` / `percentile` |
| `deploy/build_engine.py` | `trtexec` 래퍼 (fp32 / fp16 / int8, dynamic / static 배치, `--dry-run`) |
| `evaluate/eval.py` | clean + CIFAR-100-C(`--download-c`) 또는 자체 변형(`--synthetic`) 평가. `--onnx`로 ONNX 평가 |
| `evaluate/bench.py` | warm-up 후 mean / p50 / p95 ms, img/s, params, 파일 크기 |
| `evaluate/predict.py` | 이미지 폴더 -> `pred.csv`, 진행 로그, `--tta` |
| `evaluate/eval_hard.py` | 어려운 평가 세트 정확도. 전체 / 종류별 / 변형별(약한 순). `--onnx` 로 ONNX 평가 |
| `data/make_fake_private.py` | 비공개 셋 리허설용 가짜 데이터(변형 이미지 PNG + labels.csv) |
| `data/make_hard_set.py` | 어려운 평가 세트(원본 + 공지 8종 + CIFAR-100-C 19종 + 새 변형 8종 + 겹친 변형) PNG + labels.csv + meta.csv |

## 주의할 점

- **자체 변형은 CIFAR-100-C와 구현이 다르다.** 강도 수치 일부는 같은 값을 쓰지만 torch로 새로 만들었다. 그래도 `--synthetic` 점수는 학습 augmentation과 같은 함수를 쓰면 낙관적이다. 강건성은 실제 CIFAR-100-C(`eval.py --download-c`, 2.9GB)로 본다. `quantize.py`가 출력하는 `corrupted` 열도 자체 변형 평균이라, fp32와 int8을 **서로 비교**하는 용도로만 본다. 다만 int8은 calibration에도 같은 변형을 쓰므로(기본 비율 0.5) int8에 약간 유리하다. 공정한 비교는 `--calib-corrupt-ratio 0`으로도 돌려 본다.
- **TensorRT 엔진은 대회용 Jetson에서 빌드한다.** `build_engine.py`는 이 저장소의 개발 환경(맥)에서 `--dry-run`으로 명령 문자열만 확인했다. Jetson에서 실제로 돌려 본 것은 아니다.
  - INT8은 `quantize.py`가 만든 QDQ ONNX를 `trtexec --int8`로 읽는 방식이다. TensorRT는 zero-point가 0인 대칭 양자화만 받으므로 QDQ에서는 활성값·가중치를 대칭으로 양자화한다(생성된 모델의 zero-point가 전부 0임을 확인했다). 이 경로가 Jetson에서 실제로 되는지는 확인이 필요하다.
  - `--memPoolSize`는 TensorRT 8.4 이상의 `trtexec`에만 있다. 더 오래된 JetPack이면 `--workspace=<MiB>`를 써야 한다.
- **구조적 pruning만 TensorRT에서 속도 이득이 있다.** 비구조적(희소) pruning은 실험·보고서 비교용이다.
- **고정 배치로 만든 ONNX**(`export_onnx.py --no-dynamic-batch`)를 `quantize.py`에 넣으면 calibration / 평가 배치를 그 크기에 맞추고 이미지 수를 배치의 배수로 내린다.
- **calibration 방식**: ONNX Runtime의 `entropy` 방식은 이 사용 경로에서 구간(bin) 수를 바꿀 수 없어 `minmax`와 똑같은 결과가 나오므로 옵션에서 뺐다.
- **`predict.py`의 Total**은 추론 루프 시간이다. 파이썬 시작, import, 모델 로드 시간은 빠져 있으므로 시연 전체 시간은 `time python -m evaluate.predict ...`로 따로 잰다.
- **QAT는 포함하지 않았다.** 임의의 모델에 일반적으로 적용하기 어렵고 TensorRT까지 이어지는 경로가 정해지지 않았다.
- 입력 크기 32x32, 클래스 수 100을 전제로 한다.
