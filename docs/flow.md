# 코드 흐름과 진행 순서

이 문서는 두 가지를 다룬다.
1. **기본 흐름**: 각 실행 파일이 안에서 어떻게 돌아가는가
2. **어떻게 나가야 하는가**: 어떤 순서로 실행하고, 각 단계에서 무엇을 확인하고, 문제가 있으면 어디로 돌아가는가

실행은 항상 프로젝트 최상위 폴더에서 `python -m 폴더.파일이름` 이다.

---

## 0. 전체 그림

```
train.main  ──→ checkpoints/e04/last.pt          학습된 가중치
                    │
train.prune ──→ checkpoints/e05/pruned.pt        채널을 줄인 가중치 (선택)
                    │
deploy.export_onnx ──→ model.onnx                ONNX 파일
                    │
deploy.quantize ──→ model_int8.onnx              INT8 로 줄인 것
                    │
deploy.build_engine ──→ model_int8.engine        Jetson 용 TensorRT 엔진 (Jetson 에서만)

evaluate.eval / bench / predict   ← 위 파일 중 아무거나 받아서 정확도 / 속도 / 시연 추론
```

각 단계는 **앞 단계가 만든 파일 하나만 받으면** 된다. 그래서 단계마다 따로 실행하고 따로 확인할 수 있다.

### 모든 도구가 지키는 약속 3가지

1. **모델은 `load_model` 하나로 불러온다.** 내장 이름(`resnet18`), `파일경로.py:함수이름`, `패키지.모듈:함수이름` 셋 다 된다.
2. **입력 이미지는 항상 0~1 이다.** mean/std 정규화는 모델의 **첫 번째 층**(`Normalize`)이 한다. 그래서 ONNX 와 TensorRT 로 배포할 때 전처리가 필요 없다. 팀원 모델에 정규화가 없으면 `--normalize` 를 켠다.
3. **단계끼리는 파일로 주고받는다.** 체크포인트에는 항상 "안쪽 모델"의 가중치만 저장한다(`core_model`). 그래서 `--normalize` 를 켜든 끄든 같은 파일을 쓴다.

---

## 1. 학습 `train.main`

```bash
python -m train.main --model mobilenetv2 --name e04 \
    --teacher wrn28_10 --teacher-ckpt checkpoints/e03/last.pt \
    --augmix --noise-aug 0.5 --epoch 2
```

| 단계 | 하는 일 | 코드 |
|---|---|---|
| 1 | 옵션을 읽는다 (안 쓴 옵션은 기본값) | `utils/parser.py` |
| 2 | 시드 고정(845), 장치 선택(cuda → mps → cpu) | `utils/seed.py`, `utils/device.py` |
| 3 | 데이터를 만든다. `--augmix` 면 한 장당 (원본, 변형1, 변형2) 세 장 | `data/cifar100.py`, `data/augmix.py` |
| 4 | student 모델을 불러온다 | `utils/load_model.py` |
| 5 | `--teacher` 가 있으면 teacher 를 불러와 `eval()` + 기울기 끔 | `utils/load_model.py` |
| 6 | SGD + cosine 학습률, 저장 폴더 `checkpoints/<이름>/` | `train/main.py` |
| 7 | 학습 루프 (아래) | `train/train.py` |
| 8 | epoch 마다 test 정확도를 재고 `last.pt` 저장 | `train/main.py` |

### 7단계: 배치 하나에서 일어나는 일 (`train_one_epoch`)

1. 배치를 받는다. `--augmix` 면 (128,3,32,32) 덩어리가 3개.
2. `--noise-aug 0.5` 면 원본 덩어리의 약 절반에 노이즈 / 블러 / 밝기 변형을 입힌다 (`random_corrupt`).
3. 세 덩어리를 이어 붙인다 → (384,3,32,32).
4. 모델을 **한 번** 통과시킨다 → 점수 (384,100). `chunk` 로 원본용 / 변형1용 / 변형2용 세 덩어리로 다시 나눈다.
5. teacher 가 있으면 같은 입력 `x` 로 teacher 점수를 받는다 (기울기 없이).
6. 손실을 합친다.
   - 정답 손실: 원본 점수만 정답과 비교
   - `+ augmix_lambda × JSD`: 세 점수가 서로 비슷한가
   - KD 가 있으면 `loss = (1 - kd_alpha) × (위 합) + kd_alpha × KD`
7. 역전파로 **student 만** 갱신한다.

### AugMix 가 하는 일

한 번 호출(`augmix()`)할 때마다 난수가 새로 뽑힌다.

1. 경로 3개를 섞을 비율 `weights` 를 뽑는다 (합이 1, 예: [0.5, 0.3, 0.2]).
2. 변형이 차지할 비율 `mix_ratio` 를 뽑는다 (예: 0.6 → 변형 60% : 원본 40%).
3. 경로마다 원본을 복사해서 연산을 1~3개 이어 붙인다 (`depth = -1`).
4. 경로 결과에 `weights` 를 곱해 더한다 → `mixed`.
5. `(1 - mix_ratio) × 원본 + mix_ratio × mixed` 가 최종 이미지.

연산은 기본 9종(autocontrast, equalize, posterize, rotate, solarize, shear_x/y, translate_x/y).
`--augmix-all` 을 켜면 대비 / 밝기 / 색 / 선명도 4종을 더해 13종이 된다.
`--augmix-severity` 는 연산 하나의 세기 상한이다 (기본 3).

---

## 2. 가지치기 `train.prune`

```bash
python -m train.prune --model mobilenetv2 --ckpt checkpoints/e04/last.pt \
    --method structured --ratio 0.3 --epoch 20 --kd --augmix --noise-aug 0.5 \
    --out checkpoints/e05/pruned.pt
```

1. 원본 모델을 불러서 정확도, 파라미터 수, 연산량(MACs) 을 잰다.
2. `--kd` 면 **자르기 전에** 원본을 복사해 teacher 로 둔다 (자르면 원본도 바뀌기 때문).
3. 자른다.
   - 구조적(`structured`): 층마다 채널 중요도(가중치 절댓값 합)가 낮은 30% 를 제거하고, 남는 채널 수를 8의 배수로 맞춘다. 분류기(마지막 Linear)는 제외. 이어지는 층과 BatchNorm 도 같이 줄어든다. **TensorRT 에서 실제로 빨라진다.**
   - 비구조적(`unstructured`): 작은 가중치를 0 으로 만든다. 모양이 그대로라 빨라지지 않는다. **보고서 비교용.**
4. 자른 직후 정확도는 크게 떨어지는 것이 정상이다.
5. `--epoch` 만큼 다시 학습한다 (`train_one_epoch` 를 그대로 쓰므로 AugMix / 노이즈 / KD 가 똑같이 적용). 학습률은 0.01 로 시작한다.
6. 저장한다. 구조적은 채널 수가 바뀌어서 일반 가중치로는 복원이 안 되므로, 구조 정보까지 넣어(`tp.state_dict`) 저장한다. `load_model` 이 이를 알아보고 같은 구조로 복원한다.

---

## 3. ONNX 변환 `deploy.export_onnx`

```bash
python -m deploy.export_onnx --model mobilenetv2 --ckpt checkpoints/e05/pruned.pt --out model.onnx
```

1. `load_model` 로 불러서 `eval()`.
2. 가짜 입력 `zeros(1,3,32,32)` 를 흘려서 계산 과정을 `model.onnx` 로 저장한다. 입력 이름 `images`, 출력 이름 `logits`.
3. 배치 축을 `"batch"` 로 열어 둔다 (`dynamic_axes`). 안 열면 1장으로 굳어서 64장을 넣을 때 에러가 난다.
4. **검증**: test 100장을 PyTorch 와 ONNX Runtime 에 각각 넣어 top-1 일치율과 최대 점수 차를 출력한다.

---

## 4. INT8 양자화 `deploy.quantize`

```bash
python -m deploy.quantize --onnx model.onnx --out model_int8.onnx
```

원리: 8비트 정수는 -128~127 이다. 층의 출력 범위가 ±6.35 라면 `scale = 6.35 / 127 = 0.05` 이고 값 1.0 은 `1.0 / 0.05 = 20` 으로 저장된다. 이 **범위를 재는 것이 calibration** 이다. 학습을 다시 하지 않는 PTQ 방식이다.

1. ONNX 의 배치가 고정인지 확인한다.
2. calibration 이미지 512장을 **train 셋**에서 뽑는다 (test 를 쓰면 점수가 낙관적). 그중 50% 에 변형을 입힌다 (clean 만으로 범위를 재면 변형 입력에서 값이 범위를 벗어나 정확도가 무너질 수 있기 때문).
3. 64장씩 8배치로 나눠 ONNX Runtime 이 달라고 할 때마다 준다.
4. QDQ 형식은 TensorRT 가 받도록 0 기준 대칭, 활성값 `QInt8`, 가중치는 출력 채널별 scale.
5. `quantize_static` 이 범위를 재고, scale 을 정하고, int8 가중치와 Quantize/Dequantize 노드를 넣어 저장한다.
6. fp32 와 int8 을 test 1000장으로 비교해 한 줄씩 출력한다.

---

## 5. 평가 `evaluate.eval`

```bash
python -m evaluate.eval --model mobilenetv2 --ckpt checkpoints/e04/last.pt
python -m evaluate.eval --onnx model_int8.onnx
```

1. `--onnx` 면 `OrtModel`(ONNX 를 PyTorch 모델처럼 감싼 것), 아니면 `load_model`. 같은 `evaluate` 함수가 둘 다 평가한다.
2. clean 정확도: test 10,000장.
3. 변형 정확도: `--synthetic` 이 있으면 우리가 만든 변형(낙관적), 없고 `./datasets/CIFAR-100-C` 가 있으면 **진짜 CIFAR-100-C**, 둘 다 없으면 안내만 출력. 처음 한 번 `--download-c` (2.9GB).
4. `summarize` 가 noise / blur / brightness 그룹 평균과 `announced`, `main_mean`, `all_mean` 을 낸다.

---

## 6. 속도 측정 `evaluate.bench`

```bash
python -m evaluate.bench --weights model_int8.onnx --batch-size 64
```

1. 랜덤 입력 (64,3,32,32).
2. `.onnx` 면 TensorRT > CUDA > CPU 순서로 쓸 수 있는 장치를 ONNX Runtime 에 넘긴다.
3. 50번 warm-up (버림) → 200번을 한 번씩 재면서 GPU 동기화.
4. mean / p50 / p95 와 처리량(`배치 × 1000 / mean`) 출력.

**Jetson 에서 잰 숫자만 의미가 있다.**

---

## 7. TensorRT 엔진 `deploy.build_engine`

```bash
python -m deploy.build_engine --onnx model_int8.onnx --precision int8 --engine model_int8.engine
```

`trtexec` 명령을 조립해서 실행해 주는 얇은 포장이다. 정밀도(`--int8 --fp16`)와 입력 크기(최소 1 / 자주 쓰는 64 / 최대 256)를 붙인다. `--dry-run` 이면 명령만 출력한다.
엔진은 **만든 기기와 TensorRT 버전에 묶여 있어서 반드시 그 Jetson 에서** 빌드한다.
`predict` 는 `.engine` 을 직접 읽지 못한다. `.onnx` 를 ONNX Runtime 의 TensorRT 장치로 돌린다.

---

## 8. 시연 리허설 `make_fake_private` → `predict`

```bash
python -m data.make_fake_private --out ./fake_private --n 1000
time python -m evaluate.predict --data ./fake_private/images --weights model_int8.onnx \
    --labels ./fake_private/labels.csv
```

- 가짜 셋: test 1000장 중 약 80% 에 랜덤 변형, PNG 로 저장, 정답은 `labels.csv` 에 따로.
- `predict`: 폴더 검사 → 이미지를 이름순으로 읽어 0~1 로 변환 → 256장씩 추론 → `argmax` 를 `preds[idx]` 에 기록 → `pred.csv` (`filename,pred`).
- `Total` 은 **추론 루프만의 시간**이다. 시연 전체 시간은 `time` 을 앞에 붙여 따로 잰다.

---

# 어떻게 나가야 하는가

## 진행 순서와 확인 지점

```
① 학습 ──→ ② 정확도 확인 ──→ ③ (선택) 가지치기 ──→ ④ ONNX ──→ ⑤ INT8 ──→ ⑥ 속도 ──→ ⑦ 엔진 ──→ ⑧ 리허설
   e01          C 점수             e05                일치율        fp32 vs int8   Jetson     Jetson     시간 재기
```

한 번에 **하나만** 바꾸고, 돌린 직후 `results.md` 에 명령과 결과를 적는다.

| 단계 | 확인할 것 | 문제가 있으면 |
|---|---|---|
| ① 학습 | clean 정확도가 오르는가 | 학습률, epoch, 모델 구조 확인 |
| ② 평가 | **진짜 CIFAR-100-C** 의 noise / blur / brightness 점수 | 아래 "변형 점수가 약할 때" |
| ③ 가지치기 | 파라미터와 MACs 가 줄었는가, 회복 후 정확도 | `--ratio` 를 낮추거나 `--epoch` 를 늘림 |
| ④ ONNX | top-1 일치율 99% 이상 | 99% 미만이면 다음 단계로 가지 말고 원인 확인 (`--normalize` 일치 여부 등) |
| ⑤ INT8 | fp32 대비 clean / 변형 정확도 하락 폭 | `--calib-corrupt-ratio 0` 으로도 돌려 비교, `--calib-method percentile`, 그래도 크면 QAT 검토 |
| ⑥ 속도 | Jetson 에서 mean / p95 / img/s | Jetson 이 아니면 참고용으로만 |
| ⑦ 엔진 | `--dry-run` 으로 명령 확인 후 빌드 | TensorRT 버전 옵션(`--memPoolSize` 는 8.4+) 확인 |
| ⑧ 리허설 | `time` 으로 전체 시간, 정확도 | 모델 로드 / import 시간도 포함해서 줄일 곳 찾기 |

## 변형 점수가 약할 때 (학습 점수는 괜찮은데 C 가 낮을 때)

변형의 **세기**가 안 맞는 경우가 많다. 아래를 하나씩 바꿔 다시 학습하고 점수를 비교한다.

| 상황 | 해볼 것 |
|---|---|
| 학습 정확도는 높은데 C 점수만 낮다 (변형이 약하거나 종류가 부족) | `--augmix-severity` 3 → 5, `--noise-aug` 0.5 → 0.7, `--augmix-all` |
| 학습 정확도와 clean 도 같이 낮다 (변형이 너무 세다) | `--augmix-severity` 3 → 2, `--noise-aug` 0.5 → 0.3, `--augmix-lambda` 12 → 6 |

- `--augmix-all` 을 쓰면 CIFAR-100-C 의 밝기 / 대비 점수가 "처음 보는 변형" 점수가 아니게 된다. 켠 것과 끈 것을 둘 다 돌려 비교한다.
- `--noise-aug` 의 강도(1~5)는 옵션이 없고 코드가 랜덤으로 뽑는다. 확률만 바꿀 수 있다.

## 실험 사다리 (한 번에 하나만 바꾸기)

| 번호 | 바꾸는 것 | 비교 대상 |
|---|---|---|
| e01 | 기본 학습 | 기준선 |
| e02 | `--augmix --noise-aug 0.5` 추가 | e01 |
| e03 | 큰 모델(teacher) 학습 | KD 의 선생님 |
| e04 | 작은 모델 + KD | e02 와 같은 크기 모델을 KD 없이 학습한 것 |
| e05 | 구조적 pruning (`--ratio` 0.2 / 0.3 / 0.5) | e04 |
| e06 | ONNX + INT8 | e05 의 fp32 |
| e07 | Jetson 엔진 + 속도 | e06 |

자세한 명령과 표는 [`details.md`](details.md).

## 알아 둘 한계

- Jetson / TensorRT 경로(`build_engine`, INT8 QDQ 를 `trtexec` 가 받는지)는 이 저장소를 개발한 컴퓨터에서 확인하지 못했다. Jetson 에서 처음 돌릴 때 `--dry-run` 으로 명령부터 본다.
- `--synthetic` 점수는 학습에 쓴 변형 함수와 같아서 낙관적이다. 강건성은 CIFAR-100-C 로 본다.
- KD 에서 `--teacher` 만 주고 `--teacher-ckpt` 를 빼면 랜덤 가중치 teacher 가 조용히 쓰인다. 반드시 학습된 teacher 가중치를 넘긴다.
- 변형 생성 방식(비공개 셋)은 아직 모른다. 9주차에 교수님께 확인할 질문이다.
