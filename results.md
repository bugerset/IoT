# 실험 기록

모든 실험에 seed, 커밋 해시, 실행 명령을 남긴다.

| id | 모델 | 학습 기법 | 경량화 | 정밀도 | clean acc | C 평균 | 공지3종 | 어려운 세트 | params | MACs | 엔진 크기 | Jetson p50 ms | img/s | 메모 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e01 | ResNet-18 | 기본 aug | - | FP32 | 0.7466 | 0.4618 | 0.4586 | 0.3899 | 11.22M | 0.56G |  |  |  | baseline (30 epoch). C 평균 = 본체 15종(main_mean), 공지3종 = noise 0.2554 / blur 0.5103 / brightness 0.6100 의 평균 |
| e02 | ResNet-18 | noise-aug 0.5 | - | FP32 | 0.7274 | 0.6455 | 0.6849 | 0.5939 | 11.22M | 0.56G |  |  |  | e01 대비 noise-aug 만 켬 (30 epoch). train loss 0.2868. 공지3종 = noise 0.6777 / blur 0.6983 / brightness 0.6787 의 평균 |
| e03 | ResNet-18 | noise-aug 0.5 + AugMix | - | FP32 | 0.7217 | 0.6701 | 0.6963 | 0.6257 | 11.22M | 0.56G |  |  |  | e02 대비 AugMix 만 추가 (30 epoch). 공지3종 = noise 0.6886 / blur 0.7046 / brightness 0.6959 의 평균. train loss 0.8082 (JSD 항 포함이라 e02 와 직접 비교 불가). epoch당 약 3분 26초 (e02 는 약 1분) |

**경량화 칸 쓰는 법**
- `경량화` 열에는 방식과 핵심 값만 짧게 적는다. 예: `-`, `structured 0.3 + KD ft20`, `ONNX 변환`, `INT8 PTQ`.
- 경량화 실험은 `params`, `MACs`, `엔진 크기`, `Jetson p50 ms`, `img/s` 열을 채운다 (재면 안 되는 칸은 비워 둔다. 맥에서 잰 속도는 Jetson 값이 아니다).
- 세부 옵션 전부는 아래 `학습 설정` 표의 경량화 행에 적고, `메모`에는 기준 실험("e03 대비"), clean / C 평균 하락 폭, 특이사항을 적는다.

## 학습 설정 (실험별 전체)

실험이 늘면 열(e04, e05 ...)을 오른쪽에 붙인다. 가로로 비교하면 무엇이 달라졌는지 바로 보인다.
옵션 이름은 `python -m train.main` 의 인자와 같다. 값이 기본값과 다른 칸은 굵게 쓴다.

| 설정 | 옵션 | e01 | e02 | e03 |
|---|---|---|---|---|
| 모델 | `--model` | resnet18 | resnet18 | resnet18 |
| epoch | `--epoch` | **30** (기본 100) | **30** (기본 100) | **30** (기본 100) |
| batch size | `--batch-size` | 128 | 128 | 128 |
| lr (시작) | `--lr` | 0.1 | 0.1 | 0.1 |
| momentum | `--momentum` | 0.9 | 0.9 | 0.9 |
| weight decay | `--weight-decay` | 5e-4 | 5e-4 | 5e-4 |
| label smoothing | `--label-smoothing` | 0.0 | 0.0 | 0.0 |
| seed | `--seed` | 845 | 845 | 845 |
| AugMix | `--augmix` | 꺼짐 | 꺼짐 | **켜짐** |
| AugMix severity | `--augmix-severity` | (AugMix 꺼짐, 기본 3.0) | (AugMix 꺼짐, 기본 3.0) | 3.0 |
| AugMix lambda | `--augmix-lambda` | (AugMix 꺼짐, 기본 12.0) | (AugMix 꺼짐, 기본 12.0) | 12.0 |
| AugMix 전체 연산 | `--augmix-all` | 꺼짐 | 꺼짐 | 꺼짐 (기본 9종) |
| noise-aug 확률 | `--noise-aug` | 0.0 (꺼짐) | **0.5** | **0.5** |
| KD teacher | `--teacher` | none | none | none |
| KD alpha / temp | `--kd-alpha` / `--kd-temp` | (KD 꺼짐, 기본 0.9 / 4.0) | (KD 꺼짐, 기본 0.9 / 4.0) | (KD 꺼짐, 기본 0.9 / 4.0) |
| num-workers | `--num-workers` | **2** (속도만 영향, 결과 무관) | **2** (속도만 영향, 결과 무관) | **2** (속도만 영향, 결과 무관) |
| 기준 가중치 | `--ckpt` (경량화 단계) | - (처음부터 학습) | - (처음부터 학습) | - (처음부터 학습) |
| Pruning 방식 | `train.prune --method` | - | - | - |
| Pruning 비율 | `--ratio` | - | - | - |
| 채널 중요도 / round-to | `--importance` / `--round-to` | - | - | - |
| 재학습 epoch / lr | `train.prune --epoch` / `--lr` | - | - | - |
| 재학습 KD (원본이 teacher) | `train.prune --kd` | - | - | - |
| 재학습 augmentation | `train.prune --augmix --noise-aug ...` | - | - | - |
| ONNX 변환 | `export_onnx --opset` / 배치 | - | - | - |
| 양자화 | `quantize --format` / `--calib-method` / `--calib-n` / `--calib-corrupt-ratio` | - | - | - |
| TensorRT 엔진 | `build_engine --precision` / 배치 | - | - | - |
| 코드 고정값 | (옵션 없음) | SGD + CosineAnnealingLR(T_max = epoch), RandomCrop(32, padding 4) + 좌우반전 | 왼쪽과 같음 | 왼쪽과 같음 |
| 커밋 해시 | `git rev-parse --short HEAD` | (Colab 에서 clone 한 시점 해시를 적을 것) | (Colab 에서 clone 한 시점 해시를 적을 것) | (Colab 에서 clone 한 시점 해시를 적을 것) |
| 실행 명령 | | `python -m train.main --model resnet18 --name e01 --epoch 30 --num-workers 2 --save-dir /content/drive/MyDrive/iot_ckpt` | `python -m train.main --model resnet18 --name e02 --epoch 30 --num-workers 2 --noise-aug 0.5 --save-dir /content/drive/MyDrive/iot_ckpt` | `python -m train.main --model resnet18 --name e03 --epoch 30 --num-workers 2 --noise-aug 0.5 --augmix --save-dir /content/drive/MyDrive/iot_ckpt` |

## 어려운 평가 세트 (블랙박스 평가)

비공개 셋에 공지된 3종(Noise / Blur / 밝기) 말고 다른 변형이 섞여도 버티는지 보려고 만든 평가 세트다. 공지 8종은 학습 augmentation(`--noise-aug`)에도 쓰여서 그것만으로 재면 점수가 낙관적이다.
그래서 학습에 쓰지 않은 변형과 여러 변형을 겹친 것을 섞어서 이미지 한 장마다 변형을 무작위로 골랐다.

- 생성: `python -m data.make_hard_set --out ./hard_set --n 10000` (seed 845, test 10,000장을 한 장씩, 커밋 1a321fb)
- 평가: `python -m evaluate.eval_hard --model resnet18 --ckpt checkpoints/<e번호>/last.pt --data ./hard_set`
- 이미지는 PNG 로 저장되고 `meta.csv` 에 장마다 어떤 변형이 들어갔는지 남는다. 이 파일의 변형 함수는 학습 augmentation 에 쓰지 않는다 (쓰면 처음 보는 변형이 아니게 된다)

### 종류별 정확도

| 종류 | 구성 | 비율 | e01 | e02 | e03 |
|---|---|---|---|---|---|
| clean | 원본 그대로 | 10% | 0.7377 | 0.7226 | 0.7347 |
| announced | 공지 8종 (학습 augmentation 과 같은 함수), 강도 3~5 | 15% | 0.2750 | 0.6585 | 0.6795 |
| official | 진짜 CIFAR-100-C 19종, 강도 3~5 | 30% | 0.3942 | 0.6296 | 0.6640 |
| new | 새로 만든 8종 (학습에 쓴 적 없음), 강도 3~5 | 20% | 0.5067 | 0.5422 | 0.5649 |
| composite | 공지 8 + 새 8 중 2~3개를 겹침, 각 강도 2~4 | 25% | 0.2194 | 0.5055 | 0.5553 |
| **전체** | | 100% | **0.3899** | **0.5939** | **0.6257** |

### 변형별 정확도

| 변형 | 장수 | e01 | e02 | e03 | e03 - e02 |
|---|---|---|---|---|---|
| clean | 995 | 0.7377 | 0.7226 | 0.7347 | +1.2%p |
| announced:brightness | 166 | 0.6867 | 0.6867 | 0.7169 | +3.0%p |
| announced:contrast | 177 | 0.4350 | 0.7232 | 0.7514 | +2.8%p |
| announced:defocus_blur | 169 | 0.1657 | 0.6213 | 0.6391 | +1.8%p |
| announced:gaussian_blur | 198 | 0.2020 | 0.6970 | 0.6818 | -1.5%p |
| announced:gaussian_noise | 185 | 0.1243 | 0.6270 | 0.6757 | +4.9%p |
| announced:impulse_noise | 186 | 0.1183 | 0.6290 | 0.6828 | +5.4%p |
| announced:motion_blur | 191 | 0.3351 | 0.6387 | 0.6859 | +4.7%p |
| announced:shot_noise | 157 | 0.1592 | 0.6433 | 0.5924 | -5.1%p |
| official:brightness | 171 | 0.7135 | 0.7076 | 0.7076 | +0.0%p |
| official:contrast | 154 | 0.4351 | 0.6364 | 0.6429 | +0.7%p |
| official:defocus_blur | 155 | 0.4323 | 0.7484 | 0.7806 | +3.2%p |
| official:elastic_transform | 160 | 0.5563 | 0.6438 | 0.6875 | +4.4%p |
| official:fog | 143 | 0.5175 | 0.6154 | 0.5804 | -3.5%p |
| official:frost | 122 | 0.3361 | 0.5574 | 0.6393 | +8.2%p |
| official:gaussian_blur | 166 | 0.3253 | 0.7289 | 0.7289 | +0.0%p |
| official:gaussian_noise | 132 | 0.1136 | 0.6515 | 0.7121 | +6.1%p |
| official:glass_blur | 175 | 0.1943 | 0.4400 | 0.5543 | +11.4%p |
| official:impulse_noise | 182 | 0.1538 | 0.7527 | 0.7308 | -2.2%p |
| official:jpeg_compression | 172 | 0.4360 | 0.5349 | 0.5756 | +4.1%p |
| official:motion_blur | 163 | 0.4479 | 0.6135 | 0.6380 | +2.4%p |
| official:pixelate | 152 | 0.3421 | 0.5724 | 0.7171 | +14.5%p |
| official:saturate | 170 | 0.6118 | 0.6000 | 0.6529 | +5.3%p |
| official:shot_noise | 143 | 0.1748 | 0.5944 | 0.6154 | +2.1%p |
| official:snow | 158 | 0.4747 | 0.6076 | 0.6139 | +0.6%p |
| official:spatter | 172 | 0.5058 | 0.6047 | 0.6337 | +2.9%p |
| official:speckle_noise | 159 | 0.2516 | 0.6855 | 0.7233 | +3.8%p |
| official:zoom_blur | 172 | 0.4012 | 0.6512 | 0.6802 | +2.9%p |
| new:banding | 261 | 0.2835 | 0.4061 | 0.5441 | +13.8%p |
| new:color_shift | 245 | 0.6000 | 0.5633 | 0.6163 | +5.3%p |
| new:gamma | 239 | 0.5690 | 0.6151 | 0.6360 | +2.1%p |
| new:occlusion | 228 | 0.4386 | 0.4342 | 0.4430 | +0.9%p |
| new:posterize | 253 | 0.5059 | 0.6324 | 0.6482 | +1.6%p |
| new:rotate | 270 | 0.3630 | 0.3481 | 0.3593 | +1.1%p |
| new:shear | 250 | 0.5840 | 0.6400 | 0.5880 | -5.2%p |
| new:vignette | 279 | 0.7061 | 0.6953 | 0.6810 | -1.4%p |
| composite(2개) | 1230 | 0.2780 | 0.5480 | 0.5992 | +5.1%p |
| composite(3개) | 1300 | 0.1638 | 0.4654 | 0.5138 | +4.8%p |

### 해석

- 전체 정확도는 e01 0.3899 -> e02 0.5939 -> e03 0.6257. 원본(clean 종류)은 세 모델이 0.72~0.74 로 비슷하다.
- e01 -> e03 향상폭: 공지 8종 +40.4%p, 겹친 변형 +33.6%p, 공식 CIFAR-100-C +27.0%p, **처음 보는 새 8종 +5.8%p**. 학습에 쓴 변형에서는 크게 올랐지만 처음 보는 변형에서는 훨씬 덜 올랐다. 비공개 셋에 다른 변형이 섞여 있으면 개선폭이 줄어들 수 있다는 뜻이다.
- e03 의 약점(낮은 순): new:rotate 0.3593, new:occlusion 0.4430, composite(3개) 0.5138, new:banding 0.5441, official:glass_blur 0.5543, official:jpeg_compression 0.5756. 특히 rotate(회전)와 occlusion(가림)은 지금까지 어떤 학습에도 넣은 적이 없다.
- 한계: 변형 하나당 122~1300장이라 몇 %p 차이는 표본 잡음일 수 있다 (종류별 표는 장수가 더 많아 안정적). 단일 시드이고, 세트는 우리가 정한 레시피이지 실제 비공개 셋이 아니다. 강도가 센 변형(예: posterize 강도 5)은 사람도 알아보기 어려울 수 있다.

## 팀원 실험 기록 (e04 ~ e12)

각자 맡은 구간의 표와 명령 칸**만** 채운다. 위쪽 표(e01~e03)와 다른 사람 구간은 건드리지 않는다 (같은 줄을 같이 고치면 합칠 때 충돌이 난다).

- **기준은 e03**: clean 0.7217 / C 평균 0.6701 / 공지3종 0.6963 / 어려운 세트 0.6257. 모델은 기존 것(resnet18, mobilenetv2, wrn28_10)을 써도 되고 직접 만들어도 된다.
- **한 번에 하나만 바꾼다.** 무엇을 바꿨는지(예: "e03 대비 모델만 mobilenetv2")를 `메모`에 적는다.
- 숫자는 손으로 옮기지 말고 `evaluate.eval` 의 `Clean acc` / `main_mean` / `announced`, `evaluate.eval_hard` 의 `Hard set accuracy` 출력에서 가져온다. `params`, `MACs` 는 `train.prune --epoch 0` 또는 `evaluate.bench` 출력에서 가져온다 (못 구하면 비워 둔다).
- 측정은 둘 다 한다: `python -m evaluate.eval --model ... --ckpt ...` 와 `python -m evaluate.eval_hard --model ... --ckpt ... --data ./hard_set` (자세한 방법은 `docs/details.md` 5절).
- 가중치(`last.pt`)는 레포에 올리지 않는다 (`checkpoints/` 는 git 제외). 카톡으로 보낸다. 직접 만든 모델이면 모델 파일(`.py`)도 같이 보낸다.
- 실패한 실험도 지우지 않고 남긴다.

### 담당 1: e04 ~ e06  (담당자: )

| id | 모델 | 학습 기법 | 경량화 | 정밀도 | clean acc | C 평균 | 공지3종 | 어려운 세트 | params | MACs | 엔진 크기 | Jetson p50 ms | img/s | 메모 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e04 | | | - | FP32 | | | | | | | | | | |
| e05 | | | - | FP32 | | | | | | | | | | |
| e06 | | | - | FP32 | | | | | | | | | | |

실행 명령 / 커밋 해시 (`git rev-parse --short HEAD`):

- e04: 
- e05: 
- e06: 

### 담당 2: e07 ~ e09  (담당자: )

| id | 모델 | 학습 기법 | 경량화 | 정밀도 | clean acc | C 평균 | 공지3종 | 어려운 세트 | params | MACs | 엔진 크기 | Jetson p50 ms | img/s | 메모 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e07 | | | - | FP32 | | | | | | | | | | |
| e08 | | | - | FP32 | | | | | | | | | | |
| e09 | | | - | FP32 | | | | | | | | | | |

실행 명령 / 커밋 해시 (`git rev-parse --short HEAD`):

- e07: 
- e08: 
- e09: 

### 담당 3: e10 ~ e12  (담당자: )

| id | 모델 | 학습 기법 | 경량화 | 정밀도 | clean acc | C 평균 | 공지3종 | 어려운 세트 | params | MACs | 엔진 크기 | Jetson p50 ms | img/s | 메모 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e10 | | | - | FP32 | | | | | | | | | | |
| e11 | | | - | FP32 | | | | | | | | | | |
| e12 | | | - | FP32 | | | | | | | | | | |

실행 명령 / 커밋 해시 (`git rev-parse --short HEAD`):

- e10: 
- e11: 
- e12: 
