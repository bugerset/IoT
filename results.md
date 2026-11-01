# 실험 기록

모든 실험에 seed, 커밋 해시, 실행 명령을 남긴다.

| id | 모델 | 학습 기법 | 경량화 | 정밀도 | clean acc | C 평균 | 공지3종 | params | MACs | 엔진 크기 | Jetson p50 ms | img/s | 메모 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| e01 | ResNet-18 | 기본 aug | - | FP32 | 0.7466 | 0.4618 | 0.4586 | 11.22M | 0.56G |  |  |  | baseline (30 epoch). C 평균 = 본체 15종(main_mean), 공지3종 = noise 0.2554 / blur 0.5103 / brightness 0.6100 의 평균 |
| e02 | ResNet-18 | noise-aug 0.5 | - | FP32 | 0.7274 | 0.6455 | 0.6849 | 11.22M | 0.56G |  |  |  | e01 대비 noise-aug 만 켬 (30 epoch). train loss 0.2868. 공지3종 = noise 0.6777 / blur 0.6983 / brightness 0.6787 의 평균 |
| e03 | ResNet-18 | noise-aug 0.5 + AugMix | - | FP32 | 0.7217 | 0.6701 | 0.6963 | 11.22M | 0.56G |  |  |  | e02 대비 AugMix 만 추가 (30 epoch). 공지3종 = noise 0.6886 / blur 0.7046 / brightness 0.6959 의 평균. train loss 0.8082 (JSD 항 포함이라 e02 와 직접 비교 불가). epoch당 약 3분 26초 (e02 는 약 1분) |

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
