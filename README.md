# Edge AI Toolkit (CIFAR-100, Jetson)

모델은 각자 만들고, **학습 → 경량화 → 변환 → 측정**은 이 도구를 같이 쓴다.
모든 코드에 한국어 주석이 있고, 각 파일 맨 위에 "무슨 파일인지 + 실행 예"가 적혀 있다.

## 1. 준비

```bash
pip install -r requirements.txt
```

## 2. 폴더

```
train/      학습, 가지치기      main.py(학습)  prune.py(pruning)
deploy/     변환, 양자화, 배포   export_onnx.py  quantize.py  build_engine.py
evaluate/   평가, 측정, 시연     eval.py(정확도)  bench.py(속도)  predict.py(시연용)
data/ models/ utils/            도구가 가져다 쓰는 부품 (직접 실행하지 않음)
results.md                      실험 결과 기록 표
```

**실행은 항상 프로젝트 최상위 폴더에서 `python -m 폴더.파일이름`** 이다. (`.py` 안 붙임)

```bash
python -m train.main --help
```

## 3. 내 모델 연결하기

1. `team_models/my_model.py` 같은 별도 폴더에 `build(num_classes = 100)` 함수를 만든다. 입력은 `(B,3,32,32)` 범위 0~1, 출력은 `(B,100)` 점수.
2. 명령에 `--model team_models/my_model.py:build` 를 붙인다.
3. 모델 안에 mean/std 정규화가 없으면 `--normalize` 도 붙인다.

(내장 모델 `resnet18`, `mobilenetv2`, `wrn28_10` 은 이름만 쓰면 된다.)

## 4. 실험은 이 순서로

```bash
# ① 학습                                   결과: checkpoints/e01/last.pt
python -m train.main --model resnet18 --name e01

# ② 정확도 확인 (처음 한 번만 CIFAR-100-C 2.9GB 를 받는다)
python -m evaluate.eval --download-c --model resnet18 --ckpt checkpoints/e01/last.pt

# ③ 작게 만들기 (선택)                       채널을 30% 줄이고 20 epoch 다시 학습
python -m train.prune --model resnet18 --ckpt checkpoints/e01/last.pt --ratio 0.3 --epoch 20 --kd --out checkpoints/e01_pruned.pt

# ④ ONNX 로 바꾸기
python -m deploy.export_onnx --model resnet18 --ckpt checkpoints/e01_pruned.pt --out model.onnx

# ⑤ INT8 로 줄이기
python -m deploy.quantize --onnx model.onnx --out model_int8.onnx

# ⑥ 속도 재기
python -m evaluate.bench --weights model_int8.onnx --batch-size 64

# ⑦ Jetson 에서 TensorRT 엔진 만들기
python -m deploy.build_engine --onnx model_int8.onnx --precision int8 --engine model_int8.engine
```

⑥의 속도는 **Jetson 에서 잰 것만** 의미가 있다. ⑦은 반드시 Jetson 에서 한다.

## 5. 실험할 때 지킬 것

- 한 번에 **하나만** 바꾼다. (예: AugMix 만 켜기)
- 돌린 뒤 바로 `results.md` 에 한 줄 적는다. 실행한 **명령**도 같이 적는다.
- 강건성 점수는 `--synthetic` 말고 **진짜 CIFAR-100-C** 로 잰다.

## 6. 시연 리허설

```bash
python -m data.make_fake_private --out ./fake_private --n 1000
time python -m evaluate.predict --data ./fake_private/images --weights model_int8.onnx
```

`pred.csv` 가 만들어지고, `time` 으로 전체 걸린 시간을 잰다.

## 더 자세히

옵션 설명, 실험 단계별 명령(KD, pruning 비교 등), Jetson 측정법, 주의할 점은 [`docs/details.md`](docs/details.md).
접근법과 일정은 `how.md`.
