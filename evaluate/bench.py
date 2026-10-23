# 추론 속도 측정 실행 파일.  python -m evaluate.bench [옵션]
#
# 측정 방법 (Jetson 에서도 같은 방식으로 재야 숫자를 비교할 수 있다)
#   1) warm-up 을 먼저 돌린다: 처음 몇 번은 초기화 때문에 느려서 측정에서 뺀다
#   2) 그다음 iters 번을 하나씩 재서 mean / p50 / p95 를 구한다
#      (p95 = 느린 쪽 5% 를 제외한 최악 값. 평균에는 안 드러나는 "가끔 느려지는" 현상을 본다)
#   3) throughput(img/s) = 배치 크기 / 평균 시간
#
# 예
#   python -m evaluate.bench --model my_model.py:build --normalize --weights checkpoints/my/last.pt
#   python -m evaluate.bench --weights model_int8.onnx --batch-size 64
import argparse
import os
import time

import numpy as np
import torch

from utils.device import device_setting
from utils.load_model import load_model


# GPU 연산은 비동기라서 끝날 때까지 기다려야 정확한 시간이 재진다
def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


def main():
    parser = argparse.ArgumentParser()

    ### < 측정할 모델 > ###
    parser.add_argument("--model", type = str, default = "resnet18", help = "내장 이름 또는 파일경로.py:함수이름 (--weights 가 .onnx 이면 사용 안 함)")
    parser.add_argument("--normalize", action = "store_true", default = False)
    parser.add_argument("--weights", type = str, default = "", help = ".pt 가중치 또는 .onnx 파일 (비우면 랜덤 가중치로 속도만 측정)")
    parser.add_argument("--batch-size", type = int, default = 1)

    ### < 측정 방법 > ###
    parser.add_argument("--warmup", type = int, default = 50)
    parser.add_argument("--iters", type = int, default = 200)

    args = parser.parse_args()

    # 입력은 랜덤 이미지: 속도에는 입력 값이 영향을 주지 않는다
    x_np = np.random.rand(args.batch_size, 3, 32, 32).astype(np.float32)

    ### < 모델 준비: ONNX 또는 PyTorch > ###
    if args.weights.endswith(".onnx"):
        import onnxruntime as ort

        # 이 컴퓨터에서 쓸 수 있는 장치를 TensorRT > CUDA > CPU 우선순위로 모두 넘긴다.
        # ONNX Runtime 이 연산마다 앞쪽부터 시도하고, 지원하지 않으면 다음 것으로 넘어간다.
        providers = []
        for name in ["TensorrtExecutionProvider", "CUDAExecutionProvider", "CPUExecutionProvider"]:
            if name in ort.get_available_providers():
                providers.append(name)

        session = ort.InferenceSession(args.weights, providers = providers)
        print(f"Backend => onnxruntime {session.get_providers()}")

        device = "cpu"
        input_name = session.get_inputs()[0].name
        params = None

        def run():
            return session.run(None, {input_name: x_np})
    else:
        device = device_setting()
        print(f"Backend => torch {device}")

        model = load_model(args.model, args.weights, normalize = args.normalize)
        model = model.to(device).eval()

        x = torch.from_numpy(x_np).to(device)
        params = sum(p.numel() for p in model.parameters())

        def run():
            return model(x)

    ### < 측정 > ###
    with torch.no_grad():
        # warm-up (측정에 포함하지 않는다)
        for _ in range(args.warmup):
            run()
        sync(device)

        # 한 번씩 시간을 잰다 (ms 단위)
        times = []
        for _ in range(args.iters):
            start = time.perf_counter()
            run()
            sync(device)
            times.append((time.perf_counter() - start) * 1000)

    times = np.array(times)

    ### < 결과 > ###
    if params is not None:
        print(f"Params: {params / 1e6:.2f}M")
    if args.weights:
        print(f"File size: {os.path.getsize(args.weights) / 1e6:.2f}MB")

    mean_ms = times.mean()
    p50_ms = np.percentile(times, 50)
    p95_ms = np.percentile(times, 95)
    print(f"Batch {args.batch_size} | mean {mean_ms:.2f}ms | p50 {p50_ms:.2f}ms | p95 {p95_ms:.2f}ms")
    print(f"Throughput: {args.batch_size * 1000 / mean_ms:.1f} img/s")


if __name__ == "__main__":
    main()
