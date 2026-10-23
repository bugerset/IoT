# PyTorch 모델을 ONNX 로 변환하는 실행 파일.  python -m deploy.export_onnx [옵션]
#
# ONNX 는 TensorRT / ONNX Runtime 이 읽는 "모델 교환 형식"이다. Jetson 배포의 첫 단계.
# 변환한 뒤, 같은 입력에서 PyTorch 와 ONNX 의 결과가 같은지 바로 확인한다.
# (경험상 top-1 일치율이 99% 이상이면 다음 단계로 간다. 이 기준을 스크립트가 자동으로 검사하지는 않고,
#  일치율 숫자만 출력한다)
#
# 예
#   python -m deploy.export_onnx --model my_model.py:build --normalize --ckpt checkpoints/my/last.pt --out model.onnx
import argparse

import numpy as np
import onnxruntime as ort
import torch

from data import cifar100
from utils.load_model import load_model


def main():
    parser = argparse.ArgumentParser()

    ### < 변환할 모델 > ###
    parser.add_argument("--model", type = str, default = "resnet18", help = "내장 이름 또는 파일경로.py:함수이름")
    parser.add_argument("--ckpt", type = str, default = "", help = "가중치 파일 (pruning 한 체크포인트도 그대로 가능)")
    parser.add_argument("--normalize", action = "store_true", default = False)

    ### < 변환 설정 > ###
    parser.add_argument("--out", type = str, default = "model.onnx")
    parser.add_argument("--opset", type = int, default = 17, help = "ONNX 연산자 버전")
    parser.add_argument("--dynamic-batch", action = "store_true", default = True,
        help = "배치 크기를 바꿔가며 쓸 수 있게 한다 (기본)")
    parser.add_argument("--no-dynamic-batch", action = "store_false", dest = "dynamic_batch",
        help = "배치 크기를 --batch-size 로 고정")
    parser.add_argument("--batch-size", type = int, default = 1, help = "변환용 더미 입력 / 고정 배치 크기")

    ### < 일치 확인 > ###
    parser.add_argument("--data-root", type = str, default = "./datasets")
    parser.add_argument("--check-n", type = int, default = 100, help = "PyTorch 와 비교할 test 이미지 수")

    args = parser.parse_args()

    model = load_model(args.model, args.ckpt, normalize = args.normalize)
    model.eval()

    ### < 변환 > ###
    # 입력은 [0, 1] 범위 RGB (B, 3, 32, 32). 여기서 따로 정규화하지 않는다.
    # mean/std 정규화는 모델 안에 들어 있다 (내장 모델은 원래, 팀원 모델은 --normalize 로 붙인다).
    dummy = torch.zeros(args.batch_size, 3, 32, 32)

    # dynamic_axes: 입력(images)과 출력(logits)의 0번 축(배치)에 "batch" 라는 이름을 붙여 크기를 고정하지 않는다.
    #   안 붙이면 변환할 때 쓴 더미 입력의 배치 크기(--batch-size)로 굳어져서,
    #   다른 배치로 추론하면 ONNX Runtime / TensorRT 가 shape 에러를 낸다. (나머지 축 3, 32, 32 는 항상 고정)
    # --no-dynamic-batch 이면 None 이라 배치가 고정되고, 아래 일치 확인도 그 배치의 배수 장수로 맞춘다.
    if args.dynamic_batch:
        dynamic_axes = {"images": {0: "batch"}, "logits": {0: "batch"}}
    else:
        dynamic_axes = None

    torch.onnx.export(model, dummy, args.out,
        input_names = ["images"],
        output_names = ["logits"],
        dynamic_axes = dynamic_axes,
        opset_version = args.opset)
    print(f"Saved => {args.out}")

    ### < PyTorch 와 ONNX 결과 비교 > ###
    # 배치를 고정한 모델은 그 배치 크기로만 실행할 수 있어서, 비교 장수를 배치 크기의 배수로 맞춘다
    if args.dynamic_batch:
        step = args.check_n
        check_n = args.check_n
    else:
        step = args.batch_size
        check_n = max(step, args.check_n // step * step)

    _, test_ds = cifar100.get_cifar100(root = args.data_root)
    images = torch.stack([test_ds[i][0] for i in range(check_n)])

    session = ort.InferenceSession(args.out, providers = ["CPUExecutionProvider"])

    torch_logits = []
    onnx_logits = []
    for start in range(0, check_n, step):
        batch = images[start:start + step]

        with torch.no_grad():
            torch_logits.append(model(batch).numpy())
        onnx_logits.append(session.run(["logits"], {"images": batch.numpy()})[0])

    torch_logits = np.concatenate(torch_logits)
    onnx_logits = np.concatenate(onnx_logits)

    # top-1 일치율: 두 모델이 같은 클래스를 고른 비율
    match = (torch_logits.argmax(1) == onnx_logits.argmax(1)).mean()
    max_diff = np.abs(torch_logits - onnx_logits).max()
    print(f"Top-1 match: {match * 100:.2f}% | Max logit diff: {max_diff:.2e} (N = {len(torch_logits)})")


if __name__ == "__main__":
    main()
