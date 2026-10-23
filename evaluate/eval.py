# 평가 실행 파일.  python -m evaluate.eval [옵션]
#
# 하는 일: 모델(또는 ONNX 파일)의 clean 정확도와 변형(corruption) 정확도를 출력한다.
#
# 변형 정확도를 보는 방법 (둘 중 하나)
#   진짜 CIFAR-100-C : python -m evaluate.eval --download-c   (처음 한 번, 2.9GB)
#                      이후엔 ./datasets/CIFAR-100-C 가 있으면 자동으로 쓴다 (다른 곳에 뒀으면 --c-root 로 지정)
#   빠른 확인용       : python -m evaluate.eval --synthetic    (우리가 만든 변형, 점수가 낙관적으로 나옴)
#                      --synthetic 을 같이 주면 CIFAR-100-C 가 있어도 synthetic 이 우선한다
#
# 예
#   python -m evaluate.eval --model my_model.py:build --normalize --ckpt checkpoints/my/last.pt --synthetic
#   python -m evaluate.eval --onnx model_int8.onnx --synthetic       # 양자화한 ONNX 평가
import argparse
import os

from torch.utils.data import DataLoader

from data import cifar100
from data.cifar100c import download_cifar100c
from utils.device import device_setting
from utils.eval import evaluate, evaluate_c, evaluate_synthetic, summarize
from utils.load_model import load_model
from utils.ort_model import OrtModel
from utils.seed import set_seed


def main():
    parser = argparse.ArgumentParser()

    ### < 평가할 모델 > ###
    parser.add_argument("--seed", type = int, default = 845)
    parser.add_argument("--model", type = str, default = "resnet18", help = "내장 이름 또는 파일경로.py:함수이름")
    parser.add_argument("--ckpt", type = str, default = "", help = "가중치 파일 (비우면 랜덤 초기화)")
    parser.add_argument("--normalize", action = "store_true", default = False)
    parser.add_argument("--onnx", type = str, default = "", help = "torch 모델 대신 ONNX 파일(fp32 / int8)을 평가")

    ### < 데이터 > ###
    parser.add_argument("--data-root", type = str, default = "./datasets")
    parser.add_argument("--c-root", type = str, default = "./datasets/CIFAR-100-C")
    parser.add_argument("--c-n", type = int, default = 10000, help = "변형 강도마다 평가할 이미지 수 (줄이면 빨라짐)")
    parser.add_argument("--batch-size", type = int, default = 500)
    parser.add_argument("--download-c", action = "store_true", default = False, help = "CIFAR-100-C 다운로드 (2.9GB)")
    parser.add_argument("--synthetic", action = "store_true", default = False, help = "CIFAR-100-C 대신 우리가 만든 변형으로 평가")

    args = parser.parse_args()
    set_seed(args.seed, True)

    ### < 모델 준비 > ###
    if args.onnx:
        # ONNX Runtime 은 CPU 로 평가한다
        device = "cpu"
        model = OrtModel(args.onnx)
    else:
        device = device_setting()
        model = load_model(args.model, args.ckpt, normalize = args.normalize).to(device)
    print(f"Device => {device}")

    if args.download_c:
        download_cifar100c(args.data_root)

    ### < clean 정확도 > ###
    _, test_ds = cifar100.get_cifar100(root = args.data_root)
    test_loader = DataLoader(test_ds, batch_size = args.batch_size, shuffle = False)

    clean_acc = evaluate(model, test_loader, device)
    print(f"Clean acc: {clean_acc:.4f}")

    ### < 변형 정확도 > ###
    results = {}
    if args.synthetic:
        results = evaluate_synthetic(model, test_ds, device, args.batch_size)
    elif os.path.exists(args.c_root):
        results = evaluate_c(model, args.c_root, device, args.batch_size, args.c_n)
    else:
        print(f"{args.c_root} not found. Use --download-c (2.9GB) or --synthetic.")

    ### < 요약 > ###
    if results:
        print("Summary (mean over severities)")
        for key, value in summarize(results).items():
            print("  {:<12} {:.4f}".format(key, value))


if __name__ == "__main__":
    main()
