# 이미지 폴더 전체를 추론해서 CSV 로 저장하는 실행 파일. (최종 시연에서 쓸 "한 줄 실행" 스크립트)
#   python -m evaluate.predict --data /path/to/images --weights model.onnx --out pred.csv
#
# 시연에서는 데이터 공개 시점부터 시간을 재므로, 당일에 코드를 고치지 않고 이 한 줄로 끝나야 한다.
# 처리 중에 장수 / 경과 시간 / img/s 를 출력하고, 마지막에 Total(추론 루프 시간)을 출력한다.
# 주의: Total 에는 파이썬 시작 / import / 모델 로드 / CSV 저장 시간이 빠져 있다.
#       시연 전체 시간은 `time python -m evaluate.predict ...` 로 따로 재 보자.
#
# 입력 규칙: 폴더 안의 png / jpg / jpeg / bmp 파일(대소문자 무관)을 파일 이름순으로 처리한다 (하위 폴더는 보지 않는다).
#            32x32 가 아니면 32x32 로 크기를 맞춘다 (bilinear 보간. 작으면 키우고 크면 줄인다).
# 출력 규칙: pred.csv  (filename, pred)  pred 는 0~99 클래스 번호.
import argparse
import csv
import os
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from utils.device import device_setting
from utils.load_model import load_model

EXTENSIONS = (".png", ".jpg", ".jpeg", ".bmp")


# 폴더의 이미지를 하나씩 읽어서 텐서로 돌려주는 데이터셋
class ImageFolder(Dataset):
    def __init__(self, root):
        self.root = root

        # 이미지 파일만 골라서 이름순으로 정렬 (순서가 항상 같아야 결과를 다시 맞춰볼 수 있다)
        self.files = []
        for filename in sorted(os.listdir(root)):
            if filename.lower().endswith(EXTENSIONS):
                self.files.append(filename)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(os.path.join(self.root, self.files[idx])).convert("RGB")

        if img.size != (32, 32):
            img = img.resize((32, 32), Image.BILINEAR)

        # (높이, 너비, 채널) uint8 0~255  ->  (채널, 높이, 너비) float 0~1
        # mean/std 정규화는 모델 쪽 몫이다 (내장 모델은 안에 들어 있고, 팀원 모델은 --normalize).
        # 그래서 여기서는 0~1 로만 맞춘다.
        array = np.asarray(img).copy()
        x = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0

        # idx 를 같이 돌려줘서, 배치가 섞여 나와도 결과를 원래 위치에 넣을 수 있게 한다
        return x, idx


def main():
    parser = argparse.ArgumentParser()

    ### < 입출력 > ###
    parser.add_argument("--data", type = str, required = True, help = "이미지가 들어 있는 폴더")
    parser.add_argument("--weights", type = str, default = "./checkpoints/resnet18/last.pt", help = ".pt 가중치 또는 .onnx 파일")
    parser.add_argument("--model", type = str, default = "resnet18", help = "내장 이름 또는 파일경로.py:함수이름 (.pt 일 때만 사용)")
    parser.add_argument("--normalize", action = "store_true", default = False)
    parser.add_argument("--out", type = str, default = "pred.csv")
    parser.add_argument("--labels", type = str, default = "", help = "정답 labels.csv (filename,label). 주면 정확도도 출력")

    ### < 추론 설정 > ###
    parser.add_argument("--batch-size", type = int, default = 256)
    parser.add_argument("--num-workers", type = int, default = 0,
        help = "32x32 작은 이미지는 0 이 더 빠르다 (워커 시작/종료에 몇 초가 든다)")
    parser.add_argument("--tta", action = "store_true", default = False,
        help = "좌우 반전한 이미지의 예측을 평균내서 정확도를 높인다 (시간은 2배)")

    args = parser.parse_args()

    # 폴더 자체가 없을 때도 긴 에러 대신 한 줄로 알려 준다
    if not os.path.isdir(args.data):
        raise SystemExit(f"Folder not found: {args.data}")

    dataset = ImageFolder(args.data)

    # 폴더 경로가 틀렸거나 이미지가 하위 폴더에 있으면 빈 결과가 조용히 저장되는 것을 막는다
    if len(dataset) == 0:
        raise SystemExit(f"No images found in {args.data} (하위 폴더는 보지 않는다)")

    loader = DataLoader(dataset, batch_size = args.batch_size, shuffle = False, num_workers = args.num_workers)
    print(f"Images => {len(dataset)}")

    ### < 추론 함수 준비: ONNX 또는 PyTorch > ###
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

        input_name = session.get_inputs()[0].name

        def infer(x):
            return session.run(None, {input_name: x.numpy()})[0]
    else:
        device = device_setting()
        print(f"Backend => torch {device}")

        model = load_model(args.model, args.weights, normalize = args.normalize)
        model = model.to(device).eval()

        def infer(x):
            with torch.no_grad():
                return model(x.to(device)).cpu().numpy()

    ### < 추론 > ###
    preds = np.zeros(len(dataset), dtype = np.int64)
    done = 0
    start = time.perf_counter()

    for step, (x, idx) in enumerate(loader):
        logits = infer(x)

        # TTA: 좌우 반전(마지막 차원 = 너비)한 이미지의 logits 를 더한다
        if args.tta:
            logits = logits + infer(torch.flip(x, dims = [3]))

        # 가장 점수가 높은 클래스가 예측값
        preds[idx.numpy()] = logits.argmax(axis = 1)
        done += x.shape[0]

        # 10배치마다, 그리고 마지막 배치에서 진행 상황 출력
        if step % 10 == 0 or done == len(dataset):
            elapsed = time.perf_counter() - start
            print(f"{done}/{len(dataset)} | {elapsed:.2f}s | {done / elapsed:.1f} img/s")

    total = time.perf_counter() - start
    print(f"Total: {total:.2f}s")

    ### < 저장 > ###
    with open(args.out, "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "pred"])

        for name, pred in zip(dataset.files, preds):
            writer.writerow([name, int(pred)])
    print(f"Saved => {args.out}")

    ### < 정답이 있으면 정확도 출력 > ###
    if args.labels:
        labels = {}
        with open(args.labels) as f:
            for row in csv.DictReader(f):
                labels[row["filename"]] = int(row["label"])

        correct = 0
        for name, pred in zip(dataset.files, preds):
            if labels[name] == pred:
                correct += 1

        print(f"Accuracy: {correct / len(dataset):.4f}")


if __name__ == "__main__":
    main()
