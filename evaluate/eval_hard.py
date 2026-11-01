# "어려운 평가 세트" 정확도 측정.  data/make_hard_set.py 로 만든 세트를 읽어서 종류별 / 변형별 정확도를 출력한다.
#
# 출력
#   1) 전체 정확도
#   2) 종류(tier)별 정확도: clean / announced / official / new / composite
#   3) 변형 이름별 정확도 (약한 순서). 겹친 변형(composite)은 겹친 개수(2개 / 3개)별로 묶는다
#
# 실행 예
#   python -m evaluate.eval_hard --model resnet18 --ckpt checkpoints/e03/last.pt --data ./hard_set
#   python -m evaluate.eval_hard --onnx model_int8.onnx --data ./hard_set
import argparse
import csv
import os
from collections import defaultdict

import numpy as np
import torch
from PIL import Image

from utils.device import device_setting
from utils.load_model import load_model
from utils.ort_model import OrtModel


# 변형 이름별로 묶기 위한 이름표. 예) "official:fog@4" -> "official:fog",  "composite:a@2+b@3" -> "composite(2개)"
def group_name(tier, recipe):
    if tier == "clean":
        return "clean"

    body = recipe.split(":", 1)[1]

    if tier == "composite":
        return f"composite({len(body.split('+'))}개)"

    return f"{tier}:{body.split('@')[0]}"


def main():
    parser = argparse.ArgumentParser()

    ### < 모델 > ###
    parser.add_argument("--model", type = str, default = "resnet18", help = "내장 이름 또는 파일경로.py:함수이름")
    parser.add_argument("--ckpt", type = str, default = "", help = "학습된 가중치")
    parser.add_argument("--normalize", action = "store_true", default = False)
    parser.add_argument("--onnx", type = str, default = "", help = "주면 --model / --ckpt 대신 이 ONNX 파일로 평가")

    ### < 데이터 > ###
    parser.add_argument("--data", type = str, default = "./hard_set", help = "make_hard_set.py 가 만든 폴더")
    parser.add_argument("--batch-size", type = int, default = 500)
    parser.add_argument("--top", type = int, default = 10, help = "약한 변형을 몇 개까지 보여줄지")

    args = parser.parse_args()

    if args.onnx:
        device = "cpu"
        model = OrtModel(args.onnx)
    else:
        device = device_setting()
        model = load_model(args.model, args.ckpt, normalize = args.normalize).to(device).eval()
    print(f"Device => {device}")

    # 정답과 변형 기록을 읽는다 (파일 이름 -> 값)
    labels = {}
    with open(os.path.join(args.data, "labels.csv")) as f:
        for row in csv.DictReader(f):
            labels[row["filename"]] = int(row["label"])

    meta = {}
    with open(os.path.join(args.data, "meta.csv")) as f:
        for row in csv.DictReader(f):
            meta[row["filename"]] = (row["tier"], row["recipe"])

    filenames = sorted(labels)

    # 이미지를 전부 읽어서 (N, 3, 32, 32) 0~1 텐서로 만든다 (10000장이면 약 120MB)
    images = []
    for name in filenames:
        array = np.asarray(Image.open(os.path.join(args.data, "images", name)).convert("RGB")).copy()
        images.append(torch.from_numpy(array).permute(2, 0, 1))
    images = torch.stack(images).float() / 255.0

    # 배치 단위로 추론해서 맞았는지(True / False)를 모은다
    correct = []
    with torch.no_grad():
        for start in range(0, len(images), args.batch_size):
            batch = images[start:start + args.batch_size].to(device)
            pred = model(batch).argmax(dim = 1).cpu()
            truth = torch.tensor([labels[name] for name in filenames[start:start + args.batch_size]])
            correct.extend((pred == truth).tolist())

    # 종류별 / 변형별로 모은다
    by_tier = defaultdict(list)
    by_group = defaultdict(list)
    for name, ok in zip(filenames, correct):
        tier, recipe = meta[name]
        by_tier[tier].append(ok)
        by_group[group_name(tier, recipe)].append(ok)

    print(f"\nHard set accuracy: {np.mean(correct):.4f}  ({len(correct)}장)")

    print("\n종류별 (tier)")
    for tier in ["clean", "announced", "official", "new", "composite"]:
        if tier in by_tier:
            print(f"  {tier:10s} {np.mean(by_tier[tier]):.4f}  ({len(by_tier[tier])}장)")

    print(f"\n약한 변형 하위 {args.top}개")
    ranked = sorted(by_group.items(), key = lambda item: np.mean(item[1]))
    for name, oks in ranked[:args.top]:
        print(f"  {name:28s} {np.mean(oks):.4f}  ({len(oks)}장)")


if __name__ == "__main__":
    main()
