# "가짜 비공개 셋" 만들기 (최종 시연 리허설용).
# 실제 비공개 데이터셋은 시연 때 공개되므로, 그 전에 evaluate/predict.py 를 처음부터 끝까지
# 시간 재면서 연습해 볼 수 있도록 비슷한 폴더 구조의 데이터를 만든다.
#
# 만들어지는 것
#   <out>/images/00000.png ...  : 일부는 원본, 나머지는 랜덤 변형(Noise / Blur / 밝기)
#   <out>/labels.csv            : 정답 (이미지 폴더와 따로 둔다 = 비공개 셋처럼 정답 없이 추론하는 연습)
#
# 실행 예:  python -m data.make_fake_private --out ./fake_private --n 1000
import argparse
import csv
import os
import random

import torch
from PIL import Image

from data import cifar100
from data.corruptions import CORRUPTIONS


def main():
    parser = argparse.ArgumentParser()

    ### < 기본 설정 > ###
    parser.add_argument("--seed", type = int, default = 845, help = "랜덤 시드")
    parser.add_argument("--data-root", type = str, default = "./datasets", help = "CIFAR-100 폴더 (없으면 다운로드)")
    parser.add_argument("--out", type = str, default = "./fake_private", help = "가짜 비공개 셋을 저장할 폴더")
    parser.add_argument("--n", type = int, default = 1000, help = "만들 이미지 수")
    parser.add_argument("--clean-ratio", type = float, default = 0.2, help = "변형하지 않고 원본 그대로 둘 비율")

    args = parser.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    _, test_ds = cifar100.get_cifar100(root = args.data_root)

    image_dir = os.path.join(args.out, "images")
    os.makedirs(image_dir, exist_ok = True)

    # test 셋에서 n 장을 무작위로 고른다
    indices = random.sample(range(len(test_ds)), args.n)
    corruption_names = list(CORRUPTIONS.keys())

    rows = []
    for i, idx in enumerate(indices):
        image, label = test_ds[idx]
        image = image.unsqueeze(0)

        # clean_ratio 보다 큰 값이 나오면 변형을 입힌다 (종류와 강도는 랜덤)
        if random.random() > args.clean_ratio:
            name = random.choice(corruption_names)
            severity = random.randint(1, 5)
            image = CORRUPTIONS[name](image, severity)

        # 실제 이미지 파일처럼 0~255 정수로 바꿔서 저장한다 (PNG 는 손실 없는 형식)
        array = (image[0] * 255).round().byte().permute(1, 2, 0).numpy()
        filename = f"{i:05d}.png"
        Image.fromarray(array).save(os.path.join(image_dir, filename))

        rows.append([filename, label])

    with open(os.path.join(args.out, "labels.csv"), "w", newline = "") as f:
        writer = csv.writer(f)
        writer.writerow(["filename", "label"])
        writer.writerows(rows)

    print(f"Saved {args.n} images => {image_dir}")


if __name__ == "__main__":
    main()
