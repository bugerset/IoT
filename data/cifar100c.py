# CIFAR-100-C: CIFAR-100 test 셋(10,000장)에 흔한 이미지 변형을 가한 강건성 벤치마크.
# (Hendrycks & Dietterich, ICLR 2019)  학습용이 아니라 "평가 전용" 이다.
#
# 파일 구성 (Zenodo 배포본)
#   변형이름.npy : (50000, 32, 32, 3) uint8.  강도 1~5 단계 x 10,000장이 순서대로 들어 있다
#   labels.npy   : (50000,) 정답.  test 정답 10,000개가 강도 5단계만큼 반복돼 있다 (내용은 같다).
#                  그래서 이미지와 같은 start:start+n 방식으로 잘라서 쓴다
import os
import tarfile
import urllib.request

import numpy as np
import torch

URL = "https://zenodo.org/records/3555552/files/CIFAR-100-C.tar?download=1"

# 벤치마크 본체 15종
CORRUPTIONS_MAIN = ["gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression"]

# 배포본에 같이 들어 있는 참고용 4종
CORRUPTIONS_EXTRA = ["speckle_noise", "gaussian_blur", "spatter", "saturate"]

# 과제에 공지된 변형(Noise, Blur, 밝기)에 해당하는 것들을 묶은 표. 결과 요약에 쓴다. (이거는 변경될 확률이 높음, 후에 어떤 변형인지 나오면 그때 수정하자)
GROUPS = {
    "noise": ["gaussian_noise", "shot_noise", "impulse_noise"],
    "blur": ["defocus_blur", "motion_blur", "gaussian_blur"],
    "brightness": ["brightness", "contrast"],
}

# 강도 하나당 이미지 수
PER_SEVERITY = 10000

# 약 2.9GB 를 받는다. 이미 받았으면 다시 받지 않고 압축만 푼다.
def download_cifar100c(root):
    os.makedirs(root, exist_ok = True)
    tar_path = os.path.join(root, "CIFAR-100-C.tar")

    if not os.path.exists(tar_path):
        print("Downloading CIFAR-100-C (about 2.9GB) => {}".format(tar_path))
        urllib.request.urlretrieve(URL, tar_path)

    # filter="data": 압축 파일 안에 위험한 경로가 있어도 밖으로 풀리지 않게 막는다
    with tarfile.open(tar_path) as tar:
        tar.extractall(root, filter = "data")


# 변형 하나를 불러온다.
#   n : 강도마다 앞에서부터 몇 장을 쓸지 (빠른 확인용으로 줄일 수 있다)
# 돌려주는 값: 이미지 (5, n, 3, 32, 32) 는 [0, 1] float, 정답 (5, n)
def load_cifar100c(c_root, name, n = PER_SEVERITY):
    data = np.load(os.path.join(c_root, name + ".npy"))
    labels = np.load(os.path.join(c_root, "labels.npy"))

    images_per_severity = []
    labels_per_severity = []

    for severity in range(5):
        start = severity * PER_SEVERITY

        # (n, 32, 32, 3) uint8 -> (n, 3, 32, 32) float [0, 1]
        images = torch.from_numpy(data[start:start + n])
        images = images.permute(0, 3, 1, 2).float() / 255.0

        images_per_severity.append(images)
        labels_per_severity.append(torch.from_numpy(labels[start:start + n]).long())

    return torch.stack(images_per_severity), torch.stack(labels_per_severity)
