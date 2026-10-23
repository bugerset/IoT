# 입력 정규화(mean/std)를 "모델 안의 첫 레이어"로 만든 것.
#
# 왜 모델 안에 넣나?
#   ONNX / TensorRT 로 배포할 때 입력 전처리가 학습 때와 어긋나는 게 흔한 버그다.
#   정규화를 모델 안에 넣으면 배포 모델의 입력이 항상 [0, 1] 범위 RGB 로 같아서
#   Jetson 쪽에서 mean/std 를 따로 신경 쓸 필요가 없다.
import torch
import torch.nn as nn

# CIFAR-100 학습 이미지의 채널별(R, G, B) 평균과 표준편차
MEAN = (0.5071, 0.4865, 0.4409)
STD = (0.2673, 0.2564, 0.2762)


class Normalize(nn.Module):
    def __init__(self):
        super(Normalize, self).__init__()

        # buffer: 학습되지는 않지만 모델과 함께 저장 / 이동(.to(device)) 되는 값
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward(self, x):
        return (x - self.mean) / self.std
