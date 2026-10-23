# CIFAR-100(32x32)용 MobileNetV2: 연산량이 적은 가벼운 모델 (2.4M 파라미터).
# Jetson 에 올릴 student 후보다.
#
# 핵심 아이디어: "depthwise separable convolution"
#   일반 3x3 conv 를 (채널별로 따로 거는 3x3 depthwise) + (채널을 섞는 1x1 pointwise) 로 쪼개서
#   곱셈 횟수를 크게 줄인다.
import torch.nn as nn
import torch.nn.functional as F

from models.normalize import Normalize


# Inverted residual 블록: 채널을 "넓혔다(expand) -> depthwise -> 다시 좁힌다(project)"
class Block(nn.Module):
    def __init__(self, in_channels, out_channels, expansion, stride):
        super(Block, self).__init__()

        self.stride = stride
        mid_channels = in_channels * expansion

        # Expand: 1x1 conv 로 채널을 expansion 배로 넓힌다
        self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size = 1, bias = False)
        self.batch_norm1 = nn.BatchNorm2d(mid_channels)

        # Depthwise: groups = 채널 수 이므로 채널마다 따로 3x3 을 건다
        self.conv2 = nn.Conv2d(mid_channels, mid_channels, kernel_size = 3, stride = stride, padding = 1,
            groups = mid_channels, bias = False)
        self.batch_norm2 = nn.BatchNorm2d(mid_channels)

        # Project: 1x1 conv 로 다시 좁힌다. 활성화 함수를 쓰지 않는 "linear bottleneck"
        self.conv3 = nn.Conv2d(mid_channels, out_channels, kernel_size = 1, bias = False)
        self.batch_norm3 = nn.BatchNorm2d(out_channels)

        # Shortcut: stride 1 일 때만 입력을 더한다. 채널 수가 다르면 1x1 conv 로 맞춘다.
        self.shortcut = nn.Sequential()
        if stride == 1 and in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, bias = False),
                nn.BatchNorm2d(out_channels))

    def forward(self, x):
        out = F.relu6(self.batch_norm1(self.conv1(x)))
        out = F.relu6(self.batch_norm2(self.conv2(out)))
        out = self.batch_norm3(self.conv3(out))

        if self.stride == 1:
            out = out + self.shortcut(x)

        return out


# 각 단계 설정: (expansion, 출력 채널, 블록 수, 첫 블록의 stride)
# 원래 MobileNetV2 는 224x224 용이라 stem(conv1)과 24채널 단계의 stride 가 2 인데,
# 32x32 에서는 둘 다 1 로 줄였다 (stem 은 아래 __init__ 에 있다)
CFG = [(1, 16, 1, 1),
    (6, 24, 2, 1),
    (6, 32, 3, 2),
    (6, 64, 4, 2),
    (6, 96, 3, 1),
    (6, 160, 3, 2),
    (6, 320, 1, 1)]


class MobileNetV2(nn.Module):
    def __init__(self, num_classes = 100):
        super(MobileNetV2, self).__init__()

        self.normalize = Normalize()

        # Stem
        self.conv1 = nn.Conv2d(3, 32, kernel_size = 3, stride = 1, padding = 1, bias = False)
        self.batch_norm1 = nn.BatchNorm2d(32)

        # CFG 표대로 블록들을 만든다
        layers = []
        in_channels = 32
        for expansion, out_channels, num_blocks, stride in CFG:
            for i in range(num_blocks):
                # 단계의 첫 블록만 stride 를 쓰고, 나머지는 1
                if i == 0:
                    block_stride = stride
                else:
                    block_stride = 1

                layers.append(Block(in_channels, out_channels, expansion, block_stride))
                in_channels = out_channels
        self.layers = nn.Sequential(*layers)

        # 마지막 1x1 conv 로 채널을 1280 까지 넓힌 뒤 분류
        self.conv2 = nn.Conv2d(320, 1280, kernel_size = 1, bias = False)
        self.batch_norm2 = nn.BatchNorm2d(1280)

        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(1280, num_classes)

    def forward(self, x):
        out = self.normalize(x)
        out = F.relu6(self.batch_norm1(self.conv1(out)))

        out = self.layers(out)

        out = F.relu6(self.batch_norm2(self.conv2(out)))
        out = self.avgpool(out).flatten(1)

        return self.fc(out)
