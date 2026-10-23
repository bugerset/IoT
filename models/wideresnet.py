# WideResNet-28-10: CIFAR 용 기본 ResNet 의 채널 수(16 / 32 / 64)를 10배(160 / 320 / 640)로 넓힌 큰 모델 (36.5M 파라미터).
# (이 프로젝트의 resnet18 보다 10배 넓다는 뜻은 아니다)
# 정확하고 변형에도 강해서 teacher(지식 증류에서 가르치는 쪽) 후보로 쓴다.
# 너무 커서 Jetson 에 직접 올리지는 않는다.
import torch.nn as nn
import torch.nn.functional as F

from models.normalize import Normalize


# 블록: BN - ReLU - conv 순서의 "pre-activation" 구조 (WideResNet 논문 방식)
class WideBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super(WideBlock, self).__init__()

        self.batch_norm1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1, bias = False)

        self.batch_norm2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride = 1, padding = 1, bias = False)

        # 입력과 출력의 모양이 다를 때만 1x1 conv 로 맞춘다
        self.shortcut = None
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride, bias = False)

    def forward(self, x):
        out = F.relu(self.batch_norm1(x))

        # 모양이 같으면 원래 입력 x 를, 다르면 활성화를 거친 out 을 1x1 conv 로 변환해서 더한다
        if self.shortcut is None:
            shortcut = x
        else:
            shortcut = self.shortcut(out)

        out = self.conv1(out)
        out = self.conv2(F.relu(self.batch_norm2(out)))

        return out + shortcut


class WideResNet(nn.Module):
    # depth: 전체 깊이, widen: 폭 배수
    def __init__(self, depth = 28, widen = 10, num_classes = 100):
        super(WideResNet, self).__init__()

        # 깊이 28 이면 단계마다 블록 4개: (28 - 4) / 6
        blocks_per_group = (depth - 4) // 6
        widths = [16, 16 * widen, 32 * widen, 64 * widen]

        self.normalize = Normalize()
        self.conv1 = nn.Conv2d(3, widths[0], kernel_size = 3, stride = 1, padding = 1, bias = False)

        # 3단계: 채널은 16 -> 160 -> 320 -> 640 으로 넓어진다.
        #        가로세로는 block2, block3 에서만 절반이 된다 (32 -> 16 -> 8)
        self.block1 = self._make_group(widths[0], widths[1], blocks_per_group, 1)
        self.block2 = self._make_group(widths[1], widths[2], blocks_per_group, 2)
        self.block3 = self._make_group(widths[2], widths[3], blocks_per_group, 2)

        self.batch_norm = nn.BatchNorm2d(widths[3])
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(widths[3], num_classes)

    # 블록 n 개를 이어 붙인 단계를 만든다. 첫 블록만 채널 / 크기를 바꾼다.
    def _make_group(self, in_channels, out_channels, n, stride):
        layers = [WideBlock(in_channels, out_channels, stride)]

        for _ in range(n - 1):
            layers.append(WideBlock(out_channels, out_channels, 1))

        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(self.normalize(x))

        out = self.block1(out)
        out = self.block2(out)
        out = self.block3(out)

        out = F.relu(self.batch_norm(out))
        out = self.avgpool(out).flatten(1)

        return self.fc(out)
