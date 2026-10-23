# CIFAR-100(32x32)용 ResNet-18.
# 원래 ResNet 은 224x224 ImageNet 용이라, 32x32 에 그대로 쓰면 앞부분에서 이미지가 너무 작아진다.
# 그래서 첫 레이어를 3x3 stride 1 로 바꾸고 maxpool 을 뺐다.
import torch.nn as nn
import torch.nn.functional as F

from models.normalize import Normalize


# 기본 블록: (3x3 conv - BN - ReLU - 3x3 conv - BN) 에 입력을 더하는 "skip connection"
class BasicBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride = 1):
        super(BasicBlock, self).__init__()

        # Conv1 (stride 가 2 면 가로세로가 절반으로 줄어든다)
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size = 3, stride = stride, padding = 1, bias = False)
        self.batch_norm1 = nn.BatchNorm2d(out_channels)

        # Conv2
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size = 3, stride = 1, padding = 1, bias = False)
        self.batch_norm2 = nn.BatchNorm2d(out_channels)

        # Shortcut: 입력과 출력의 모양이 같으면 그대로 더하고,
        #           다르면 1x1 conv 로 모양을 맞춰서 더한다
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size = 1, stride = stride, bias = False),
                nn.BatchNorm2d(out_channels))

    def forward(self, x):
        out = F.relu(self.batch_norm1(self.conv1(x)))
        out = self.batch_norm2(self.conv2(out))

        # skip connection: 변화량(out)에 원래 입력을 더한다
        out = out + self.shortcut(x)

        return F.relu(out)


class ResNet18(nn.Module):
    def __init__(self, num_classes = 100):
        super(ResNet18, self).__init__()

        self.normalize = Normalize()

        # Stem: 3x3 stride 1, maxpool 없음 (입력이 32x32 로 작기 때문)
        self.conv1 = nn.Conv2d(3, 64, kernel_size = 3, stride = 1, padding = 1, bias = False)
        self.batch_norm1 = nn.BatchNorm2d(64)

        # 블록 2개씩 4단계. 단계가 올라갈수록 채널은 2배, 가로세로는 절반
        #   layer1: 64ch  32x32
        #   layer2: 128ch 16x16
        #   layer3: 256ch  8x8
        #   layer4: 512ch  4x4
        self.layer1 = nn.Sequential(BasicBlock(64, 64, 1), BasicBlock(64, 64, 1))
        self.layer2 = nn.Sequential(BasicBlock(64, 128, 2), BasicBlock(128, 128, 1))
        self.layer3 = nn.Sequential(BasicBlock(128, 256, 2), BasicBlock(256, 256, 1))
        self.layer4 = nn.Sequential(BasicBlock(256, 512, 2), BasicBlock(512, 512, 1))

        # 분류기: 공간 전체를 평균내서 (B, 512) 로 만든 뒤 클래스 수만큼의 점수(logits)를 낸다
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Linear(512, num_classes)

    def forward(self, x):
        out = self.normalize(x)
        out = F.relu(self.batch_norm1(self.conv1(out)))

        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.layer4(out)

        out = self.avgpool(out).flatten(1)

        return self.fc(out)
