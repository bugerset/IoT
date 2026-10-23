# 내장 모델을 이름으로 만들어 주는 함수.
# 팀원이 만든 모델은 여기에 추가하지 않아도, --model 파일경로.py:함수이름 으로 바로 쓸 수 있다.
from models.mobilenetv2 import MobileNetV2
from models.resnet import ResNet18
from models.wideresnet import WideResNet


def build_model(name, num_classes = 100):
    if name == "resnet18":
        model = ResNet18(num_classes = num_classes)
    elif name == "mobilenetv2":
        model = MobileNetV2(num_classes = num_classes)
    elif name == "wrn28_10":
        model = WideResNet(depth = 28, widen = 10, num_classes = num_classes)
    else:
        # 이름을 잘못 쓰면 조용히 다른 모델이 만들어지지 않도록 바로 에러를 낸다
        raise ValueError(f"알 수 없는 모델 이름: {name!r}. "
            "resnet18 / mobilenetv2 / wrn28_10 중 하나이거나, 파일경로.py:함수이름 형태여야 한다.")

    return model
