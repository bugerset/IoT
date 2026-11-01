# 모든 도구가 공통으로 쓰는 "모델 불러오기".
# 팀원이 만든 모델 파일을 그대로 연결할 수 있게 해 주는 부분이다.
#
# --model 에 쓸 수 있는 값
#   1) 내장 이름           ex)resnet18 / mobilenetv2 / wrn28_10
#   2) 파일 경로:함수 이름   ex) my_model.py:build
#   3) 패키지.모듈:함수 이름  ex) mypkg.model:build
# 함수는 build(num_classes = 100) 형태로 호출되고 nn.Module 을 돌려줘야 한다.
#
# 주의: 모듈 이름이 폴더 이름이랑 겹치면 오류 뜰 수 있음
import importlib
import importlib.util
import os
import pickle
import sys
import torch
import torch.nn as nn
from models import build_model # <- __init__으로 빠르게 접근할 수 있음
from models.normalize import Normalize

# 이 프로젝트의 최상위 폴더 (여기의 부모 디렉터리)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# spec = "team_models/my_model.py:build"처럼 다른 모델을 사용하면 여기서 추출해줌
def _build_external_model(spec, num_classes):
    # "경로.py:함수" 를 파일 경로와 함수 이름으로 나눈다
    target, function_name = spec.rsplit(":", 1)

    # 패키지 형태 (mypkg.model:build) 는 그냥 import 하면 된다
    if not target.endswith(".py"):
        module = importlib.import_module(target)

        return getattr(module, function_name)(num_classes = num_classes)

    # 파일 형태 (my_model.py:build)
    path = os.path.abspath(target)
    folder = os.path.dirname(path)

    # 프로젝트의 utils / models 같은 이름과 겹치지 않도록 모듈 이름 앞에 ext_ 를 붙인다
    module_name = "ext_" + os.path.splitext(os.path.basename(path))[0]

    # 팀원 파일이 옆 파일을 import 할 수 있게 그 폴더를 잠깐 검색 경로에 추가한다
    modules_before = set(sys.modules)
    sys.path.insert(0, folder)

    try:
        module_spec = importlib.util.spec_from_file_location(module_name, path)
        module = importlib.util.module_from_spec(module_spec)
        sys.modules[module_name] = module
        module_spec.loader.exec_module(module)

        model = getattr(module, function_name)(num_classes = num_classes)
    finally:
        # 뒷정리: 검색 경로를 원래대로 돌리고, 이번에 새로 import 된 "그 폴더의" 모듈을 지운다.
        # 안 지우면 두 번째 외부 모델(예: teacher)이 첫 번째 모델 폴더의 같은 이름 파일을
        # 캐시에서 가져와서, 에러 없이 엉뚱한 구조가 만들어진다.
        sys.path.remove(folder)

        # 단, 모델 파일이 프로젝트 최상위 폴더이거나 그 상위 폴더에 있으면 utils / models 같은
        # "프로젝트 모듈"도 그 폴더 아래에 있어서 함께 지워진다. 그러면 같은 모듈이 두 번 만들어져서
        # 문제가 생기므로 이 경우에는 정리하지 않는다.
        # (외부 모델은 프로젝트와 겹치지 않는 별도 폴더에 두는 것을 권장)
        if folder != PROJECT_ROOT and not PROJECT_ROOT.startswith(folder + os.sep):
            for name in set(sys.modules) - modules_before:
                file = getattr(sys.modules[name], "__file__", None)

                if file is not None and os.path.abspath(file).startswith(folder + os.sep):
                    del sys.modules[name]

    return model

# 모델 가중치 불러오기
def _load_state(model, ckpt):
    # torch 2.6 부터 torch.load 의 기본값은 "숫자(가중치)만 읽는 안전 모드" 이다.
    # 일반 체크포인트(last.pt)는 숫자뿐이라 그대로 읽힌다.
    # 그런데 train/prune.py 의 구조적 pruning 결과는 레이어 클래스 정보(Conv2d 등)까지 담고 있어서
    # 안전 모드가 거부(UnpicklingError)한다. 이때만 전체 모드(weights_only = False)로 다시 읽는다.
    # 전체 모드는 파일 안의 코드가 실행될 수 있으므로, 우리 팀이 직접 만든 파일에만 쓴다.
    # (출처를 모르는 가중치 파일을 --ckpt 로 넘기지 말 것)
    try:
        state = torch.load(ckpt, map_location = "cpu")
    except pickle.UnpicklingError:
        state = torch.load(ckpt, map_location = "cpu", weights_only = False)

    # train/prune.py 의 구조적 pruning 결과: 채널 수가 바뀐 모델이라 구조부터 맞춰야 한다
    if "full_state_dict" in state:
        import torch_pruning as tp

        # --model 이 train/prune.py 때와 다르면 tp.load_state_dict 는 에러 없이 모델 구조를 이상하게 바꿔 버리고,
        # 나중에 처음 forward 할 때 엉뚱한 에러(예: no attribute 'layer1')가 난다.
        # 그래서 로드 직후에 더미 입력을 한 번 흘려서, 맞지 않으면 원인을 알려 주는 에러로 바꾼다.
        was_training = model.training

        try:
            tp.load_state_dict(model, state)

            # eval 모드로 흘려야 BatchNorm 의 통계가 더미 입력으로 오염되지 않는다
            model.eval()
            with torch.no_grad():
                model(torch.zeros(1, 3, 32, 32))
        except (AttributeError, KeyError, RuntimeError) as error:
            raise ValueError("pruning 체크포인트가 --model 과 맞지 않는다. "
                "train/prune.py 를 돌릴 때 쓴 --model 을 그대로 써야 한다.") from error
        finally:
            model.train(was_training)

        return

    # 체크포인트가 {"state_dict": ...} 처럼 한 겹 감싸여 있으면 벗겨낸다
    if "state_dict" in state:
        state = state["state_dict"]
    if "model_state_dict" in state:
        state = state["model_state_dict"]

    # DataParallel 로 저장하면 모든 키 앞에 "module." 이 붙어 있다
    clean_state = {}
    for key, value in state.items():
        if key.startswith("module."):
            key = key[len("module."):]
        clean_state[key] = value

    model.load_state_dict(clean_state)


# 체크포인트는 항상 "안쪽 모델"의 state_dict 이다 (Normalize 래퍼는 포함하지 않는다).
# 그래서 --normalize 를 켜든 끄든 같은 체크포인트를 쓸 수 있다
#       spec : 모델
#       ckpt : 학습된 가중치 불러오기
#       num_classes : CIFAR100이라 100개 고정
#       normalize : 정규화 적용 여부
def load_model(spec, ckpt = "", num_classes = 100, normalize = False):
    # 1) 모델 구조 만들기
    if ":" in spec:
        model = _build_external_model(spec, num_classes)
    else:
        model = build_model(spec, num_classes = num_classes)

    # 2) 학습된 가중치 넣기
    if ckpt:
        _load_state(model, ckpt)

    # 3) 정규화가 필요한 모델이면 앞에 Normalize 를 붙인다.
    #    우리 도구는 [0, 1] 입력을 주기 때문에, 이렇게 하면 모델이 기대하는 입력이 된다.
    #    [0, 1]이 기대하는 입력이 아님. 이를 정규화해서 전송해야함.
    #    정규화를 따로 여서 정의하겠다 하면, 내 모델은 이렇게 변함 : (1) Normalize[mean, std] -> (2) model[conv, fc]
    if normalize:
        model = nn.Sequential(Normalize(), model)

    return model

# --normalize=True였다면 "안쪽 모델"만 꺼내는 함수
def core_model(model, normalize):
    if normalize:
        return model[1]

    return model