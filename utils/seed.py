# 실험 재현성을 위한 시드 고정.
# 같은 시드로 돌리면 같은 결과가 나와야 팀원끼리 숫자를 비교할 수 있다.
import os
import random

import numpy as np
import torch


def set_seed(seed = 845, deterministic: bool = True):
    # 파이썬 / numpy / torch 가 각자 따로 난수를 쓰기 때문에 전부 고정해야 한다
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    # GPU 연산 중 같은 입력에도 결과가 미세하게 달라질 수 있는 최적화를 꺼서 결과를 고정한다.
    # (조금 느려질 수 있다)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
