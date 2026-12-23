import os
import random

import numpy as np
import torch


def set_seed(seed=None):
    if seed is None:
        seed = int(os.environ.get("SEED", "42"))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    os.environ["SEED"] = str(seed)
    return seed
