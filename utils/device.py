import torch


def to_device(obj, device):
    if isinstance(obj, (tuple, list)):
        return [o.to(device) for o in obj]
    return obj.to(device)


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
