"""
设备工具函数
支持CUDA、MPS（Mac GPU）和CPU
"""
import torch


def get_device(device_name=None):
    """
    获取最佳可用设备
    Args:
        device_name: 指定设备名称 ('cuda', 'mps', 'cpu')，如果为None则自动选择
    Returns:
        torch.device对象
    """
    if device_name is not None:
        if device_name == 'cuda' and torch.cuda.is_available():
            return torch.device('cuda')
        elif device_name == 'mps' and torch.backends.mps.is_available():
            return torch.device('mps')
        else:
            return torch.device('cpu')
    
    # 自动选择设备：优先CUDA，然后MPS，最后CPU
    if torch.cuda.is_available():
        return torch.device('cuda')
    elif torch.backends.mps.is_available():
        return torch.device('mps')
    else:
        return torch.device('cpu')


def to_device(tensor_or_model, device):
    """
    将张量或模型移动到指定设备
    兼容MPS设备
    """
    if isinstance(device, str):
        device = torch.device(device)
    return tensor_or_model.to(device)


def is_mps_device(device):
    """检查是否为MPS设备"""
    if isinstance(device, torch.device):
        return device.type == 'mps'
    return False


def get_device_string(device):
    """获取设备字符串描述"""
    if isinstance(device, torch.device):
        if device.type == 'cuda':
            return f'CUDA (GPU {device.index})'
        elif device.type == 'mps':
            return 'MPS (Apple Silicon GPU)'
        else:
            return 'CPU'
    return str(device)

