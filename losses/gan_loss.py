"""
GAN损失函数
"""
import torch
import torch.nn as nn


class GANLoss(nn.Module):
    """GAN损失函数（LSGAN）"""
    
    def __init__(self, target_real_label=1.0, target_fake_label=0.0):
        super(GANLoss, self).__init__()
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        self.loss = nn.MSELoss()
    
    def __call__(self, prediction, target_is_real):
        """计算损失"""
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        
        target_tensor = target_tensor.expand_as(prediction)
        loss = self.loss(prediction, target_tensor)
        return loss

