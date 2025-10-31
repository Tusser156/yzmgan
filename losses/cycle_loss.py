"""
循环一致性损失
"""
import torch
import torch.nn as nn


class CycleConsistencyLoss(nn.Module):
    """循环一致性损失（L1损失）"""
    
    def __init__(self):
        super(CycleConsistencyLoss, self).__init__()
        self.criterion = nn.L1Loss()
    
    def forward(self, real_img, cycled_img):
        """
        计算循环一致性损失
        Args:
            real_img: 原始图像
            cycled_img: 循环后的图像
        Returns:
            loss: L1损失
        """
        return self.criterion(cycled_img, real_img)

