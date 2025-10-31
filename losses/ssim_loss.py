"""
SSIM损失函数
用于增加图片的对比度以及亮度的一致性
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SSIMLoss(nn.Module):
    """结构相似性指数（SSIM）损失函数"""
    
    def __init__(self, window_size=11, size_average=True, channel=3):
        super(SSIMLoss, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.channel = channel
        self.window = self._create_window(window_size, channel)
    
    def _gaussian(self, window_size, sigma):
        """生成高斯窗口"""
        coords = torch.arange(window_size, dtype=torch.float32)
        coords = coords - window_size // 2
        gauss = torch.exp(-(coords ** 2) / (2 * sigma ** 2))
        return gauss / gauss.sum()
    
    def _create_window(self, window_size, channel):
        """创建高斯窗口"""
        _1D_window = self._gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
        return window
    
    def _ssim(self, img1, img2, window, window_size, channel, size_average=True):
        """计算SSIM值"""
        mu1 = F.conv2d(img1, window, padding=window_size // 2, groups=channel)
        mu2 = F.conv2d(img2, window, padding=window_size // 2, groups=channel)
        
        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1 * mu2
        
        sigma1_sq = F.conv2d(img1 * img1, window, padding=window_size // 2, groups=channel) - mu1_sq
        sigma2_sq = F.conv2d(img2 * img2, window, padding=window_size // 2, groups=channel) - mu2_sq
        sigma12 = F.conv2d(img1 * img2, window, padding=window_size // 2, groups=channel) - mu1_mu2
        
        C1 = 0.01 ** 2
        C2 = 0.03 ** 2
        
        ssim_map = ((2 * mu1_mu2 + C1) * (2 * sigma12 + C2)) / ((mu1_sq + mu2_sq + C1) * (sigma1_sq + sigma2_sq + C2))
        
        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)
    
    def forward(self, img1, img2):
        """
        计算SSIM损失
        Args:
            img1: 第一张图像 (B, C, H, W)
            img2: 第二张图像 (B, C, H, W)
        Returns:
            loss: SSIM损失值（1 - SSIM）
        """
        # 确保窗口在正确的设备上（兼容CUDA、MPS和CPU）
        device = img1.device
        window = self.window.to(device)
        window = window.type_as(img1)
        
        # 将图像归一化到[0, 1]
        img1 = (img1 + 1) / 2.0
        img2 = (img2 + 1) / 2.0
        
        ssim_val = self._ssim(img1, img2, window, self.window_size, self.channel, self.size_average)
        
        # 返回损失（1 - SSIM，因为SSIM越大越好）
        return 1 - ssim_val

