"""
空间变换网络（Spatial Transformer Network）
用于增加输入图像的旋转不变性
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class SpatialTransformerNetwork(nn.Module):
    """空间变换网络，用于增强旋转不变性"""
    
    def __init__(self):
        super(SpatialTransformerNetwork, self).__init__()
        
        # 定位网络：输入图像，输出6个变换参数（2x3仿射变换矩阵）
        self.localization = nn.Sequential(
            nn.Conv2d(3, 8, kernel_size=7),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True),
            nn.Conv2d(8, 10, kernel_size=5),
            nn.MaxPool2d(2, stride=2),
            nn.ReLU(True)
        )
        
        # 回归网络：将特征图映射到6个参数
        self.fc_loc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(10, 32),
            nn.ReLU(True),
            nn.Linear(32, 6)
        )
        
        # 初始化权重，使初始变换为恒等变换
        self.fc_loc[-1].weight.data.zero_()
        self.fc_loc[-1].bias.data.copy_(torch.tensor([1, 0, 0, 0, 1, 0], dtype=torch.float))
    
    def forward(self, x):
        """
        前向传播
        Args:
            x: 输入图像张量 (B, C, H, W)
        Returns:
            transformed_x: 变换后的图像 (B, C, H, W)
            theta: 变换参数矩阵 (B, 2, 3)
        """
        device = x.device
        
        # 提取特征
        xs = self.localization(x)
        
        # 获取变换参数
        theta = self.fc_loc(xs)
        theta = theta.view(-1, 2, 3)
        
        # MPS设备需要将grid_sample操作移到CPU（MPS不支持grid_sampler_2d_backward）
        if device.type == 'mps':
            # 将相关张量移到CPU进行grid_sample操作
            x_cpu = x.cpu()
            theta_cpu = theta.cpu()
            grid = F.affine_grid(theta_cpu, x_cpu.size(), align_corners=False)
            transformed_x = F.grid_sample(x_cpu, grid, align_corners=False, padding_mode='reflection')
            # 移回原设备
            transformed_x = transformed_x.to(device)
            theta = theta.to(device)
        else:
            # CUDA和CPU设备正常处理
            grid = F.affine_grid(theta, x.size(), align_corners=False)
            transformed_x = F.grid_sample(x, grid, align_corners=False, padding_mode='reflection')
        
        return transformed_x, theta

