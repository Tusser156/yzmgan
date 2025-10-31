"""
CycleGAN生成器网络
用于低光域图像转换为高光域图像
包含残差块和STN模块
"""
import torch
import torch.nn as nn
from .stn import SpatialTransformerNetwork


class ResidualBlock(nn.Module):
    """残差块"""
    def __init__(self, in_channels):
        super(ResidualBlock, self).__init__()
        
        self.block = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, 3),
            nn.InstanceNorm2d(in_channels),
            nn.ReLU(inplace=True),
            nn.ReflectionPad2d(1),
            nn.Conv2d(in_channels, in_channels, 3),
            nn.InstanceNorm2d(in_channels)
        )
    
    def forward(self, x):
        return x + self.block(x)


class Generator(nn.Module):
    """CycleGAN生成器，包含STN模块"""
    
    def __init__(self, input_channels=3, output_channels=3, n_residual_blocks=9, use_stn=True):
        super(Generator, self).__init__()
        
        self.use_stn = use_stn
        
        # 空间变换网络
        if use_stn:
            self.stn = SpatialTransformerNetwork()
        
        # 编码器
        model = [
            nn.ReflectionPad2d(3),
            nn.Conv2d(input_channels, 64, 7),
            nn.InstanceNorm2d(64),
            nn.ReLU(inplace=True)
        ]
        
        # 下采样
        in_features = 64
        for _ in range(2):
            out_features = in_features * 2
            model += [
                nn.Conv2d(in_features, out_features, 3, stride=2, padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
        
        # 残差块
        for _ in range(n_residual_blocks):
            model += [ResidualBlock(in_features)]
        
        # 上采样
        for _ in range(2):
            out_features = in_features // 2
            model += [
                nn.ConvTranspose2d(in_features, out_features, 3, stride=2, padding=1, output_padding=1),
                nn.InstanceNorm2d(out_features),
                nn.ReLU(inplace=True)
            ]
            in_features = out_features
        
        # 输出层
        model += [
            nn.ReflectionPad2d(3),
            nn.Conv2d(64, output_channels, 7),
            nn.Tanh()
        ]
        
        self.model = nn.Sequential(*model)
    
    def forward(self, x):
        """前向传播"""
        # 如果使用STN，先进行空间变换
        if self.use_stn:
            x, theta = self.stn(x)
        else:
            theta = None
        
        # 生成器处理
        output = self.model(x)
        
        return output, theta

