"""
感知损失函数
使用VGG19预训练模型提取特征
"""
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms


class PerceptualLoss(nn.Module):
    """基于VGG19的感知损失"""
    
    def __init__(self, feature_layers=[0, 5, 10, 19, 28]):
        """
        Args:
            feature_layers: 用于计算损失的VGG19层索引
        """
        super(PerceptualLoss, self).__init__()
        
        # 加载预训练的VGG19模型
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features
        
        # 提取指定层的特征
        self.feature_extractor = nn.ModuleList()
        for i in range(max(feature_layers) + 1):
            self.feature_extractor.append(vgg[i])
        
        # 冻结VGG19参数
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        self.feature_layers = feature_layers
        
        # VGG19输入需要归一化
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
        
        self.criterion = nn.MSELoss()
    
    def _normalize_image(self, img):
        """将图像从[-1, 1]归一化到ImageNet的分布"""
        # 假设输入是[-1, 1]，转换为[0, 1]
        img = (img + 1) / 2.0
        # 转换为ImageNet归一化
        return self.normalize(img)
    
    def _extract_features(self, img):
        """提取VGG19特征"""
        features = []
        x = self._normalize_image(img)
        
        for i, layer in enumerate(self.feature_extractor):
            x = layer(x)
            if i in self.feature_layers:
                features.append(x)
        
        return features
    
    def forward(self, img1, img2):
        """
        计算感知损失
        Args:
            img1: 第一张图像 (B, C, H, W)，范围[-1, 1]
            img2: 第二张图像 (B, C, H, W)，范围[-1, 1]
        Returns:
            loss: 感知损失值
        """
        # 提取特征
        features1 = self._extract_features(img1)
        features2 = self._extract_features(img2)
        
        # 计算每层的损失并求和
        loss = 0
        for f1, f2 in zip(features1, features2):
            loss += self.criterion(f1, f2)
        
        return loss

