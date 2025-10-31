"""
数据加载器
"""
import os
from torch.utils.data import Dataset
from PIL import Image
import torchvision.transforms as transforms


class LowLightDataset(Dataset):
    """低光域到高光域图像数据集"""
    
    def __init__(self, root_dir_A, root_dir_B, transform=None, mode='train', img_size=256, resize_scale=1.12):
        """
        Args:
            root_dir_A: 低光域图像目录
            root_dir_B: 高光域图像目录
            transform: 图像变换
            mode: 'train' 或 'test'
        """
        self.root_dir_A = root_dir_A
        self.root_dir_B = root_dir_B
        self.mode = mode
        self.img_size = img_size
        self.resize_scale = resize_scale
        
        # 获取文件列表
        self.files_A = sorted([os.path.join(root_dir_A, f) 
                              for f in os.listdir(root_dir_A) 
                              if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        self.files_B = sorted([os.path.join(root_dir_B, f) 
                              for f in os.listdir(root_dir_B) 
                              if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
        
        if transform is None:
            # 默认变换（可配置图像输入分辨率）
            if mode == 'train':
                resize_to = int(round(self.img_size * self.resize_scale))
                self.transform = transforms.Compose([
                    transforms.Resize((resize_to, resize_to)),
                    transforms.RandomCrop(self.img_size),
                    transforms.RandomHorizontalFlip(),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
            else:
                self.transform = transforms.Compose([
                    transforms.Resize((self.img_size, self.img_size)),
                    transforms.ToTensor(),
                    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
                ])
        else:
            self.transform = transform
    
    def __len__(self):
        return max(len(self.files_A), len(self.files_B))
    
    def __getitem__(self, idx):
        # 循环索引，确保两个域都有数据
        img_A = Image.open(self.files_A[idx % len(self.files_A)]).convert('RGB')
        img_B = Image.open(self.files_B[idx % len(self.files_B)]).convert('RGB')
        
        if self.transform:
            img_A = self.transform(img_A)
            img_B = self.transform(img_B)
        
        return {'A': img_A, 'B': img_B}

