#!/usr/bin/env python3
"""
快速启动训练脚本
使用默认配置快速开始训练
"""
import os
import sys

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from train import main

if __name__ == '__main__':
    # 使用默认参数快速启动
    # 注意：数据集路径会自动使用默认路径 datasets/dark2light/trainA 和 trainB
    sys.argv = [
        'train.py',
        '--batch_size', '2',  # Mac M4建议从2开始
        '--n_epochs', '200',
        '--save_epoch', '10',
        '--lambda_cycle', '10.0',
        '--lambda_ssim', '1.0',
        '--lambda_perceptual', '0.1',
        '--use_stn',
        # 数据集路径使用默认值，无需指定
    ]
    
    print('=' * 60)
    print('CycleGAN 快速训练启动')
    print('=' * 60)
    print('使用默认数据集路径: datasets/dark2light/')
    print('如需自定义参数，请直接运行: python train.py --help')
    print('=' * 60)
    print()
    
    main()

