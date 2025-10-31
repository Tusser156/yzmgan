# 快速开始指南

## 🚀 一键开始训练

项目已经配置好，可以直接开始训练！

### 最简单的方式（推荐）

```bash
python train.py
```

就这么简单！脚本会自动：
- 使用默认数据集路径 `datasets/dark2light/trainA` 和 `trainB`
- 自动检测并使用最佳设备（Mac M4会自动使用MPS GPU）
- 使用默认的训练参数

### 快速启动脚本

```bash
python train_quick.py
```

使用预设的参数配置（batch_size=2，适合Mac M4）。

## 📊 查看训练进度

训练过程中可以使用TensorBoard查看损失曲线：

```bash
tensorboard --logdir ./logs
```

然后在浏览器打开 http://localhost:6006

## 🎯 测试模型

训练完成后（检查点保存在 `./checkpoints/`），可以测试模型：

### 单张图像测试
```bash
python test.py \
    --checkpoint ./checkpoints/checkpoint_epoch_200.pth \
    --input datasets/dark2light/testA/low00058.png \
    --output result.png
```

### 批量测试
```bash
python test.py \
    --checkpoint ./checkpoints/checkpoint_epoch_200.pth \
    --input datasets/dark2light/testA \
    --output test_results
```

### 完整测试集评估
```bash
python evaluate.py \
    --checkpoint ./checkpoints/checkpoint_epoch_200.pth \
    --output_dir evaluation_results
```

## ⚙️ 自定义参数

如果需要调整参数，可以：

```bash
python train.py \
    --batch_size 4 \
    --n_epochs 300 \
    --lambda_ssim 2.0
```

查看所有可用参数：
```bash
python train.py --help
```

## 💡 提示

- **Mac M4用户**：建议从 `batch_size=2` 开始，根据内存情况调整
- **训练时间**：200个epoch通常需要几小时到一天，取决于设备和数据集大小
- **检查点**：每10个epoch自动保存一次，可以在 `./checkpoints/` 目录找到
- **内存不足**：减小 `batch_size` 或 `num_workers`

## 📁 目录结构

训练后会生成：
- `./checkpoints/` - 模型检查点
- `./logs/` - TensorBoard日志
- `./evaluation_results/` - 评估结果（运行evaluate.py后）

Happy Training! 🎉

