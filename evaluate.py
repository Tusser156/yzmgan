"""
测试集评估脚本
在测试集上评估训练好的模型
"""
import os
import argparse
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import torchvision.transforms as transforms

from models import Generator
from utils import LowLightDataset, get_device, get_device_string


def evaluate_model(checkpoint_path, test_dir_A, test_dir_B, device, output_dir=None):
    """
    在测试集上评估模型
    """
    print(f'加载模型: {checkpoint_path}')
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    G_AB = Generator(input_channels=3, output_channels=3, 
                    n_residual_blocks=9, use_stn=True).to(device)
    G_AB.load_state_dict(checkpoint['G_AB_state_dict'])
    G_AB.eval()
    
    # 创建测试数据集
    test_dataset = LowLightDataset(
        root_dir_A=test_dir_A,
        root_dir_B=test_dir_B,
        mode='test'
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=1,
        shuffle=False,
        num_workers=2
    )
    
    print(f'测试集大小: {len(test_dataset)}')
    print(f'开始评估...')
    
    # 创建输出目录
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    
    # 后处理函数
    def postprocess_image(tensor):
        tensor = tensor.squeeze(0).cpu()
        tensor = (tensor + 1) / 2.0
        tensor = torch.clamp(tensor, 0, 1)
        to_pil = transforms.ToPILImage()
        return to_pil(tensor)
    
    results = []
    
    with torch.no_grad():
        for idx, batch in enumerate(tqdm(test_loader, desc='评估进度')):
            real_A = batch['A'].to(device)
            real_B = batch['B'].to(device)
            
            # 生成假图像
            fake_B, _ = G_AB(real_A)
            
            # 保存结果
            if output_dir:
                # 保存原始低光图像
                img_A = postprocess_image(real_A)
                img_A_path = os.path.join(output_dir, f'test_{idx:04d}_A_original.png')
                img_A.save(img_A_path)
                
                # 保存生成的高光图像
                img_fake_B = postprocess_image(fake_B)
                img_fake_B_path = os.path.join(output_dir, f'test_{idx:04d}_B_generated.png')
                img_fake_B.save(img_fake_B_path)
                
                # 保存真实高光图像（如果有配对数据）
                img_real_B = postprocess_image(real_B)
                img_real_B_path = os.path.join(output_dir, f'test_{idx:04d}_B_real.png')
                img_real_B.save(img_real_B_path)
            
            results.append({
                'index': idx,
                'real_A': real_A,
                'fake_B': fake_B,
                'real_B': real_B
            })
    
    print(f'\n评估完成！')
    if output_dir:
        print(f'结果已保存到: {output_dir}')
    
    return results


def main():
    import os
    
    parser = argparse.ArgumentParser(description='在测试集上评估训练好的模型')
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    default_test_A = os.path.join(project_root, 'datasets', 'dark2light', 'testA')
    default_test_B = os.path.join(project_root, 'datasets', 'dark2light', 'testB')
    default_output = os.path.join(project_root, 'evaluation_results')
    
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--test_dir_A', type=str, default=default_test_A,
                       help=f'测试集低光域图像目录（默认: {default_test_A}）')
    parser.add_argument('--test_dir_B', type=str, default=default_test_B,
                       help=f'测试集高光域图像目录（默认: {default_test_B}）')
    parser.add_argument('--output_dir', type=str, default=default_output,
                       help=f'结果输出目录（默认: {default_output}）')
    parser.add_argument('--device', type=str, default=None,
                       choices=['mps', 'cuda', 'cpu'],
                       help='指定设备类型（默认自动选择）')
    
    args = parser.parse_args()
    
    # 检查路径
    if not os.path.exists(args.checkpoint):
        raise ValueError(f'模型检查点不存在: {args.checkpoint}')
    if not os.path.exists(args.test_dir_A):
        raise ValueError(f'测试集目录不存在: {args.test_dir_A}')
    if not os.path.exists(args.test_dir_B):
        raise ValueError(f'测试集目录不存在: {args.test_dir_B}')
    
    # 选择设备
    device = get_device(args.device)
    device_str = get_device_string(device)
    print(f'使用设备: {device_str}\n')
    
    # 开始评估
    evaluate_model(
        checkpoint_path=args.checkpoint,
        test_dir_A=args.test_dir_A,
        test_dir_B=args.test_dir_B,
        device=device,
        output_dir=args.output_dir
    )


if __name__ == '__main__':
    main()

