"""
测试/推理脚本
使用训练好的模型进行低光域到高光域图像转换
"""
import os
import argparse
import torch
from PIL import Image
import torchvision.transforms as transforms
from models import Generator
from utils import get_device, get_device_string


def load_model(checkpoint_path, device):
    """加载训练好的模型"""
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    G_AB = Generator(input_channels=3, output_channels=3, 
                    n_residual_blocks=9, use_stn=True).to(device)
    G_AB.load_state_dict(checkpoint['G_AB_state_dict'])
    G_AB.eval()
    
    return G_AB


def preprocess_image(image_path, size=256):
    """预处理输入图像"""
    transform = transforms.Compose([
        transforms.Resize((size, size)),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
    ])
    
    img = Image.open(image_path).convert('RGB')
    img_tensor = transform(img).unsqueeze(0)
    return img_tensor, img.size


def postprocess_image(tensor):
    """后处理输出图像"""
    # 反归一化
    tensor = tensor.squeeze(0).cpu()
    tensor = (tensor + 1) / 2.0
    tensor = torch.clamp(tensor, 0, 1)
    
    # 转换为PIL图像
    to_pil = transforms.ToPILImage()
    img = to_pil(tensor)
    return img


def test_single_image(model_path, input_path, output_path, device):
    """测试单张图像"""
    print(f'加载模型: {model_path}')
    G_AB = load_model(model_path, device)
    
    print(f'处理图像: {input_path}')
    img_tensor, original_size = preprocess_image(input_path)
    img_tensor = img_tensor.to(device)
    
    with torch.no_grad():
        output_tensor, _ = G_AB(img_tensor)
    
    output_img = postprocess_image(output_tensor)
    
    # 如果原始图像不是256x256，调整输出大小
    if original_size != (256, 256):
        output_img = output_img.resize(original_size, Image.LANCZOS)
    
    output_img.save(output_path)
    print(f'结果已保存: {output_path}')


def test_batch(model_path, input_dir, output_dir, device):
    """批量测试图像"""
    os.makedirs(output_dir, exist_ok=True)
    
    print(f'加载模型: {model_path}')
    G_AB = load_model(model_path, device)
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(input_dir) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f'找到 {len(image_files)} 张图像')
    
    for img_file in image_files:
        input_path = os.path.join(input_dir, img_file)
        output_path = os.path.join(output_dir, img_file)
        
        try:
            test_single_image(model_path, input_path, output_path, device)
        except Exception as e:
            print(f'处理 {img_file} 时出错: {e}')
    
    print(f'批量处理完成，结果保存在: {output_dir}')


def main():
    parser = argparse.ArgumentParser(description='CycleGAN低光域到高光域图像转换测试')
    
    parser.add_argument('--checkpoint', type=str, required=True, help='模型检查点路径')
    parser.add_argument('--input', type=str, required=True, help='输入图像路径或目录')
    parser.add_argument('--output', type=str, required=True, help='输出图像路径或目录')
    parser.add_argument('--device', type=str, default=None, 
                       choices=['cuda', 'mps', 'cpu'], 
                       help='指定设备类型（默认自动选择：优先CUDA，然后MPS，最后CPU）')
    
    args = parser.parse_args()
    
    # 自动选择最佳设备或使用指定设备
    device = get_device(args.device)
    device_str = get_device_string(device)
    print(f'使用设备: {device_str}')
    
    # 判断是单张图像还是目录
    if os.path.isfile(args.input):
        test_single_image(args.checkpoint, args.input, args.output, device)
    elif os.path.isdir(args.input):
        test_batch(args.checkpoint, args.input, args.output, device)
    else:
        raise ValueError(f'输入路径不存在: {args.input}')


if __name__ == '__main__':
    main()

