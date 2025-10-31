"""
训练脚本
基于CycleGAN的低光域到高光域图像转换
包含SSIM损失、感知损失和STN模块
"""
import os
import argparse
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

# 设置MPS fallback（MPS设备某些操作不支持，需要fallback到CPU）
if torch.backends.mps.is_available():
    os.environ.setdefault('PYTORCH_ENABLE_MPS_FALLBACK', '1')
    print("检测到MPS设备，已启用MPS fallback（某些操作将使用CPU）")

# 尝试导入tensorboard，如果失败则设为None
try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    SummaryWriter = None
    TENSORBOARD_AVAILABLE = False
    print("警告: TensorBoard未安装，将跳过日志记录。")
    print("如需使用TensorBoard，请运行: pip install tensorboard")

from models import Generator, Discriminator, SpatialTransformerNetwork
from losses import GANLoss, SSIMLoss, PerceptualLoss, CycleConsistencyLoss
from utils import LowLightDataset, get_device, get_device_string
from torchvision.utils import save_image


class CycleGANTrainer:
    """CycleGAN训练器"""
    
    def __init__(self, args):
        self.args = args
        # 支持MPS（Mac GPU）、CUDA和CPU
        self.device = get_device(args.device if hasattr(args, 'device') else None)
        
        # 创建模型
        self.G_AB = Generator(input_channels=3, output_channels=3, 
                             n_residual_blocks=args.n_residual_blocks, 
                             use_stn=args.use_stn).to(self.device)
        self.G_BA = Generator(input_channels=3, output_channels=3, 
                             n_residual_blocks=args.n_residual_blocks, 
                             use_stn=args.use_stn).to(self.device)
        self.D_A = Discriminator(input_channels=3).to(self.device)
        self.D_B = Discriminator(input_channels=3).to(self.device)
        
        # 损失函数
        self.criterionGAN = GANLoss().to(self.device)
        self.criterionCycle = CycleConsistencyLoss().to(self.device)
        self.criterionSSIM = SSIMLoss().to(self.device)
        self.criterionPerceptual = PerceptualLoss().to(self.device)
        
        # 优化器
        self.optimizer_G = optim.Adam(
            list(self.G_AB.parameters()) + list(self.G_BA.parameters()),
            lr=args.lr, betas=(args.beta1, 0.999)
        )
        self.optimizer_D_A = optim.Adam(self.D_A.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
        self.optimizer_D_B = optim.Adam(self.D_B.parameters(), lr=args.lr, betas=(args.beta1, 0.999))
        
        # 学习率调度器
        self.lr_scheduler_G = optim.lr_scheduler.LambdaLR(
            self.optimizer_G, lr_lambda=lambda epoch: 1.0 - max(0, epoch - args.n_epochs_decay) / float(args.n_epochs_decay)
        )
        self.lr_scheduler_D_A = optim.lr_scheduler.LambdaLR(
            self.optimizer_D_A, lr_lambda=lambda epoch: 1.0 - max(0, epoch - args.n_epochs_decay) / float(args.n_epochs_decay)
        )
        self.lr_scheduler_D_B = optim.lr_scheduler.LambdaLR(
            self.optimizer_D_B, lr_lambda=lambda epoch: 1.0 - max(0, epoch - args.n_epochs_decay) / float(args.n_epochs_decay)
        )
        
        # 数据加载器
        dataset = LowLightDataset(
            root_dir_A=args.dataset_dir_A,
            root_dir_B=args.dataset_dir_B,
            mode='train',
            img_size=args.img_size,
            resize_scale=args.resize_scale
        )
        self.dataloader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=args.num_workers
        )
        
        # TensorBoard
        if args.use_tensorboard and TENSORBOARD_AVAILABLE and SummaryWriter is not None:
            self.writer = SummaryWriter(log_dir=args.log_dir)
        else:
            self.writer = None
            if args.use_tensorboard and not TENSORBOARD_AVAILABLE:
                print("提示: TensorBoard未安装，训练将正常进行，但不会记录日志。")
        
        # 损失权重
        self.lambda_cycle = args.lambda_cycle
        self.lambda_ssim = args.lambda_ssim
        self.lambda_perceptual = args.lambda_perceptual
        
    def train_epoch(self, epoch):
        """训练一个epoch"""
        self.G_AB.train()
        self.G_BA.train()
        self.D_A.train()
        self.D_B.train()
        
        total_loss_G = 0
        total_loss_D = 0
        
        pbar = tqdm(self.dataloader, desc=f'Epoch {epoch}/{self.args.n_epochs}')
        
        first_batch_samples = None
        for i, batch in enumerate(pbar):
            real_A = batch['A'].to(self.device)
            real_B = batch['B'].to(self.device)
            
            # ========== 训练生成器 ==========
            self.optimizer_G.zero_grad()
            
            # 生成假图像
            fake_B, theta_AB = self.G_AB(real_A)
            fake_A, theta_BA = self.G_BA(real_B)
            
            # 循环一致性：A -> B -> A
            rec_A, _ = self.G_BA(fake_B)
            # 循环一致性：B -> A -> B
            rec_B, _ = self.G_AB(fake_A)
            
            # GAN损失
            pred_fake_B = self.D_B(fake_B)
            pred_fake_A = self.D_A(fake_A)
            loss_GAN_AB = self.criterionGAN(pred_fake_B, True)
            loss_GAN_BA = self.criterionGAN(pred_fake_A, True)
            
            # 循环一致性损失（L1损失）
            loss_cycle_A = self.criterionCycle(real_A, rec_A)
            loss_cycle_B = self.criterionCycle(real_B, rec_B)
            loss_cycle = (loss_cycle_A + loss_cycle_B) * self.lambda_cycle
            
            # SSIM损失（用于增加对比度和亮度一致性，在循环重建中使用）
            loss_ssim_A = self.criterionSSIM(real_A, rec_A) * self.lambda_ssim
            loss_ssim_B = self.criterionSSIM(real_B, rec_B) * self.lambda_ssim
            loss_ssim = loss_ssim_A + loss_ssim_B
            
            # 感知损失（VGG19特征）
            loss_perceptual_AB = self.criterionPerceptual(real_A, fake_B) * self.lambda_perceptual
            loss_perceptual_BA = self.criterionPerceptual(real_B, fake_A) * self.lambda_perceptual
            loss_perceptual = loss_perceptual_AB + loss_perceptual_BA
            
            # 生成器总损失
            loss_G = loss_GAN_AB + loss_GAN_BA + loss_cycle + loss_ssim + loss_perceptual
            
            loss_G.backward()
            self.optimizer_G.step()
            
            # ========== 训练判别器D_A ==========
            self.optimizer_D_A.zero_grad()
            
            pred_real_A = self.D_A(real_A)
            pred_fake_A = self.D_A(fake_A.detach())
            
            loss_D_A_real = self.criterionGAN(pred_real_A, True)
            loss_D_A_fake = self.criterionGAN(pred_fake_A, False)
            loss_D_A = (loss_D_A_real + loss_D_A_fake) * 0.5
            
            loss_D_A.backward()
            self.optimizer_D_A.step()
            
            # ========== 训练判别器D_B ==========
            self.optimizer_D_B.zero_grad()
            
            pred_real_B = self.D_B(real_B)
            pred_fake_B = self.D_B(fake_B.detach())
            
            loss_D_B_real = self.criterionGAN(pred_real_B, True)
            loss_D_B_fake = self.criterionGAN(pred_fake_B, False)
            loss_D_B = (loss_D_B_real + loss_D_B_fake) * 0.5
            
            loss_D_B.backward()
            self.optimizer_D_B.step()
            
            # 记录第一批用于epoch结束时保存样本
            if first_batch_samples is None:
                with torch.no_grad():
                    vis_real_A = real_A.clone()
                    vis_fake_B = fake_B.clone()
                    vis_rec_A = rec_A.clone()
                    vis_real_B = real_B.clone()
                    vis_fake_A = fake_A.clone()
                    vis_rec_B = rec_B.clone()
                first_batch_samples = {
                    'real_A': vis_real_A,
                    'fake_B': vis_fake_B,
                    'rec_A': vis_rec_A,
                    'real_B': vis_real_B,
                    'fake_A': vis_fake_A,
                    'rec_B': vis_rec_B,
                }

            # 总损失
            total_loss_G += loss_G.item()
            total_loss_D += (loss_D_A.item() + loss_D_B.item())
            
            # 更新进度条
            pbar.set_postfix({
                'G_loss': f'{loss_G.item():.4f}',
                'D_loss': f'{(loss_D_A.item() + loss_D_B.item()):.4f}',
                'Cycle': f'{loss_cycle.item():.4f}',
                'SSIM': f'{loss_ssim.item():.4f}',
                'Perceptual': f'{loss_perceptual.item():.4f}'
            })
            
            # TensorBoard记录
            if self.writer and i % 100 == 0:
                global_step = epoch * len(self.dataloader) + i
                self.writer.add_scalar('Loss/Generator', loss_G.item(), global_step)
                self.writer.add_scalar('Loss/Discriminator', loss_D_A.item() + loss_D_B.item(), global_step)
                self.writer.add_scalar('Loss/Cycle', loss_cycle.item(), global_step)
                self.writer.add_scalar('Loss/SSIM', loss_ssim.item(), global_step)
                self.writer.add_scalar('Loss/Perceptual', loss_perceptual.item(), global_step)
        
        # 在epoch结束后保存样本图像
        if first_batch_samples is not None:
            os.makedirs(os.path.join(self.args.checkpoint_dir, 'samples'), exist_ok=True)
            def denorm(x):
                return torch.clamp((x + 1) / 2.0, 0, 1)
            grid = torch.cat([
                denorm(first_batch_samples['real_A'][:4]),
                denorm(first_batch_samples['fake_B'][:4]),
                denorm(first_batch_samples['rec_A'][:4]),
                denorm(first_batch_samples['real_B'][:4]),
                denorm(first_batch_samples['fake_A'][:4]),
                denorm(first_batch_samples['rec_B'][:4]),
            ], dim=0)
            save_path = os.path.join(self.args.checkpoint_dir, 'samples', f'epoch_{epoch:04d}.png')
            save_image(grid, save_path, nrow=4)
            if self.writer:
                self.writer.add_image('Samples/epoch', denorm(first_batch_samples['fake_B'][0]), epoch)

        # 更新学习率
        self.lr_scheduler_G.step()
        self.lr_scheduler_D_A.step()
        self.lr_scheduler_D_B.step()
        
        return total_loss_G / len(self.dataloader), total_loss_D / len(self.dataloader)
    
    def train(self):
        """训练主循环"""
        device_str = get_device_string(self.device)
        print(f'开始训练，设备: {device_str}')
        print(f'数据集大小: {len(self.dataloader.dataset)}')
        
        # MPS设备的一些优化提示
        if self.device.type == 'mps':
            print('提示: 使用Apple Silicon GPU (MPS) 进行训练')
            print('提示: 如果遇到内存问题，可以减小batch_size')
        
        # 创建保存目录
        os.makedirs(self.args.checkpoint_dir, exist_ok=True)
        
        for epoch in range(1, self.args.n_epochs + 1):
            loss_G, loss_D = self.train_epoch(epoch)
            
            print(f'Epoch [{epoch}/{self.args.n_epochs}] - G_loss: {loss_G:.4f}, D_loss: {loss_D:.4f}')
            
            # 保存检查点
            if epoch % self.args.save_epoch == 0:
                self.save_checkpoint(epoch, loss_G, loss_D)
        
        if self.writer:
            self.writer.close()
    
    def save_checkpoint(self, epoch, loss_G, loss_D):
        """保存检查点"""
        checkpoint = {
            'epoch': epoch,
            'G_AB_state_dict': self.G_AB.state_dict(),
            'G_BA_state_dict': self.G_BA.state_dict(),
            'D_A_state_dict': self.D_A.state_dict(),
            'D_B_state_dict': self.D_B.state_dict(),
            'optimizer_G_state_dict': self.optimizer_G.state_dict(),
            'optimizer_D_A_state_dict': self.optimizer_D_A.state_dict(),
            'optimizer_D_B_state_dict': self.optimizer_D_B.state_dict(),
            'loss_G': loss_G,
            'loss_D': loss_D,
        }
        
        checkpoint_path = os.path.join(
            self.args.checkpoint_dir,
            f'checkpoint_epoch_{epoch}.pth'
        )
        torch.save(checkpoint, checkpoint_path)
        print(f'检查点已保存: {checkpoint_path}')


def main():
    import os
    
    parser = argparse.ArgumentParser(description='CycleGAN低光域到高光域图像转换训练')
    
    # 获取项目根目录
    project_root = os.path.dirname(os.path.abspath(__file__))
    default_dataset_A = os.path.join(project_root, 'datasets', 'dark2light', 'trainA')
    default_dataset_B = os.path.join(project_root, 'datasets', 'dark2light', 'trainB')
    
    # 数据参数
    parser.add_argument('--dataset_dir_A', type=str, default=default_dataset_A, 
                       help=f'低光域图像目录路径（默认: {default_dataset_A}）')
    parser.add_argument('--dataset_dir_B', type=str, default=default_dataset_B, 
                       help=f'高光域图像目录路径（默认: {default_dataset_B}）')
    parser.add_argument('--batch_size', type=int, default=2, help='批次大小')
    parser.add_argument('--num_workers', type=int, default=4, help='数据加载线程数（Mac建议2-4）')
    
    # 训练参数
    parser.add_argument('--n_epochs', type=int, default=200, help='训练轮数')
    parser.add_argument('--n_epochs_decay', type=int, default=100, help='学习率衰减开始轮数')
    parser.add_argument('--lr', type=float, default=0.0002, help='初始学习率')
    parser.add_argument('--beta1', type=float, default=0.5, help='Adam优化器beta1参数')
    parser.add_argument('--n_residual_blocks', type=int, default=9, help='生成器残差块数量')
    parser.add_argument('--img_size', type=int, default=256, help='输入图像分辨率（边长）')
    parser.add_argument('--resize_scale', type=float, default=1.12, help='训练时先Resize的比例，再随机裁剪为img_size')
    
    # 损失权重
    parser.add_argument('--lambda_cycle', type=float, default=10.0, help='循环一致性损失权重')
    parser.add_argument('--lambda_ssim', type=float, default=1.0, help='SSIM损失权重')
    parser.add_argument('--lambda_perceptual', type=float, default=0.1, help='感知损失权重')
    
    # 其他参数
    parser.add_argument('--device', type=str, default=None, 
                       choices=['mps', 'cuda', 'cpu'],
                       help='指定设备类型（默认自动选择：优先CUDA，然后MPS，最后CPU）')
    parser.add_argument('--use_stn', action='store_true', default=True, help='是否使用STN模块')
    parser.add_argument('--checkpoint_dir', type=str, default='./checkpoints', help='检查点保存目录')
    parser.add_argument('--save_epoch', type=int, default=10, help='每多少个epoch保存一次检查点')
    parser.add_argument('--log_dir', type=str, default='./logs', help='TensorBoard日志目录')
    parser.add_argument('--use_tensorboard', action='store_true', default=True, help='是否使用TensorBoard')
    
    args = parser.parse_args()
    
    # 检查数据集路径是否存在
    if not os.path.exists(args.dataset_dir_A):
        raise ValueError(f'低光域图像目录不存在: {args.dataset_dir_A}\n'
                         f'请确保数据集位于: datasets/dark2light/trainA')
    if not os.path.exists(args.dataset_dir_B):
        raise ValueError(f'高光域图像目录不存在: {args.dataset_dir_B}\n'
                         f'请确保数据集位于: datasets/dark2light/trainB')
    
    # 打印数据集信息
    num_files_A = len([f for f in os.listdir(args.dataset_dir_A) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    num_files_B = len([f for f in os.listdir(args.dataset_dir_B) 
                       if f.lower().endswith(('.png', '.jpg', '.jpeg'))])
    print(f'数据集信息:')
    print(f'  低光域图像: {num_files_A} 张')
    print(f'  高光域图像: {num_files_B} 张')
    print(f'  批次大小: {args.batch_size}')
    print()
    
    # 创建训练器并开始训练（设备选择在CycleGANTrainer内部自动处理）
    trainer = CycleGANTrainer(args)
    trainer.train()


if __name__ == '__main__':
    main()

