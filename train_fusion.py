import argparse
import os
import random

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader.msrs_data import MSRS_data
from model.model import DualStreamNetwork
from model.fusion import DualPathFusion
from data_loader.msrs_data import gradient, clamp

from pytorch_msssim import SSIM
from datetime import datetime
def init_seeds(seed=0):
    # Initialize random number generator (RNG) seeds https://pytorch.org/docs/stable/notes/randomness.html
    # cudnn seed 0 settings are slower and more reproducible, else faster and less reproducible
    import torch.backends.cudnn as cudnn
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.cuda:
        torch.cuda.manual_seed(seed)
    cudnn.benchmark, cudnn.deterministic = (False, True) if seed == 0 else (True, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MambaVIF')
    parser.add_argument('--dataset_path', metavar='DIR', default='E:\\train_data\\MSRS\\train',
                        help='path to dataset (default: imagenet)')
    parser.add_argument('--save_path', default=r'pretrained\2nd_train_fusion')  # 模型存储路径
    parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('--epochs', default=50, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='manual epoch number (useful on restarts)')
    parser.add_argument('-b', '--batch_size', default=2, type=int,
                        metavar='N',
                        help='mini-batch size (default: 256), this is the total '
                             'batch size of all GPUs on the current node when '
                             'using Data Parallel or Distributed Data Parallel')
    parser.add_argument('--lr', '--learning-rate', default=0.01, type=float,
                        metavar='LR', help='initial learning rate', dest='lr')
    parser.add_argument('--image_size', default=(640,480), type=int,
                        metavar='N', help='image size of input')
    parser.add_argument('--loss_weight', default='[0.4, 0.5, 0.1]', type=str,# 【20，20，50】
                        metavar='N', help='loss weight')
    parser.add_argument('--seed', default=0, type=int,
                        help='seed for initializing training. ')
    parser.add_argument('--cuda', default=True, type=bool,
                        help='use GPU or not.')

    args = parser.parse_args()

    init_seeds(args.seed)

    train_dataset = MSRS_data(args.dataset_path)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=False)

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

   # 自编码器网络
    autocoder_model = DualStreamNetwork()
    autocoder_model = autocoder_model.cuda()
    autocoder_model.load_state_dict(torch.load(r'pretrained/train_autocoder/train_autocoder_epoch_3.pth'))
    # 初始化时冻结自编码器参数
    for param in autocoder_model.parameters():
        param.requires_grad = False
    # 融合网络
    fusion_model = DualPathFusion()
    fusion_model = fusion_model.cuda()
    fusion_model.load_state_dict(torch.load(r'pretrained/train_fusion/train_fusion_epoch_50.pth'))

    # 仅优化fusion参数
    optimizer = torch.optim.Adam(fusion_model.parameters(), lr=args.lr)
    log_file = r"pretrained\2nd_train_fusion\log.txt"
    # 获取父目录路径（去掉文件名后的部分）
    log_dir = os.path.dirname(log_file)
    # 创建父目录（若不存在）
    if not os.path.exists(log_dir):
        os.makedirs(log_dir)
    # 创建文件（如果文件不存在）
    with open(log_file, 'a') as f:
        pass  # 或写入初始内容，如 f.write("Log Start\n")


    for epoch in range(args.start_epoch, args.epochs):
        if epoch < args.epochs // 2:
            lr = args.lr
        else:
            lr = args.lr * (args.epochs - epoch) / (args.epochs - args.epochs // 2)

        # 修改学习率
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr

        autocoder_model.eval()
        fusion_model.train()
        loss1 = 0.0  # pixel损失
        loss2 = 0.0  # ssim损失
        loss3 = 0.0  # pixel损失

        train_tqdm = tqdm(train_loader, total=len(train_loader))
        for i , (_, vis_y_image, _, _, inf_image, _) in enumerate(train_tqdm):
            vis_y_image = vis_y_image.cuda()
            inf_image = inf_image.cuda()

            # 禁用梯度计算
            with torch.no_grad():
                en_vis = autocoder_model.encoder(vis_y_image)
                en_inf = autocoder_model.encoder(inf_image)

            # 获取融合特征
            fused_feature = fusion_model.forward(en_vis,en_inf)

            # 获取融合图像
            fused_image = autocoder_model.decoder(fused_feature)
            # 强制约束范围在[0,1], 以免越界值使得最终生成的图像产生异常斑点
            fused_image = clamp(fused_image)

            """
                只训练fusion模块，使用ssim损失，int损失和gradient损失
            """
            # ssim损失
            ssim = SSIM()
            loss_ssim = 0.50 * (1 - ssim(fused_image*255.0,vis_y_image*255.0)) + 0.50 * (1 - ssim(fused_image*255.0,inf_image*255.0))

            # 强度损失
            loss_int = F.l1_loss(fused_image*255.0, torch.max(vis_y_image*255.0, inf_image*255.0),reduction='mean')

            # 梯度损失
            gradient_loss = F.l1_loss(gradient(fused_image*255.0), torch.max(gradient(inf_image*255.0), gradient(vis_y_image)*255.0))
            t1, t2, t3 = eval(args.loss_weight)

            loss = t1 * loss_ssim + t2 * loss_int + t3 * gradient_loss
            loss1 = t1 * loss_ssim
            loss2 = t2 * loss_int
            loss3 = t3 * gradient_loss

            train_tqdm.set_postfix(epoch=epoch+1, loss_ssim=t1 * loss_ssim.item(), loss_int=t2 * loss_int.item(),
                                   gradinet_loss=t3 * gradient_loss.item(),
                                   loss_total=loss.item())

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
        with open(log_file, "a") as f:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_line = f"[{timestamp}] Epoch {epoch}  - Loss_ssim: {loss1:.4f}  - Loss_int: {loss2:.4f}  - Loss_gradient: {loss3:.4f}  - total_Loss: {loss1 + loss2 + loss3:.4f}\n"
            f.write(log_line)
        loss1 = 0.0
        loss2 = 0.0
        loss3 = 0.0
        torch.save(fusion_model.state_dict(), f'{args.save_path}/train_fusion_epoch_{epoch+1}.pth')