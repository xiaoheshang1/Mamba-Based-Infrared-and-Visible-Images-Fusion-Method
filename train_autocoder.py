import argparse
import os
import random

import numpy as np
import torch
from torch import optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from data_loader.msrs_data import COCO_data
from model.model import DualStreamNetwork
from data_loader.msrs_data import gradient, clamp

from pytorch_msssim import SSIM
import torch.nn as nn
from datetime import datetime

def init_seeds(seed=0):
    import torch.backends.cudnn as cudnn
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if args.cuda:
        torch.cuda.manual_seed(seed)
    cudnn.benchmark, cudnn.deterministic = (False, True) if seed == 0 else (True, False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='MambaVIF')
    parser.add_argument('--dataset_path', metavar='DIR', default='train_coco.txt',
                        help='path to dataset (default: imagenet)')
    parser.add_argument('--save_path', default='pretrained/train_autocoder')  # 模型存储路径
    parser.add_argument('--pretrained', default='pretrained/train_autocoder_pixle1_ssim10/train_autocoder_epoch_8.pth')  # 预训练模型
    parser.add_argument('-j', '--workers', default=4, type=int, metavar='N',
                        help='number of data loading workers (default: 4)')
    parser.add_argument('--epochs', default=10, type=int, metavar='N',
                        help='number of total epochs to run')
    parser.add_argument('--start_epoch', default=0, type=int, metavar='N',
                        help='manual epoch number (useful on restarts)')
    parser.add_argument('-b', '--batch_size', default=2, type=int,
                        metavar='N',
                        help='mini-batch size (default: 256), this is the total '
                             'batch size of all GPUs on the current node when '
                             'using Data Parallel or Distributed Data Parallel')
    parser.add_argument('--lr', '--learning-rate', default=0.0001, type=float,
                        metavar='LR', help='initial learning rate', dest='lr')
    parser.add_argument('--image_size', default=256, type=int,
                        metavar='N', help='image size of input')
    parser.add_argument('--loss_weight', default='[1.0, 10.0]', type=str,
                        metavar='N', help='loss weight')
    parser.add_argument('--seed', default=0, type=int,
                        help='seed for initializing training. ')
    parser.add_argument('--cuda', default=True, type=bool,
                        help='use GPU or not.')

    args = parser.parse_args()

    init_seeds(args.seed)

    train_dataset = COCO_data(args.dataset_path)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True,
        num_workers=args.workers, pin_memory=False)

    if not os.path.exists(args.save_path):
        os.makedirs(args.save_path)

    # 如果是融合网络

    model = DualStreamNetwork()
    model = model.cuda()
    # if args.pretrained is not None:
    #     model.load_state_dict(torch.load(args.pretrained))
    optimizer = optim.Adam(model.parameters(), lr=args.lr)

    log_file = "pretrained/train_autocoder/log.txt"  # 日志文件路径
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

        model.train()
        train_tqdm = tqdm(train_loader, total=len(train_loader))
        loss1 = 0.0 # pixel损失
        loss2 = 0.0 # ssim损失
        for i, img in enumerate(train_tqdm):  # 使用灰度图像训练而不是Y通道
            img = img.cuda()
            en = model.encoder(img) # 编码器输出
            predicts = model.decoder(en) # 译码器输出，训练自编码器先不需要fusion
            # 强制约束范围在[0,1], 以免越界值使得最终生成的图像产生异常斑点
            predicts = clamp(predicts)
            """
                只训练encoder和decoder，使用pixel损失和ssim损失
            """
            # pixel损失
            mse = nn.MSELoss(reduction='mean')
            loss_pixel = mse(predicts*255.0, img*255.0)
            # ssim损失
            ssim = SSIM()
            loss_ssim = 1 - ssim(predicts*255.0, img*255.0)

            t1, t2= eval(args.loss_weight)

            loss = t1 * loss_pixel + t2 * loss_ssim
            # loss1和loss2记录，用于日志打印
            loss1 = t1 * loss_pixel
            loss2 = t2 * loss_ssim

            train_tqdm.set_postfix(epoch=epoch+1, loss_pixel=t1 * loss_pixel.item(), loss_ssim=t2 * loss_ssim.item(),
                                   loss_total=loss.item())
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()


        # 写入日志（追加模式）
        with open(log_file, "a") as f:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            log_line = f"[{timestamp}] Epoch {epoch}  - Loss_pixel: {loss1:.4f}  - Loss_ssim: {loss2:.4f}  - total_Loss: {loss1+loss2:.4f}\n"
            f.write(log_line)
        loss1 = 0.0
        loss2 = 0.0
        torch.save(model.state_dict(), f'{args.save_path}/train_autocoder_epoch_{epoch+1}.pth')
