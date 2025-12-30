import torch
import torch.nn as nn

from model.MPMamba import MPMamba
# from MPMamba import MPMamba
# from fusion_strategy import Fusion

from torchnssd import BiMamba2_2D


class DualStreamNetwork(nn.Module):
    def __init__(self, in_channels=1):  # 默认输入是单通道灰度图像
        super().__init__()

        # 卷积分支
        self.conv_stem = nn.Sequential(
            nn.Conv2d(in_channels, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            #nn.InstanceNorm2d(num_features=16, affine=True), #实例归一化， 对每个样本的每个通道独立进行归一化，计算单个通道内所有空间维度（H, W）的均值和方差：，适用于小批量
            nn.GELU(),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            #nn.InstanceNorm2d(num_features=32, affine=True),
            nn.GELU()
        )

        # 中间模块
        self.mpmamba = MPMamba(in_channels=32,embed_dim=32)
        self.mamba_block = BiMamba2_2D(cin=64,cout=32,d_model=64)

        # 后期处理
        self.final = nn.Sequential(
            nn.Conv2d(32, 16, 3, padding=1),
            nn.BatchNorm2d(16),
            #nn.InstanceNorm2d(num_features=16, affine=True),
            nn.GELU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def encoder(self, input):
        x = self.conv_stem(input)
        output = self.mpmamba(x)
        return output


    def decoder(self, f_en):
        x = self.mamba_block(f_en)
        output = self.final(x)
        return output

# 示例用法
if __name__ == "__main__":
    model = DualStreamNetwork(in_channels=1)
    model=model.cuda()
    vis_input = torch.randn(1, 1, 224, 224).cuda()  # 可见光输入
    ir_input = torch.randn(1, 1, 224, 224).cuda()  # 红外输入
    output = model(vis_input, ir_input)
    print(output.shape)  # 预期输出形状: torch.Size([2, 1, 256, 256])