import torch
import torch.nn as nn
from torch.nn import functional as F
from torchnssd import BiMamba2_2D


class CBAMLayer(nn.Module):
    def __init__(self, channel, reduction=16, spatial_kernel=7):
        super(CBAMLayer, self).__init__()

        # channel attention 压缩H,W为1
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.avg_pool = nn.AdaptiveAvgPool2d(1)

        # shared MLP
        self.mlp = nn.Sequential(
            # Conv2d比Linear方便操作
            # nn.Linear(channel, channel // reduction, bias=False)
            nn.Conv2d(channel, channel // reduction, 1, bias=False),
            # inplace=True直接替换，节省内存
            nn.ReLU(inplace=True),
            # nn.Linear(channel // reduction, channel,bias=False)
            nn.Conv2d(channel // reduction, channel, 1, bias=False)
        )

        # spatial attention
        self.conv = nn.Conv2d(2, 1, kernel_size=spatial_kernel,
                              padding=spatial_kernel // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_out = self.mlp(self.max_pool(x))
        avg_out = self.mlp(self.avg_pool(x))
        channel_out = self.sigmoid(max_out + avg_out)
        x = channel_out * x

        max_out, _ = torch.max(x, dim=1, keepdim=True)
        avg_out = torch.mean(x, dim=1, keepdim=True)
        spatial_out = self.sigmoid(self.conv(torch.cat([max_out, avg_out], dim=1)))
        x = spatial_out * x
        return x

# 基础残差块（参考ResNet结构）
class ResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Identity() if in_channels == out_channels else \
            nn.Conv2d(in_channels, out_channels, 1, bias=False)

    def forward(self, x):
        return F.relu(self.conv(x) + self.shortcut(x))


class DualPathFusion(nn.Module):
    def __init__(self, in_channels=64):
        super(DualPathFusion, self).__init__()

        self.common_path = nn.Sequential(
            ResidualBlock(in_channels, 64),
            BiMamba2_2D(cin=64,cout=32,d_model=64)
        )
        # 差异路径
        self.diff_path = nn.Sequential(
            ResidualBlock(in_channels, 64),
            BiMamba2_2D(cin=64,cout=32,d_model=64)
        )
        # 特征融合
        self.cbam = CBAMLayer(64)  # 两路径concat后通道数翻倍
        self.final_conv = nn.Conv2d(in_channels=64, out_channels=64, kernel_size=1)


    def forward(self, x_vi,x_ir):
        # 双路径处理
        x_common = (x_vi + x_ir) * 0.5
        x_diff = (x_vi - x_ir) * 0.5
        common_feat = self.common_path(x_common)
        diff_feat = self.diff_path(x_diff)

        # 维度对齐与拼接
        fused = torch.cat([common_feat, diff_feat], dim=1)

        # 注意力融合
        attended = self.cbam(fused)

        # 最终输出
        return self.final_conv(attended)


if __name__ == '__main__':
    x = torch.randn(1, 1024, 32, 32)
    net = CBAMLayer(1024)
    y = net.forward(x)
    print(y.shape)