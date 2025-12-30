import torch
import torch.nn as nn
from torchnssd import BiMamba2_2D

class MultiScalePatchEmbedding(nn.Module):
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        # 多尺度卷积分支定义
        self.conv3x3 = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=3, padding=1, groups=in_channels),
            nn.Conv2d(in_channels=embed_dim,
                      out_channels=embed_dim,
                      kernel_size=1,
                      stride=1,
                      padding=0,
                      groups=1),# 逐点卷积
            #nn.BatchNorm2d(embed_dim),
            nn.InstanceNorm2d(num_features=embed_dim, affine=True),
            nn.ReLU()
        )
        # 5x5等价为两次3x3卷积
        self.conv5x5 = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=3, padding=1, groups=in_channels),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=2, dilation=2, groups=embed_dim),
            nn.Conv2d(in_channels=embed_dim,
                      out_channels=embed_dim,
                      kernel_size=1,
                      stride=1,
                      padding=0,
                      groups=1),# 逐点卷积
            #nn.BatchNorm2d(embed_dim),
            nn.InstanceNorm2d(num_features=embed_dim, affine=True),
            nn.ReLU()
        )
        # 7x7等价为三次3x3卷积
        self.conv7x7 = nn.Sequential(
            nn.Conv2d(in_channels, embed_dim, kernel_size=3, padding=1, groups=in_channels),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=3, dilation=3, groups=embed_dim),
            nn.Conv2d(embed_dim, embed_dim, kernel_size=3, padding=3, dilation=3, groups=embed_dim),
            nn.Conv2d(in_channels=embed_dim,
                      out_channels=embed_dim,
                      kernel_size=1,
                      stride=1,
                      padding=0,
                      groups=1),# 逐点卷积
            #nn.BatchNorm2d(embed_dim),
            nn.InstanceNorm2d(num_features=embed_dim, affine=True),
            nn.ReLU()
        )

    def forward(self, x):
        x3 = self.conv3x3(x)
        x5 = self.conv5x5(x)
        x7 = self.conv7x7(x)
        return x3, x5, x7


class LocalFeatureBlock(nn.Module):
    def __init__(self, embed_dim):
        super().__init__()
        # 局部特征提取（Bottleneck结构）
        self.block = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim // 2, 1),
            nn.Conv2d(embed_dim // 2, embed_dim // 2, 3, padding=1, groups=embed_dim // 2),  # DWConv
            nn.Conv2d(embed_dim // 2, embed_dim, 1)
        )

    def forward(self, x):
        identity = x
        x = self.block(x)
        return x + identity  # 跳跃连接


class MPMamba(nn.Module):
    def __init__(self, in_channels, embed_dim):
        super().__init__()
        # 多尺度Patch Embedding
        self.patch_embed = MultiScalePatchEmbedding(in_channels, embed_dim)

        # 局部特征分支
        self.local_block = LocalFeatureBlock(embed_dim)

        # Mamba Blocks（需自定义Mamba模块）
        self.mamba3 = BiMamba2_2D(cin=embed_dim,cout=embed_dim,d_model=64)
        self.mamba5 = BiMamba2_2D(cin=embed_dim,cout=embed_dim,d_model=64)
        self.mamba7 = BiMamba2_2D(cin=embed_dim,cout=embed_dim,d_model=64)

        # 特征融合层
        self.fusion = nn.Conv2d(4 * embed_dim, 2 * embed_dim, 1)  # 输出为64通道

    def forward(self, x):
        # 多尺度特征提取
        x3, x5, x7 = self.patch_embed(x)

        # 局部特征处理
        local_feat = self.local_block(x3)

        # Mamba路径处理（假设MambaBlock支持2D输入）
        m3 = self.mamba3(x3)
        m5 = self.mamba5(x5)
        m7 = self.mamba7(x7)

        # 特征拼接与融合
        out = torch.cat([local_feat, m3, m5, m7], dim=1)  # 通道维度拼接
        out = self.fusion(out)
        return out