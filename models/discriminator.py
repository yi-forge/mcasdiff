"""
PatchGAN 判别器 —— 用于 GAN 对抗训练治 L2 平滑
====================================================
背景：MCAS-Diff 训练 target=self.xs(低频GT) + L2 条件均值，天然抹平高频纹理，
      导致 PSNR 高、SSIM 低(平滑)。full_gt_prob 只补"完整GT监督"，不改变 L2
      抹平本质。这里引入 PatchGAN 对抗损失：判别器区分"真实 MRI 幅值图"与
      "生成器输出幅值图"，强迫生成器恢复高频纹理。

设计：
  - pix2pix NLayerDiscriminator 变体，输入单通道幅值图 [B,1,H,W]。
  - 输出 [B,1,h,w] patch 真假得分（每 patch 独立判别，感受野 ~70×70）。
  - 训练用 LSGAN(MSE) 损失（在 ddp_model.py 实现），比 vanilla GAN(BCE)
    更稳定、梯度不饱和，适合与扩散模型结合。
"""

import torch
import torch.nn as nn


class PatchGANDiscriminator(nn.Module):
    """PatchGAN 判别器（pix2pix 风格）

    Args:
        in_channels:   输入通道数（幅值图=1）
        base_channels: 首层卷积通道数（默认 64）
        n_layers:      下采样层数（默认 3 → 感受野 ~70×70）
    """

    def __init__(self, in_channels=1, base_channels=64, n_layers=3):
        super().__init__()
        self.n_layers = n_layers

        # 第一层：无 InstanceNorm（pix2pix 惯例，保留原始幅值分布信息）
        sequence = [
            nn.Conv2d(in_channels, base_channels, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        # 下采样层：通道翻倍，stride=2 缩小分辨率
        channels = base_channels
        for i in range(1, n_layers):
            prev_channels = channels
            channels = min(base_channels * (2 ** i), 512)
            sequence += [
                nn.Conv2d(prev_channels, channels, kernel_size=4, stride=2, padding=1),
                nn.InstanceNorm2d(channels),
                nn.LeakyReLU(0.2, inplace=True),
            ]

        # 后续层：stride=1 保持分辨率，扩大感受野
        prev_channels = channels
        channels = min(base_channels * (2 ** n_layers), 512)
        sequence += [
            nn.Conv2d(prev_channels, channels, kernel_size=4, stride=1, padding=1),
            nn.InstanceNorm2d(channels),
            nn.LeakyReLU(0.2, inplace=True),
        ]

        # 输出层：1 通道 patch 真假得分
        sequence += [nn.Conv2d(channels, 1, kernel_size=4, stride=1, padding=1)]

        self.model = nn.Sequential(*sequence)

    def forward(self, x):
        """x: [B, 1, H, W] 幅值图 → [B, 1, h, w] patch 真假得分"""
        return self.model(x)
