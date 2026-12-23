"""
增强型数据一致性层 (Soft Data Consistency)
==========================================
将PRDDiff中的硬替换式DC升级为门控软融合机制。

原PRDDiff 硬DC:
  x_k[mask==1] = y_k[mask==1]  ← 无条件强制替换

MCAS-Diff 软DC:
  gate = σ(Conv(mask) + MLP(time_emb))
  fused = gate × y_k + (1-gate) × x_k  ← 时间依赖的动态门控融合

优势:
  - 早期timestep (t大, 噪声强): gate→1, 更信任测量值
  - 后期timestep (t小, 噪声弱): gate→0, 更信任预测值
  - 门控与mask结构相关, 边界区域可自适应调整
"""

import torch
import torch.nn as nn


class SoftDataConsistency(nn.Module):
    """
    门控软融合数据一致性层

    替代PRDDiff中 dpm_util.py 的 inver_fp() 硬DC方法。
    引入时间依赖的动态门控参数，实现对测量值和预测值的自适应软融合。

    Args:
        time_emb_dim: 时间嵌入维度（用于门控计算）
        hidden_dim: 门控网络隐藏层维度
    """

    def __init__(self, time_emb_dim: int = 256, hidden_dim: int = 64):
        super().__init__()
        # 对mask的空间卷积处理（提取mask的结构信息）
        self.mask_conv = nn.Sequential(
            nn.Conv2d(2, hidden_dim, 3, padding=1),  # mask的实部和虚部
            nn.GELU(),
            nn.Conv2d(hidden_dim, hidden_dim, 3, padding=1),
        )

        # 时间嵌入投影
        self.time_proj = nn.Sequential(
            nn.Linear(time_emb_dim, hidden_dim),
            nn.GELU(),
        )

        # 门控生成网络
        self.gate_head = nn.Sequential(
            nn.Conv2d(hidden_dim * 2, hidden_dim, 1),
            nn.GELU(),
            nn.Conv2d(hidden_dim, 1, 1),
            nn.Sigmoid(),  # 输出范围 [0, 1]
        )

    def forward(self, pred_x0: torch.Tensor, y: torch.Tensor,
                mask: torch.Tensor, time_emb: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_x0: [B, 2, H, W] 模型预测的x0（图像域，实部+虚部）
            y:      [B, 2, H, W] 原始LR测量图像
            mask:   [B, H, W, 2] 或 [B, 2, H, W] k空间掩码
            time_emb: [B, time_emb_dim] 时间步嵌入
        Returns:
            [B, 2, H, W] DC校正后的图像
        """
        B, C, H, W = pred_x0.shape

        # ---- 1. 转换到k空间 ----
        # 使用FFT（注意: 实际使用时需要调用fastmri.fft2c）
        # 此处暂用torch的FFT作为占位
        pred_k = self._fft2c(pred_x0)  # [B, H, W, 2] 复数k空间
        y_k = self._fft2c(y)           # [B, H, W, 2]

        # ---- 2. 处理mask ----
        if mask.dim() == 4 and mask.shape[1] == 2:
            # mask shape: [B, 2, H, W] → [B, H, W, 2]
            mask = mask.permute(0, 2, 3, 1)
        # mask现在是 [B, H, W, 2] 或 [1/?, H, W, 2]

        # ---- 3. 计算门控 ----
        # mask结构特征
        mask_for_conv = mask.permute(0, 3, 1, 2).float()  # [B, 2, H, W]
        # 确保batch维度一致
        if mask_for_conv.shape[0] != B:
            mask_for_conv = mask_for_conv.expand(B, -1, -1, -1)

        mask_feat = self.mask_conv(mask_for_conv)  # [B, hidden_dim, H, W]

        # 时间特征
        time_feat = self.time_proj(time_emb)  # [B, hidden_dim]
        time_feat = time_feat.unsqueeze(-1).unsqueeze(-1).expand(-1, -1, H, W)

        # 融合 + 门控生成
        combined = torch.cat([mask_feat, time_feat], dim=1)  # [B, 2*hidden_dim, H, W]
        gate = self.gate_head(combined)  # [B, 1, H, W]

        # ---- 4. 软融合 ----
        # gate: [B, 1, H, W] → 扩展到复数维度 [B, H, W, 1]
        gate_k = gate.permute(0, 2, 3, 1)  # [B, H, W, 1]

        # 在k空间融合: fused_k = gate * y_k + (1-gate) * pred_k
        fused_k = gate_k * y_k + (1 - gate_k) * pred_k

        # ---- 5. 逆傅里叶变换回图像域 ----
        fused_x0 = self._ifft2c(fused_k)  # [B, 2, H, W]

        return fused_x0

    def _fft2c(self, x: torch.Tensor) -> torch.Tensor:
        """
        将图像域复数数据 [B, 2, H, W] 转换到k空间 [B, H, W, 2]
        实际部署时替换为 fastmri.fft2c
        """
        # 构建复数张量: 实部 + i*虚部
        x_complex = torch.complex(x[:, 0], x[:, 1])  # [B, H, W]
        k_complex = torch.fft.fft2(x_complex)
        k_complex = torch.fft.fftshift(k_complex)
        # 返回实部和虚部拼接
        k_real = k_complex.real
        k_imag = k_complex.imag
        return torch.stack([k_real, k_imag], dim=-1)  # [B, H, W, 2]

    def _ifft2c(self, k: torch.Tensor) -> torch.Tensor:
        """
        将k空间复数数据 [B, H, W, 2] 转换回图像域 [B, 2, H, W]
        实际部署时替换为 fastmri.ifft2c
        """
        k_complex = torch.complex(k[..., 0], k[..., 1])  # [B, H, W]
        k_complex = torch.fft.ifftshift(k_complex)
        x_complex = torch.fft.ifft2(k_complex)
        x_real = x_complex.real
        x_imag = x_complex.imag
        return torch.stack([x_real, x_imag], dim=1)  # [B, 2, H, W]


class HardDataConsistency(nn.Module):
    """
    硬数据一致性层（保留作为对比基线）
    完全等价于PRDDiff中 dpm_util.py 的 inver_fp() 方法
    """

    def forward(self, pred_x0: torch.Tensor, y: torch.Tensor,
                mask: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred_x0: [B, 2, H, W] 预测图像
            y:      [B, 2, H, W] 测量图像
            mask:   [B, H, W, 2] 或兼容格式 k空间掩码
        Returns:
            [B, 2, H, W] DC校正后图像
        """
        # 转换到k空间
        x_complex = torch.complex(pred_x0[:, 0], pred_x0[:, 1])
        pred_k = torch.fft.fftshift(torch.fft.fft2(x_complex))

        y_complex = torch.complex(y[:, 0], y[:, 1])
        y_k = torch.fft.fftshift(torch.fft.fft2(y_complex))

        # 处理mask格式
        if mask.dim() == 4 and mask.shape[-1] == 2:
            mask_2d = mask[..., 0]  # 取第一个通道作为mask
        elif mask.dim() == 4:
            mask_2d = mask[:, 0] if mask.shape[1] == 2 else mask[:, 0, :, :]
        else:
            mask_2d = mask

        # 硬替换: 在mask=1的区域用测量值替换预测值
        inv_mask = 1.0 - mask_2d.float()
        fused_k = pred_k * inv_mask + y_k * mask_2d.float()

        # 逆变换回图像域
        fused_complex = torch.fft.ifft2(torch.fft.ifftshift(fused_k))
        fused_real = fused_complex.real
        fused_imag = fused_complex.imag

        return torch.stack([fused_real, fused_imag], dim=1)
