"""
频率感知Transformer块 (Frequency-Aware Transformer Block)
========================================================
MCAS-Diff 的核心创新模块，通过离散小波变换(DWT)将特征图分解为四个频带，
对不同频带采用差异化的处理策略，实现"因频制策"的设计理念。

频带处理策略:
  - LL (低频): 密集全局自注意力 — 建模全局解剖结构
  - LH (水平高频): 扩张窗口卷积 — 捕获水平方向纹理
  - HL (垂直高频): 扩张窗口卷积 — 捕获垂直方向纹理
  - HH (对角高频): 细粒度卷积 — 局部微纹理处理
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==============================================================================
# DWT / IWT 小波变换工具函数 (CUDA优化版: F.conv2d 替代 Python 索引)
# ==============================================================================

def _get_haar_kernels(device, dtype):
    """Haar小波正变换核 [4, 1, 2, 2] — 分析滤波器组"""
    h = 0.5  # Haar归一化系数: 1/2 (使重建时无需额外缩放)
    return torch.tensor([
        [[ h,  h], [ h,  h]],   # LL: 行列均低通
        [[ h, -h], [ h, -h]],   # LH: 行低通 列高通
        [[ h,  h], [-h, -h]],   # HL: 行高通 列低通
        [[ h, -h], [-h,  h]],   # HH: 行列均高通
    ], device=device, dtype=dtype).unsqueeze(1)  # [4, 1, 2, 2]


def _get_haar_kernels_inv(device, dtype):
    """Haar小波逆变换核 — 与正变换核完全相同（正交Haar的对称性）"""
    return _get_haar_kernels(device, dtype)


def dwt_2d(x: torch.Tensor) -> tuple:
    """
    CUDA优化版二维Haar DWT (F.conv2d实现)
    输入 [B, C, H, W] → 四个子带各 [B, C, H/2, W/2]
    数学等价于原Python逐元素版，但利用GPU TensorCore加速
    """
    B, C, H, W = x.shape
    k = _get_haar_kernels(x.device, x.dtype)  # [4, 1, 2, 2]
    # 每个通道独立输出4个滤波结果(LL/LH/HL/HH)
    # kernel: [B*C*4, 1, 2, 2], groups=B*C
    kernel = k.repeat(B * C, 1, 1, 1)  # [B*C*4, 1, 2, 2]
    x_rs = x.reshape(1, B * C, H, W)
    y = F.conv2d(x_rs, kernel, stride=2, groups=B * C)
    # y: [1, B*C*4, H/2, W/2] → [B, C, 4, H/2, W/2]
    y = y.reshape(B, C, 4, H // 2, W // 2)
    return y[:, :, 0], y[:, :, 1], y[:, :, 2], y[:, :, 3]


def iwt_2d(LL: torch.Tensor, LH: torch.Tensor,
           HL: torch.Tensor, HH: torch.Tensor) -> torch.Tensor:
    """
    CUDA优化版二维Haar逆DWT (F.conv_transpose2d实现)
    四个子带各 [B, C, H/2, W/2] → 重建 [B, C, H, W]
    每组的4个子带输入 → 1个重建通道输出
    """
    B, C, Hh, Wh = LL.shape
    device, dtype = LL.device, LL.dtype
    # 拼合: [B, C, 4, Hh, Wh] → [1, B*C*4, Hh, Wh]
    y = torch.stack([LL, LH, HL, HH], dim=2).reshape(1, B * C * 4, Hh, Wh)
    # 逆核: conv_transpose2d with groups=B*C
    # kernel shape: [in_channels, out_per_group, H, W] = [B*C*4, 1, 2, 2]
    k = _get_haar_kernels_inv(device, dtype)  # [4, 1, 2, 2]
    kernel = k.repeat(B * C, 1, 1, 1)  # [B*C*4, 1, 2, 2]
    x = F.conv_transpose2d(y, kernel, stride=2, groups=B * C)
    return x.reshape(B, C, Hh * 2, Wh * 2)


# ==============================================================================
# 频带处理子模块
# ==============================================================================

class GlobalSelfAttention(nn.Module):
    """密集全局自注意力 — 用于LL低频子带"""

    def __init__(self, dim: int, num_heads: int = 8, dropout: float = 0.0,
                 max_tokens: int = 4096):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.max_tokens = max_tokens
        assert self.head_dim * num_heads == dim, "dim必须能被num_heads整除"

        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)

        # 当token数过多时使用的轻量回退卷积
        self.fallback_conv = nn.Sequential(
            nn.Conv2d(dim, dim, 3, padding=1, groups=dim),
            nn.Conv2d(dim, dim, 1),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        N = H * W

        # 如果token数超过限制，使用轻量卷积回退
        if N > self.max_tokens:
            return self.fallback_conv(x)

        # 展平为序列: [B, N, C]
        x_flat = x.flatten(2).transpose(1, 2)

        qkv = self.qkv(x_flat).reshape(B, -1, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)  # [3, B, num_heads, N, head_dim]
        q, k, v = qkv[0], qkv[1], qkv[2]

        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(B, -1, C)
        out = self.proj(out)
        out = out.transpose(1, 2).reshape(B, C, H, W)
        return out


class DilatedWindowConv(nn.Module):
    """扩张窗口卷积 — 用于LH/HL边缘子带"""

    def __init__(self, dim: int, dilation: int = 2, kernel_size: int = 3):
        super().__init__()
        padding = dilation * (kernel_size // 2)
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size, padding=padding,
                      dilation=dilation, groups=dim),  # 深度可分离
            nn.Conv2d(dim, dim, 1),  # 逐点卷积
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class FineGrainedConv(nn.Module):
    """细粒度卷积 — 用于HH对角高频子带"""

    def __init__(self, dim: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size, padding=kernel_size // 2,
                      groups=dim),  # 深度可分离
            nn.Conv2d(dim, dim, 1),  # 逐点卷积
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class AdaptiveFusion(nn.Module):
    """自适应频带融合 — 学习四个频带的最优融合权重"""

    def __init__(self, dim: int):
        super().__init__()
        # 用于计算融合权重的轻量网络
        self.weight_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(dim * 4, dim * 2),
            nn.GELU(),
            nn.Linear(dim * 2, 4),  # 输出4个权重
        )

    def forward(self, ll, lh, hl, hh):
        """
        四个输入: [B, C, H, W] 各子带
        返回: [B, C, H, W] 融合后特征
        """
        # 拼接四个子带的全局池化特征
        cat_feats = torch.cat([ll, lh, hl, hh], dim=1)  # [B, 4C, H, W]
        weights = self.weight_net(cat_feats)  # [B, 4]
        weights = F.softmax(weights, dim=1)  # 归一化

        # 加权融合
        w = weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  # [B, 4, 1, 1, 1]
        fused = (w[:, 0] * ll + w[:, 1] * lh +
                 w[:, 2] * hl + w[:, 3] * hh)
        return fused


# ==============================================================================
# FATBlock 主模块
# ==============================================================================

class FATBlock(nn.Module):
    """
    频率感知Transformer块 (Frequency-Aware Transformer Block)

    替代PRDDiff中的ResBlock，将特征图通过DWT分解为四个频带，
    对每个频带采用最适合其特性的计算算子，实现"因频制策"。

    Args:
        dim: 特征通道数
        emb_dim: 时间/条件嵌入维度
        num_heads: 全局自注意力头数（用于LL子带）
        dropout: Dropout比率
        use_checkpoint: 是否使用梯度检查点（节省显存）
    """

    def __init__(
        self,
        dim: int,
        emb_dim: int = 1024,
        num_heads: int = 8,
        dropout: float = 0.0,
        use_checkpoint: bool = False,
        use_scale_shift_norm: bool = True,
        out_dim: int = None,
        ffn_mult: int = 2,  # FFN扩展比，默认2x（原4x太大）
        se_ratio: int = 16,  # SE通道注意力压缩比(0=关闭)
        register_legacy_fusion_parameters: bool = True,
    ):
        super().__init__()
        self.dim = dim
        self.out_dim = out_dim or dim
        self.emb_dim = emb_dim
        self.use_checkpoint = use_checkpoint
        self.use_scale_shift_norm = use_scale_shift_norm

        # 输入层归一化
        self.norm_in = nn.LayerNorm(dim)

        # 四个频带的专门处理模块
        self.ll_attn = GlobalSelfAttention(dim, num_heads, dropout)
        self.lh_conv = DilatedWindowConv(dim, dilation=2)
        self.hl_conv = DilatedWindowConv(dim, dilation=2)
        self.hh_conv = FineGrainedConv(dim)

        # 历史检查点中包含 fusion 参数，但当前正式前向并未使用该模块。
        # 默认保留参数以兼容既有检查点；新模型可关闭以避免保存无效参数。
        self.fusion = AdaptiveFusion(dim) if register_legacy_fusion_parameters else None

        # 条件嵌入投影
        self.emb_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(emb_dim, dim * 2 if use_scale_shift_norm else dim),
        )

        # SE通道注意力（轻量，仅增加~0.1%参数）
        self.se = None
        if se_ratio > 0:
            self.se = nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
                nn.Linear(dim, max(1, dim // se_ratio)),
                nn.ReLU(),
                nn.Linear(max(1, dim // se_ratio), dim),
                nn.Sigmoid(),
            )

        # FFN (前馈网络) — ffn_mult控制扩展比
        ffn_hidden = dim * ffn_mult
        self.ffn = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Linear(dim, ffn_hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ffn_hidden, self.out_dim),
            nn.Dropout(dropout),
        )

        # 如果输入输出通道不同，添加跳跃连接投影
        self.skip_proj = None
        if dim != self.out_dim:
            self.skip_proj = nn.Conv2d(dim, self.out_dim, 1)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        if self.use_checkpoint and self.training:
            return torch.utils.checkpoint.checkpoint(
                self._forward, x, emb, use_reentrant=False
            )
        return self._forward(x, emb)

    def _forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """
        FATB 核心前向逻辑
        """
        # ---- 1. 输入归一化 ----
        shortcut = x
        B, C, H, W = x.shape

        # ---- 2. DWT分解为四个频带 ----
        x_norm = self.norm_in(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2)
        LL, LH, HL, HH = dwt_2d(x_norm)

        # ---- 3. 各频带差异化处理 ----
        LL = self.ll_attn(LL)    # 全局自注意力
        LH = self.lh_conv(LH)    # 扩张窗口卷积
        HL = self.hl_conv(HL)    # 扩张窗口卷积
        HH = self.hh_conv(HH)    # 细粒度卷积

        # ---- 4. 自适应融合 + IWT逆变换 ----
        h = iwt_2d(LL, LH, HL, HH)

        # ---- 5. 条件注入（时间 + 分辨率） ----
        emb_out = self.emb_proj(emb)  # [B, dim] 或 [B, dim*2]

        if self.use_scale_shift_norm:
            scale, shift = emb_out.chunk(2, dim=1)
            h = h * (1 + scale.unsqueeze(-1).unsqueeze(-1)) + shift.unsqueeze(-1).unsqueeze(-1)
        else:
            h = h + emb_out.unsqueeze(-1).unsqueeze(-1)

        # ---- 5.5 SE通道注意力 ----
        if self.se is not None:
            se_w = self.se(h)  # [B, C]
            h = h * se_w.unsqueeze(-1).unsqueeze(-1)

        # ---- 6. FFN (前馈网络) ----
        h_flat = h.permute(0, 2, 3, 1)  # [B, H, W, C]
        h_flat = self.ffn(h_flat)
        h = h_flat.permute(0, 3, 1, 2)  # [B, C, H, W]

        # ---- 7. 残差连接 ----
        if self.skip_proj is not None:
            shortcut = self.skip_proj(shortcut)
        return shortcut + h


class WindowSelfAttention(nn.Module):
    """
    Swin风格的窗口自注意力
    在编码器、瓶颈和解码器中计算窗口内自注意力
    """

    def __init__(self, dim: int, window_size: int = 8,
                 num_heads: int = 8, dropout: float = 0.0,
                 legacy_double_residual: bool = True):
        super().__init__()
        self.dim = dim
        self.window_size = window_size
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        assert self.head_dim * num_heads == dim

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, dim * 3)
        self.proj = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        # 旧实现会在窗口内部和窗口外各加一次残差。保留兼容开关，
        # 新训练建议关闭，使窗口注意力仅保留一次残差连接。
        self.legacy_double_residual = legacy_double_residual

        # 相对位置偏置
        self.rel_pos_bias = nn.Parameter(
            torch.zeros(2 * window_size - 1, 2 * window_size - 1, num_heads)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x: [B, C, H, W]
        返回: [B, C, H, W]
        """
        B, C, H, W = x.shape
        shortcut = x

        # 如果尺寸不能被窗口大小整除，进行填充
        ws = self.window_size
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_h > 0 or pad_w > 0:
            x = F.pad(x, (0, pad_w, 0, pad_h))

        _, _, Hp, Wp = x.shape

        # 重塑为窗口: [B, C, Hp, Wp] → [B*num_windows, ws*ws, C]
        x = x.permute(0, 2, 3, 1)  # [B, Hp, Wp, C]
        x_windows = x.reshape(B, Hp // ws, ws, Wp // ws, ws, C)
        x_windows = x_windows.permute(0, 1, 3, 2, 4, 5).reshape(-1, ws * ws, C)

        # 窗口内自注意力
        x_norm = self.norm(x_windows)
        qkv = self.qkv(x_norm).reshape(-1, ws * ws, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]

        scale = self.head_dim ** -0.5
        attn = (q @ k.transpose(-2, -1)) * scale

        # 添加相对位置偏置
        attn = attn + self._get_rel_pos_bias(ws, attn.device)
        attn = F.softmax(attn, dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(-1, ws * ws, C)
        out = self.proj(out)
        out = out + x_windows  # 残差

        # 恢复原始形状
        out = out.reshape(B, Hp // ws, Wp // ws, ws, ws, C)
        out = out.permute(0, 1, 3, 2, 4, 5).reshape(B, Hp, Wp, C)

        # 移除填充
        if pad_h > 0 or pad_w > 0:
            out = out[:, :H, :W, :]

        out = out.permute(0, 3, 1, 2)  # [B, C, H, W]
        return shortcut + out if self.legacy_double_residual else out

    def _get_rel_pos_bias(self, ws: int, device: torch.device) -> torch.Tensor:
        """生成窗口内的相对位置偏置"""
        coords_h = torch.arange(ws, device=device)
        coords_w = torch.arange(ws, device=device)
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing='ij'))
        coords_flatten = coords.reshape(2, ws * ws)

        rel_coords = coords_flatten[:, :, None] - coords_flatten[:, None, :]
        rel_coords = rel_coords.permute(1, 2, 0)

        rel_coords[:, :, 0] += ws - 1
        rel_coords[:, :, 1] += ws - 1

        rel_pos_bias = self.rel_pos_bias[rel_coords[:, :, 0], rel_coords[:, :, 1]]
        rel_pos_bias = rel_pos_bias.permute(2, 0, 1).unsqueeze(0)  # [1, nH, N, N]
        return rel_pos_bias
