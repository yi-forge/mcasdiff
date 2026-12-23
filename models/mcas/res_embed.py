"""
分辨率感知Token注入模块 (Resolution Embedding)
==============================================
将输入/输出分辨率信息编码为条件嵌入，以AdaLN风格注入模型。

PRDDiff 原始方案:
  res = [h_in, w_in, h_out, w_out] → MLP(4→dim*4→dim)
  问题: 4维向量信息容量有限

MCAS-Diff 改进方案:
  res_vec → MLP → res_embed
  注入方式: AdaLN调制 γ, β = Linear(res_embed)
  output = γ × LayerNorm(x) + β
  与时间嵌入合并作为总条件
"""

import math
import torch
import torch.nn as nn


class ResolutionEmbedding(nn.Module):
    """
    分辨率条件嵌入模块

    将 [h_in, w_in, h_out, w_out] 四维分辨率信息编码为高维嵌入向量，
    采用AdaLN (Adaptive Layer Normalization) 风格注入特征。

    Args:
        model_channels: 模型基础通道数（用于确定嵌入维度）
        embed_dim: 输出嵌入维度（默认 model_channels * 4）
        flip_sin_to_cos: 是否翻转sin/cos顺序
        downscale_freq_shift: 频率缩放因子
    """

    def __init__(
        self,
        model_channels: int = 256,
        embed_dim: int = None,
        flip_sin_to_cos: bool = True,
        downscale_freq_shift: float = 0.0,
    ):
        super().__init__()
        self.model_channels = model_channels
        self.embed_dim = embed_dim or model_channels * 4
        self.flip_sin_to_cos = flip_sin_to_cos
        self.downscale_freq_shift = downscale_freq_shift

        # 将4维分辨率向量编码为高维嵌入
        # 使用正弦位置编码风格的处理
        half_dim = model_channels // 2

        # 分辨率嵌入MLP（注意: 输入是4*model_channels的正弦编码后向量）
        half_dim = model_channels // 2
        sin_cos_dim = 4 * (half_dim * 2)  # 每个分辨率维度编码为model_channels维
        self.res_mlp = nn.Sequential(
            nn.Linear(sin_cos_dim, model_channels),
            nn.SiLU(),
            nn.Linear(model_channels, model_channels),
        )

        # 最终嵌入投影
        self.res_embed = nn.Sequential(
            nn.Linear(model_channels, self.embed_dim),
            nn.SiLU(),
            nn.Linear(self.embed_dim, self.embed_dim),
        )

    def forward(self, res: torch.Tensor) -> torch.Tensor:
        """
        Args:
            res: [B, 4] 分辨率信息 [h_in, w_in, h_out, w_out]
        Returns:
            [B, embed_dim] 分辨率条件嵌入
        """
        # 正弦编码
        half_dim = self.model_channels // 2
        freq = torch.exp(
            -math.log(10000) * torch.arange(0, half_dim, device=res.device).float() / half_dim
        )
        freq = freq * (1 + self.downscale_freq_shift)

        # ---- 尺度-频率耦合: 显式尺度比 s = h_out / h_in ----
        # 大尺度(s大)需恢复更多高频，调制频率让网络对尺度语义更敏感，
        # 而非仅从绝对尺寸间接推断放大倍数。
        scale = res[:, 2] / (res[:, 0] + 1e-8)  # [B] 放大倍数
        scale_log = torch.log(scale.clamp(min=1.0) + 1e-8).unsqueeze(-1)  # [B, 1]
        freq = freq.unsqueeze(0) * (1.0 + scale_log)  # [B, half_dim]

        # 对每个分辨率维度做正弦编码
        res_expanded = res.unsqueeze(-1)  # [B, 4, 1]
        angles = res_expanded * freq.unsqueeze(1)  # [B, 4, half_dim]

        if self.flip_sin_to_cos:
            emb = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
        else:
            emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

        # 展平 + MLP
        emb = emb.flatten(1)  # [B, 4 * model_channels]
        emb = self.res_mlp(emb)  # [B, model_channels]
        emb = self.res_embed(emb)  # [B, embed_dim]

        return emb


def get_res_embedding(
    res: torch.Tensor,
    model_channels: int,
    flip_sin_to_cos: bool = True,
    downscale_freq_shift: float = 0.0,
) -> torch.Tensor:
    """
    函数式接口：将分辨率信息编码为嵌入向量
    兼容PRDDiff中 nn.py 的 get_res_embedding 接口

    Args:
        res: [B, 4] 分辨率信息
        model_channels: 模型基础通道数
        flip_sin_to_cos: 是否翻转sin/cos
        downscale_freq_shift: 频率缩放
    Returns:
        [B, model_channels] 嵌入向量（用于时间嵌入的追加）
    """
    half_dim = model_channels // 2
    freq = torch.exp(
        -math.log(10000) * torch.arange(0, half_dim, device=res.device).float() / half_dim
    )
    freq = freq * (1 + downscale_freq_shift)

    res_expanded = res.unsqueeze(-1)
    angles = res_expanded * freq

    if flip_sin_to_cos:
        emb = torch.cat([torch.cos(angles), torch.sin(angles)], dim=-1)
    else:
        emb = torch.cat([torch.sin(angles), torch.cos(angles)], dim=-1)

    return emb.flatten(1)
