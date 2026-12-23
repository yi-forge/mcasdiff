"""MCAS-Diff 单模态条件 U-Net，输入为同一切片的实部和虚部。"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .fatb import FATBlock, WindowSelfAttention
from .checkpoint import discard_retired_weights
from .res_embed import ResolutionEmbedding
from .soft_dc import SoftDataConsistency


def normalization(ch):
    # 自适应组数: 优先32, 否则16, 最小8
    for ng in [32, 16, 8]:
        if ch % ng == 0:
            return nn.GroupNorm(ng, ch)
    return nn.GroupNorm(1, ch)  # fallback: LayerNorm等价


def zero_module(m):
    for p in m.parameters():
        nn.init.zeros_(p)
    return m


def timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) *
                      torch.arange(0, half, dtype=torch.float32,
                                   device=timesteps.device) / half)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
    if dim % 2:
        emb = torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)
    return emb


class Upsample(nn.Module):
    def __init__(self, c, use_conv=True, out_c=None):
        super().__init__()
        self.c, self.out_c = c, out_c or c
        if use_conv:
            self.conv = nn.Conv2d(c, self.out_c, 3, padding=1)

    def forward(self, x):
        x = F.interpolate(x, scale_factor=2, mode="nearest")
        if hasattr(self, 'conv'):
            x = self.conv(x)
        return x


class Downsample(nn.Module):
    def __init__(self, c, use_conv=True, out_c=None):
        super().__init__()
        self.c, self.out_c = c, out_c or c
        self.op = nn.Conv2d(c, self.out_c, 3, stride=2, padding=1) if use_conv \
            else nn.AvgPool2d(2, 2)

    def forward(self, x):
        return self.op(x)


class _FATBSeq(nn.Sequential):
    """FATB序列模块, 兼容TimestepEmbedSequential接口"""

    def forward(self, x, emb=None):
        for layer in self:
            if isinstance(layer, (FATBlock, SpatialResidualBlock)):
                x = layer(x, emb)
            else:
                x = layer(x)
        return x


class SpatialResidualBlock(nn.Module):
    """供消融实验使用的非频域条件残差块，接口与 FATB 一致。"""

    def __init__(self, dim, emb_dim, out_dim=None, use_scale_shift_norm=True):
        super().__init__()
        self.out_dim = out_dim or dim
        self.norm = normalization(dim)
        self.conv1 = nn.Conv2d(dim, self.out_dim, 3, padding=1)
        self.conv2 = nn.Conv2d(self.out_dim, self.out_dim, 3, padding=1)
        self.emb_proj = nn.Linear(emb_dim, self.out_dim * (2 if use_scale_shift_norm else 1))
        self.use_scale_shift_norm = use_scale_shift_norm
        self.skip = nn.Identity() if dim == self.out_dim else nn.Conv2d(dim, self.out_dim, 1)

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm(x)))
        cond = self.emb_proj(F.silu(emb))
        if self.use_scale_shift_norm:
            scale, shift = cond.chunk(2, dim=1)
            h = h * (1 + scale[:, :, None, None]) + shift[:, :, None, None]
        else:
            h = h + cond[:, :, None, None]
        h = self.conv2(F.silu(h))
        return self.skip(x) + h


# ==============================================================================
# MCASDiffUNet
# ==============================================================================

class MCASDiffUNet(nn.Module):
    def __init__(
        self,
        image_size=320, in_channels=2, out_channels=2,
        model_channels=256, num_res_blocks=2,
        channel_mult=(1, 2, 4, 8),
        attention_resolutions="32,16,8",
        num_heads=4, num_head_channels=64,
        window_size=8,
        dropout=0.0, use_fp16=False,
        use_scale_shift_norm=True,
        conv_resample=True, resblock_updown=False,
        num_heads_upsample=-1, use_checkpoint=False,
        ffn_mult=2,
        se_ratio=16,
        use_resolution_condition=True,
        use_fatb=True,
        use_window_attention=True,
        window_attention_downsample_factors=None,
        legacy_window_double_residual=True,
        register_legacy_fusion_parameters=True,
    ):
        super().__init__()
        self.register_load_state_dict_pre_hook(discard_retired_weights)
        self.image_size = image_size
        self.model_channels = model_channels
        self.out_channels = out_channels
        self.num_res_blocks = num_res_blocks
        self.channel_mult = channel_mult
        self.num_heads = num_heads
        self.se_ratio = se_ratio
        self.dtype = torch.float16 if use_fp16 else torch.float32
        self.use_resolution_condition = use_resolution_condition
        self.use_fatb = use_fatb
        self.use_window_attention = use_window_attention

        if window_attention_downsample_factors is not None:
            self.attn_res = tuple(int(x) for x in window_attention_downsample_factors)
        elif isinstance(attention_resolutions, str):
            self.attn_res = tuple(int(x) for x in attention_resolutions.split(","))
        else:
            self.attn_res = attention_resolutions

        if num_heads_upsample == -1:
            num_heads_upsample = num_heads

        emb_dim = model_channels * 4

        # 嵌入层
        self.time_embed = nn.Sequential(
            nn.Linear(model_channels, emb_dim), nn.SiLU(),
            nn.Linear(emb_dim, emb_dim),
        )
        self.res_embed = (ResolutionEmbedding(model_channels, emb_dim)
                          if use_resolution_condition else None)

        def _fatb(dim, out_dim=None):
            if not use_fatb:
                return SpatialResidualBlock(
                    dim=dim, emb_dim=emb_dim, out_dim=out_dim,
                    use_scale_shift_norm=use_scale_shift_norm)
            return FATBlock(dim=dim, emb_dim=emb_dim, num_heads=num_heads,
                            dropout=dropout,
                            use_scale_shift_norm=use_scale_shift_norm,
                            out_dim=out_dim, ffn_mult=ffn_mult,
                            use_checkpoint=use_checkpoint,
                            se_ratio=se_ratio,
                            register_legacy_fusion_parameters=register_legacy_fusion_parameters)

        def _wsa(dim):
            return WindowSelfAttention(dim=dim, window_size=window_size,
                                       num_heads=num_heads, dropout=dropout,
                                       legacy_double_residual=legacy_window_double_residual)

        # ---- 单模态编码器 ----
        self.input_blocks = nn.ModuleList([])
        ichans = []

        ch = int(channel_mult[0] * model_channels)
        self.input_blocks.append(nn.Sequential(
            nn.Conv2d(in_channels, ch, 3, padding=1)))
        ichans.append(ch)

        ds = 1
        for lv, mult in enumerate(channel_mult):
            for _ in range(num_res_blocks):
                och = int(mult * model_channels)
                layers = [_fatb(ch, och)]
                ch = och
                if self.use_window_attention and ds in self.attn_res:
                    layers.append(_wsa(ch))
                self.input_blocks.append(_FATBSeq(*layers))
                ichans.append(ch)
            if lv != len(channel_mult) - 1:
                och = ch
                if resblock_updown:
                    self.input_blocks.append(_FATBSeq(_fatb(ch, och)))
                else:
                    self.input_blocks.append(
                        _FATBSeq(Downsample(ch, conv_resample, och)))
                ch = och
                ichans.append(ch)
                ds *= 2

        # ---- Bottleneck ----
        mid_attention = _wsa(ch) if self.use_window_attention else nn.Identity()
        self.mid_block = _FATBSeq(_fatb(ch), mid_attention, _fatb(ch))

        # ---- 解码器 ----
        self.output_blocks = nn.ModuleList([])
        for lv, mult in list(enumerate(channel_mult))[::-1]:
            for i in range(num_res_blocks + 1):
                ic = ichans.pop()
                och = int(model_channels * mult)
                layers = [_fatb(ch + ic, och)]
                ch = och
                if self.use_window_attention and ds in self.attn_res:
                    layers.append(_wsa(ch))
                if lv and i == num_res_blocks:
                    nxt = int(model_channels * channel_mult[lv - 1])
                    if resblock_updown:
                        layers.append(_fatb(ch, nxt))
                    else:
                        layers.append(Upsample(ch, conv_resample, nxt))
                    ch = nxt
                    ds //= 2
                self.output_blocks.append(_FATBSeq(*layers))

        # ---- Soft DC (可学习门控数据一致性) ----
        self.soft_dc = SoftDataConsistency(time_emb_dim=emb_dim)

        # ---- 输出 ----
        self.out = nn.Sequential(
            normalization(ch), nn.SiLU(),
            zero_module(nn.Conv2d(ch, out_channels, 3, padding=1)),
        )

    def forward(self, x, timesteps, res):
        emb = self.time_embed(timestep_embedding(timesteps, self.model_channels))
        if self.res_embed is not None:
            if res is None:
                raise ValueError("已启用分辨率条件，但前向传播未提供 res=[h_in,w_in,h_out,w_out]。")
            emb = emb + self.res_embed(res)

        # 编码器保留各层特征，供对应的解码层跳接。
        h = x.type(self.dtype)
        hs = []
        h = self.input_blocks[0](h)
        hs.append(h)

        for blk in self.input_blocks[1:]:
            h = blk(h, emb)
            hs.append(h)

        h = self.mid_block(h, emb)

        for blk in self.output_blocks:
            sk = hs.pop() if hs else None
            if sk is not None:
                if sk.shape[2:] != h.shape[2:]:
                    sk = F.interpolate(sk, size=h.shape[2:], mode='nearest')
                h = torch.cat([h, sk], dim=1)
            h = blk(h, emb)

        return self.out(h.type(x.dtype))
