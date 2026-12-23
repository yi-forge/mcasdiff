"""
MCAS-Diff 损失函数模块
======================
在PRDDiff原有双域MSE损失基础上，扩展为四项加权组合损失:

  总损失 = λ₁·L_freq + λ₂·L_percep + λ₃·L_contrast + λ₄·L_dc

1. L_freq (频率域损失): 在k空间直接监督高频频谱恢复
2. L_percep (感知损失): VGG特征空间约束感知质量
3. L_contrast (对比度一致性损失): 边缘梯度一致性约束
4. L_dc (数据一致性损失): 惩罚DC操作前后的k空间差异
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

# ==============================================================================
# 原始PRDDiff MatchingLoss（保留兼容）
# ==============================================================================


class MatchingLoss(nn.Module):
    """
    PRDDiff原始匹配损失（L1/L2）
    保留用于兼容性，新功能推荐使用 MCASLoss
    """

    def __init__(self, loss_type: str = "l2", is_weighted: bool = False):
        super().__init__()
        self.is_weighted = is_weighted

        if loss_type == "l1":
            self.loss_fn = F.l1_loss
        elif loss_type == "l2":
            self.loss_fn = F.mse_loss
        elif loss_type == "smooth_l1":
            self.loss_fn = F.smooth_l1_loss
        else:
            raise NotImplementedError(f"不支持的损失类型: {loss_type}")

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if self.is_weighted:
            # 按幅值加权
            with torch.no_grad():
                weight = torch.abs(target) + 1e-8
                weight = weight / weight.mean()
            return (self.loss_fn(pred, target, reduction='none') * weight).mean()
        return self.loss_fn(pred, target)


# ==============================================================================
# MCAS-Diff 四项组合损失
# ==============================================================================


class FrequencyLoss(nn.Module):
    """
    频率域损失 L_freq

    在k空间直接计算预测值和目标值之间的L1/L2损失，
    专门监督高频频谱分量的恢复精度。

    与PRDDiff中仅在图像域计算MSE不同，L_freq直接在k空间操作，
    对高频分量给予隐式的更大权重（因为k空间边缘的值通常较小）。
    """

    def __init__(self, loss_type: str = "l1"):
        super().__init__()
        if loss_type == "l1":
            self.loss_fn = F.l1_loss
        elif loss_type == "l2":
            self.loss_fn = F.mse_loss
        else:
            self.loss_fn = F.l1_loss

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   [B, 2, H, W] 预测图像（实部+虚部）
            target: [B, 2, H, W] 目标图像（实部+虚部）
        Returns:
            频率域标量损失
        """
        # 转换到k空间
        pred_complex = torch.complex(pred[:, 0], pred[:, 1])
        target_complex = torch.complex(target[:, 0], target[:, 1])

        pred_k = torch.fft.fftshift(torch.fft.fft2(pred_complex))
        target_k = torch.fft.fftshift(torch.fft.fft2(target_complex))

        # 在k空间计算L1损失
        loss = self.loss_fn(torch.abs(pred_k), torch.abs(target_k)) + \
               self.loss_fn(pred_k.real, target_k.real) + \
               self.loss_fn(pred_k.imag, target_k.imag)

        return loss / 3.0


class VGGPerceptualLoss(nn.Module):
    """
    VGG19 感知损失

    用预训练 VGG19 提取多层特征，在特征空间计算 L1。
    输入转为3通道灰度 → VGG → 取第 3/8/17 层 (对应 relu1_2, relu2_2, relu3_4)
    """

    def __init__(self, layer_indices=(3, 8, 17)):
        super().__init__()
        from torchvision import models
        vgg = models.vgg19(weights=models.VGG19_Weights.IMAGENET1K_V1).features.eval()
        for p in vgg.parameters():
            p.requires_grad = False

        # 只保留到需要的最后一层
        self.vgg = nn.Sequential(*list(vgg.children())[:max(layer_indices) + 1])
        self.layer_indices = layer_indices

    def _extract(self, x):
        """x: [B, 1, H, W] → 转3通道 → VGG, 逐层取中间特征"""
        x3 = x.repeat(1, 3, 1, 1)
        feats = []
        for i, layer in enumerate(self.vgg):
            x3 = layer(x3)
            if i in self.layer_indices:
                feats.append(x3)
        return feats

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_mag = torch.sqrt(pred[:, 0:1] ** 2 + pred[:, 1:2] ** 2 + 1e-8)
        target_mag = torch.sqrt(target[:, 0:1] ** 2 + target[:, 1:2] ** 2 + 1e-8)
        feats_p = self._extract(pred_mag)
        feats_t = self._extract(target_mag)
        loss = 0.0
        for fp, ft in zip(feats_p, feats_t):
            loss += F.l1_loss(fp, ft)
        return loss / len(feats_p)


class PerceptualLoss(VGGPerceptualLoss):
    """别名，保持接口兼容"""
    pass


class ContrastLoss(nn.Module):
    """
    对比度/结构一致性损失 L_contrast (稳定版)

    幅值L1 + SSIM风格局部统计匹配。
    """

    def __init__(self, window_size=8):
        super().__init__()
        self.ws = window_size

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_mag = torch.sqrt(pred[:, 0:1] ** 2 + pred[:, 1:2] ** 2 + 1e-8)
        target_mag = torch.sqrt(target[:, 0:1] ** 2 + target[:, 1:2] ** 2 + 1e-8)
        # 幅值L1
        loss_mag = F.l1_loss(pred_mag, target_mag)
        # 局部对比度: avg_pool后做L1
        pred_lp = F.avg_pool2d(pred_mag, self.ws, self.ws)
        tgt_lp = F.avg_pool2d(target_mag, self.ws, self.ws)
        loss_local = F.l1_loss(pred_lp, tgt_lp)
        return loss_mag + 0.1 * loss_local


class DCConsistencyLoss(nn.Module):
    """
    数据一致性损失 L_dc

    惩罚Soft DC操作前后的k空间差异，
    鼓励门控参数学习到合理的融合比例。
    """

    def forward(self, pred_k: torch.Tensor, gt_k: torch.Tensor,
                mask: torch.Tensor = None) -> torch.Tensor:
        """
        Args:
            pred_k: [B, H, W] 复数k空间（预测）
            gt_k:   [B, H, W] 复数k空间（目标）
            mask:   [B, H, W] 或 None k空间掩码
        Returns:
            DC一致性标量损失
        """
        if mask is not None:
            # 仅在mask区域内计算
            mask_f = mask.float().to(pred_k.device)
            diff = torch.abs(pred_k - gt_k) * mask_f
            return diff.sum() / (mask_f.sum() + 1e-8)
        else:
            return F.l1_loss(torch.abs(pred_k), torch.abs(gt_k))


# ==============================================================================
# MCAS-Diff 组合损失
# ==============================================================================


class MCASLoss(nn.Module):
    """
    MCAS-Diff 四项加权组合损失

    总损失 = λ₁·L_freq + λ₂·L_percep + λ₃·L_contrast + λ₄·L_dc

    Args:
        freq_weight: 频率域损失权重 λ₁ (默认1.0)
        percep_weight: 感知损失权重 λ₂ (默认0.1)
        contrast_weight: 对比度一致性权重 λ₃ (默认0.05)
        dc_weight: DC一致性权重 λ₄ (默认0.5)
        use_percep: 是否使用感知损失
        use_contrast: 是否使用对比度损失
    """

    def __init__(
        self,
        freq_weight: float = 1.0,
        percep_weight: float = 0.1,
        contrast_weight: float = 0.05,
        dc_weight: float = 0.5,
        loss_type: str = "l2",
        use_percep: bool = True,
        use_contrast: bool = True,
    ):
        super().__init__()

        self.freq_weight = freq_weight
        self.percep_weight = percep_weight
        self.contrast_weight = contrast_weight
        self.dc_weight = dc_weight

        # 基础损失（保留PRDDiff兼容）
        if loss_type == "l1":
            self.base_loss = F.l1_loss
        else:
            self.base_loss = F.mse_loss

        # 专用损失模块（简化版，去除LPIPS依赖）
        self.freq_loss = FrequencyLoss(loss_type="l1")
        self.percep_loss = PerceptualLoss()
        self.contrast_loss = ContrastLoss()
        self.dc_loss = DCConsistencyLoss()
        self.use_percep = use_percep
        self.use_contrast = use_contrast

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> dict:
        """
        计算组合损失

        Args:
            pred:   [B, 2, H, W] 预测输出
            target: [B, 2, H, W] 目标真值
        Returns:
            损失字典: {"total": total_loss, "freq": L_freq, ...}
        """
        losses = {}

        # 1. 基础（频率域主导）损失
        l_freq = self.freq_loss(pred, target)
        losses["freq"] = l_freq

        # 2. 感知损失（幅值L1 + 梯度L1）
        if self.use_percep:
            l_percep = self.percep_loss(pred, target)
            losses["percep"] = l_percep
        else:
            l_percep = torch.tensor(0.0, device=pred.device)

        # 3. 对比度一致性损失（幅值MSE + 局部纹理）
        if self.use_contrast:
            l_contrast = self.contrast_loss(pred, target)
            losses["contrast"] = l_contrast
        else:
            l_contrast = torch.tensor(0.0, device=pred.device)

        # 4. k空间DC一致性（简化版：计算k空间幅度差异）
        pred_complex = torch.complex(pred[:, 0], pred[:, 1])
        target_complex = torch.complex(target[:, 0], target[:, 1])
        pred_k = torch.fft.fftshift(torch.fft.fft2(pred_complex))
        target_k = torch.fft.fftshift(torch.fft.fft2(target_complex))
        l_dc = self.dc_loss(pred_k, target_k)
        losses["dc"] = l_dc

        # 总损失
        total = (self.freq_weight * l_freq +
                 self.percep_weight * l_percep +
                 self.contrast_weight * l_contrast +
                 self.dc_weight * l_dc)
        losses["total"] = total

        return losses


# ==============================================================================
# 频域加权 L2 损失 (FreqWeightedL2Loss)
# ==============================================================================


class FreqWeightedL2Loss(nn.Module):
    """
    频域加权 L2 损失 — 突破 L2 天花板

    对 DWT 分解后的四个频带施加不同权重，高频（HH）获得更大权重，
    迫使模型关注纹理细节的恢复。相比 MCASLoss 四项独立损失，
    这里用一个统一标量损失、仅改变像素权重 → 梯度方向一致，不会冲突。

    Args:
        w_hh: HH（对角高频）权重，默认3.0
        w_lh: LH（水平高频）权重，默认1.5
        w_hl: HL（垂直高频）权重，默认1.5
        freq_ratio: 频率项在总损失中的占比，默认0.1（保守）
    """

    def __init__(self, w_hh: float = 3.0, w_lh: float = 1.5,
                 w_hl: float = 1.5, freq_ratio: float = 0.1):
        super().__init__()
        self.w_hh = w_hh
        self.w_lh = w_lh
        self.w_hl = w_hl
        self.freq_ratio = freq_ratio

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   [B, 2, H, W] 预测图像（实部+虚部）
            target: [B, 2, H, W] 目标图像（实部+虚部）
        Returns:
            频域加权的标量损失（仅频域部分，不含基础L2）
        """
        # 计算幅值图像
        pred_mag = torch.sqrt(pred[:, 0:1] ** 2 + pred[:, 1:2] ** 2 + 1e-8)
        target_mag = torch.sqrt(target[:, 0:1] ** 2 + target[:, 1:2] ** 2 + 1e-8)

        # DWT 分解（复用 FATB 中的高效 CUDA 实现）
        from .mcas.fatb import dwt_2d

        try:
            p_ll, p_lh, p_hl, p_hh = dwt_2d(pred_mag)
            t_ll, t_lh, t_hl, t_hh = dwt_2d(target_mag)

            # 频带加权 L2（高频权重大，不含基础L2避免双计）
            freq_loss = (F.mse_loss(p_ll, t_ll) +
                         self.w_lh * F.mse_loss(p_lh, t_lh) +
                         self.w_hl * F.mse_loss(p_hl, t_hl) +
                         self.w_hh * F.mse_loss(p_hh, t_hh))

            return self.freq_ratio * freq_loss
        except Exception:
            # DWT 失败时返回零（不影响基础L2训练）
            return torch.tensor(0.0, device=pred.device)


# ==============================================================================
# PRDDiff兼容损失的别名
# ==============================================================================

# 使 MCASLoss 可以作为 PRDDiff 中 MatchingLoss 的替代品
# 在 train.py 中使用:
#   loss_fn = MCASLoss(...)
#   loss = loss_fn(pred, target)["total"]


# ==============================================================================
# 可微 SSIM 损失 (SSIMLoss)
# ==============================================================================

def _uniform_filter(x, win_size):
    """等价于 skimage 的 uniform_filter：reflect 填充 + 均值池化（步长1）"""
    pad = win_size // 2
    x_pad = F.pad(x, (pad, pad, pad, pad), mode='reflect')
    return F.avg_pool2d(x_pad, win_size, stride=1)


class SSIMLoss(nn.Module):
    """
    可微单尺度 SSIM 损失（DSSIM = 1 - SSIM，越低越好）

    严格对齐评测口径 util.cal_ssim（skimage.structural_similarity 默认参数）：
      - win_size=7（均匀窗口，非高斯）
      - data_range = target 每张图的幅值 max（动态）
      - K1=0.01, K2=0.03

    输入为幅值图 [B, 1, H, W]（实部/虚部 → 幅值），输出标量损失。
    直接优化评测指标，针对 L2 平滑导致的 SSIM 偏低问题。
    """

    def __init__(self, win_size: int = 7):
        super().__init__()
        self.win_size = win_size
        self.K1 = 0.01
        self.K2 = 0.03

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pred:   [B, 1, H, W] 预测幅值图
            target: [B, 1, H, W] 目标幅值图
        Returns:
            标量损失 1 - mean(SSIM)
        """
        # data_range = 每张图 target 幅值的 max（与评测一致）
        L = target.amax(dim=(1, 2, 3), keepdim=True).clamp(min=1e-6)  # [B,1,1,1]
        C1 = (self.K1 * L) ** 2
        C2 = (self.K2 * L) ** 2

        mu_x = _uniform_filter(pred, self.win_size)
        mu_y = _uniform_filter(target, self.win_size)
        mu_x2 = mu_x ** 2
        mu_y2 = mu_y ** 2
        mu_xy = mu_x * mu_y
        sigma_x2 = _uniform_filter(pred * pred, self.win_size) - mu_x2
        sigma_y2 = _uniform_filter(target * target, self.win_size) - mu_y2
        sigma_xy = _uniform_filter(pred * target, self.win_size) - mu_xy

        # SSIM = (2μxμy+C1)(2σxy+C2) / ((μx²+μy²+C1)(σx²+σy²+C2))
        ssim_map = ((2 * mu_xy + C1) * (2 * sigma_xy + C2)) / \
                   ((mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2) + 1e-8)

        return 1 - ssim_map.clamp(0, 1).mean()
