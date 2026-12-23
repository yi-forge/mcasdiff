"""
MCAS-Diff models 包
===================
"""

import logging

logger = logging.getLogger("base")


def create_model(opt: dict):
    """创建模型（兼容PRDDiff训练管线）"""
    model = opt.get("model", "recondpm")

    if model == "recondpm":
        from .ddp_model import Diffusion_Model as M
    else:
        raise NotImplementedError(f"未识别的模型类型: {model}")

    m = M(opt)
    logger.info(f"模型 [{m.__class__.__name__}] 已创建。")
    return m
