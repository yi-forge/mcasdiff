"""根据训练或测试配置创建 MCAS-Diff 主干。"""
import logging
from .mcas.mcas_model import MCASDiffUNet

def get_net(opt):
    net = opt["net"]
    if net.get("net_model", "MCAS") not in ("MCAS", "MCASDiff"):
        raise ValueError("本程序只包含 MCAS-Diff 主模型。")
    model = MCASDiffUNet(**net["mcas"])
    logging.getLogger("base").info("创建 MCAS-Diff 模型")
    return model
