"""加载旧实验权重时跳过已删除的分支。其余权重仍由 PyTorch 按原配置校验。"""


def discard_retired_weights(module, state_dict, prefix, *args):
    """只匹配指定的历史键前缀，同时支持网络嵌套在父模块中的情况。"""
    retired = ("t1_proj.", "t1_levels.", "t1_downs.", "ref_weights.",
               "scafs.", "bottleneck_scaf.")
    excluded = tuple(prefix + key for key in retired)
    for key in tuple(state_dict):
        if key.startswith(excluded):
            del state_dict[key]
