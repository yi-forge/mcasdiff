import logging
import os
import os.path as osp
import sys
import math
from datetime import datetime

import yaml

try:
    from utils.file_util import OrderedYaml
    Loader, Dumper = OrderedYaml()
except ImportError:
    from collections import OrderedDict
    from yaml import Dumper, Loader
    def OrderedYaml():
        _mapping_tag = yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG
        def dict_representer(dumper, data):
            return dumper.represent_dict(data.items())
        def dict_constructor(loader, node):
            return OrderedDict(loader.construct_pairs(node))
        Dumper.add_representer(OrderedDict, dict_representer)
        Loader.add_constructor(_mapping_tag, dict_constructor)
        return Loader, Dumper
    Loader, Dumper = OrderedYaml()


#设置一些实验参数
def parse(opt_path,low=40,high=320 ,use_y=True,path_name=None,is_train=True,name=None,output_root=None):
    with open(opt_path, mode="r") as f:
        opt = yaml.safe_load(f)
    # 动态覆盖实验名（测试脚本按 full_size+scale 生成目录名，避免写死尺度）
    if name is not None:
        opt["name"] = name
    
    # 配置Cuda
    gpu_list = ",".join(str(x) for x in (opt["gpu_ids"] or []))
    if not gpu_list:
        opt["gpu_ids"] = None
    os.environ["CUDA_VISIBLE_DEVICES"] = gpu_list
    print("export CUDA_VISIBLE_DEVICES=" + gpu_list)

    # 判断是训练还是测试
    opt["is_train"] = is_train

    

    # 数据集的一些参数设置，包括数据格式 路径 等等
    for phase, dataset in opt["datasets"].items():
        phase = phase.split("_")[0]
        print(dataset)
        dataset["phase"] = phase
        
        is_lmdb = False

        if dataset.get("dataroot", None) is not None:
            dataset["dataroot"] = osp.expanduser(dataset["dataroot"])
            if dataset["dataroot"].endswith("lmdb"): # 判断是否一lmdb结尾
                is_lmdb = True
       
        dataset["data_type"] = "lmdb" if is_lmdb else "mat"


    # 关于实验的一些路径
    for key, path in opt["path"].items():
        if path and key in opt["path"] and key != "strict_load":
            opt["path"][key] = osp.expanduser(path)
    opt["path"]["root"] = osp.dirname(osp.abspath(__file__))  # 实验记录保存到MCAS-Diff项目目录
    config_dir = osp.basename(osp.dirname(osp.abspath(__file__)))

    # 时间戳后缀，避免同名覆盖
    ts = datetime.now().strftime("%y%m%d-%H%M%S")
    # 因为训练需要好多文件夹，所以在这里设置了一些
    if is_train:
        train_dataset = osp.basename(opt['datasets']['train']['dataroot'].rstrip('/'))
        # 续训标识: 从pretrain_model路径提取源实验名
        from_suffix = ""
        pretrain = opt['path'].get('pretrain_model')
        if pretrain and pretrain != '~' and osp.exists(osp.expanduser(pretrain) if pretrain.startswith('~') else pretrain):
            # 路径格式: .../experiments/MCAS-Diff/{exp_name}/models/xxx.pth
            src_exp = osp.basename(osp.dirname(osp.dirname(pretrain)))
            from_suffix = f"_from_{src_exp}"
        # 配置显式指定输出目录时直接使用，便于把大型检查点保存到数据盘。
        configured_root = output_root or opt["path"].get("experiments_root")
        experiments_root = configured_root or osp.join(
            opt["path"]["root"], "experiments", config_dir,
            f"{opt['name']}_{ts}_train_{train_dataset}{from_suffix}"
        )
        opt["path"]["experiments_root"] = experiments_root
        opt["path"]["models"] = osp.join(experiments_root, "models")
        opt["path"]["training_state"] = osp.join(experiments_root, "training_state")
        opt["path"]["log"] = experiments_root
        opt["path"]["val_images"] = osp.join(experiments_root, "val_images")

        # Debug模式自动调整验证/保存频率（保留此实用功能，但使用更合理的默认值）
        if "debug" in opt["name"]:
            if "val_freq" not in opt["train"]:
                opt["train"]["val_freq"] = 10
            if "save_checkpoint_freq" not in opt["logger"]:
                opt["logger"]["save_checkpoint_freq"] = 50
    # 测试
    else: 
        # 测试模式: 时间戳_类型_检查点名_数据集_实验名
        ckpt_name = os.path.basename(path_name).replace('.pth','') if path_name else 'latest'
        test_type = "single"  # test_single调用
        dataset_name = osp.basename(opt['datasets']['val']['dataroot'].rstrip('/'))
        test_dir = f"{opt['name']}_{ts}_{test_type}_{ckpt_name}_{dataset_name}"
        # 输出目录由推理配置或命令行指定，各任务使用独立子目录。
        opt["path"].pop("output_dir", None)
        if not output_root:
            raise ValueError("需指定推理结果保存位置。")
        experiments_root = osp.join(output_root, test_dir)
        opt["path"]["experiments_root"] = experiments_root
        opt["path"]["models"] = osp.join(experiments_root, "models")
        opt["path"]["training_state"] = osp.join(experiments_root, "training_state")
        opt["path"]["log"] = experiments_root
        opt["path"]["val_images"] = osp.join(experiments_root, "val_images")
        opt["path"]["result_csv"] = osp.join(experiments_root, f"result_{low}_{high}.csv")


    return opt


def dict2str(opt, indent_l=1):
    """dict to string for logger"""
    msg = ""
    for k, v in opt.items():
        if isinstance(v, dict):
            msg += " " * (indent_l * 2) + k + ":[\n"
            msg += dict2str(v, indent_l + 1)
            msg += " " * (indent_l * 2) + "]\n"
        else:
            msg += " " * (indent_l * 2) + k + ": " + str(v) + "\n"
    return msg


class NoneDict(dict):
    def __missing__(self, key):
        return None


# 转换配置用的
def dict_to_nonedict(opt):
    if isinstance(opt, dict):
        new_opt = dict()
        for key, sub_opt in opt.items():
            new_opt[key] = dict_to_nonedict(sub_opt)
        return NoneDict(**new_opt)
    elif isinstance(opt, list):
        return [dict_to_nonedict(sub_opt) for sub_opt in opt]
    else:
        return opt


def check_resume(opt, resume_iter):
    """检查与训练好的模型或者训练到一半的模型"""
    logger = logging.getLogger("base")

    # get函数获取对应键位的值 如果没有则赋为None
    
    # resume state 如果为True则 用一下与训练好的模型，如果为fasle则不用，下面的都不在记录了
    # 如果用了，也就是 pretrain_model 会被赋值与训练好的模型的路径
    if opt["path"]["resume_state"]:
        if (
            opt["path"].get("pretrain_model", None) is not None
        ):
            logger.warning(
                "pretrain_model path will be ignored when resuming training."
            )

        opt["path"]["pretrain_model"] = osp.join(
            opt["path"]["models"], "{}_RG.pth".format(resume_iter)
        )
        logger.info("Set [pretrain_model] to " + opt["path"]["pretrain_model"])
