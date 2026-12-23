"""读取预处理的 fastMRI 双通道切片，并按目标网格裁剪中心频域。"""
import hashlib
import json
import os
from pathlib import Path
import random
import numpy as np
import torch
from torch.utils.data import Dataset
import scipy.io as scio
import fastmri

def _list_image_files_recursively(data_dir):
    root = Path(data_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"数据目录不可用，请检查 dataroot 或挂载点：{root}")
    paths = sorted(str(p) for p in root.rglob("*.mat") if p.is_file())
    if not paths:
        raise FileNotFoundError(f"目录中没有预处理的 .mat 切片：{root}")
    return paths

def _load_manifest_paths(data_root, manifest_path):
    """从固定清单读取样本，并验证清单哈希与数据根目录一致。"""
    with open(manifest_path, "r", encoding="utf-8") as file:
        manifest = json.load(file)
    root = os.path.abspath(data_root)
    recorded_root = os.path.abspath(manifest["dataset_root"])
    if root != recorded_root:
        raise ValueError(f"数据根目录与清单不一致：{root} != {recorded_root}")
    relative_files = manifest["files"]
    digest = hashlib.sha256("\n".join(relative_files).encode("utf-8")).hexdigest()
    if digest != manifest["files_sha256"]:
        raise ValueError(f"数据清单哈希校验失败：{manifest_path}")
    paths = [os.path.join(root, relative_path) for relative_path in relative_files]
    missing = [path for path in paths if not os.path.isfile(path)]
    if missing:
        raise FileNotFoundError(f"清单中存在不可访问样本（首项）：{missing[0]}")
    return paths


def _crop_kspace_to_size(img, full_size):
    """k空间中心裁剪（物理降采样，非图像域插值）。

    保留中心 full_size×full_size 谱线后 IFFT，等价于真实 full_size 分辨率的
    MR 图像（丢弃高频），语义与测试脚本 crop_kspace_to_full_size 一致。
    归一化由调用方在裁剪后按样本最大幅度完成。

    Args:
        img: numpy [2, H, W] 复数（实部/虚部双通道）
    Returns:
        numpy [2, full_size, full_size]
    """
    x = torch.from_numpy(np.ascontiguousarray(img)).permute(1, 2, 0)  # [H,W,2]
    k = fastmri.fft2c(x)                                              # 中心化 k空间
    h, w = k.shape[0], k.shape[1]
    sh, sw = (h - full_size) // 2, (w - full_size) // 2
    k_crop = k[sh:sh + full_size, sw:sw + full_size, :]
    x_crop = fastmri.ifft2c(k_crop)                                   # [full,full,2]
    x_crop = x_crop.permute(2, 0, 1).contiguous()                     # [2,full,full]
    return x_crop.numpy()


class MRIDataset(Dataset):
    def __init__(self, opt):
        super().__init__()
        self.opt = opt
        self.data_path = opt["dataroot"]
        self.HR_size = opt["full_size"]
        manifest_path = opt.get("manifest_path")
        if manifest_path:
            self.local_images = _load_manifest_paths(self.data_path, manifest_path)
        else:
            self.local_images = _list_image_files_recursively(self.data_path)
            # 按原清单生成顺序核对文件名，源码包不保存切片清单。
            expected = opt.get("files_sha256")
            if expected:
                names = [os.path.relpath(p, self.data_path) for p in self.local_images]
                if hashlib.sha256("\n".join(names).encode()).hexdigest() != expected:
                    raise ValueError("切片列表与原划分不同。自有数据请显式传入新的数据目录。")
        self.use_flip = opt.get("use_flip", False)          # 训练随机水平翻转增强

    def __len__(self):
        return len(self.local_images)

    def __getitem__(self, idx):
        """
        读取预处理的 MAT 文件中的 img 双通道数组。
        """
        path = self.local_images[idx]
        ii = path.split('/')
        id = ii[-1]
        out = scio.loadmat(path)['img']                     # [2, H, W] 复数（实虚双通道）
        # 目标 HR 尺寸小于磁盘数据时，k空间中心裁剪到 HR_size（物理降采样）
        if out.shape[-1] != self.HR_size:
            out = _crop_kspace_to_size(out, self.HR_size)
        out_mo = np.max(np.abs(out[0] + out[1] * 1j))
        out = out / out_mo

        # 随机水平翻转增强（膝盖左右镜像，实部/虚部同时翻转，仅训练开启）
        if self.use_flip and random.random() < 0.5:
            out = np.ascontiguousarray(out[:, :, ::-1])

        return out, id
