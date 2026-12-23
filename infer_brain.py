"""MCAS-Diff 脑部单模态推理。权重和输出路径见 configs/infer 或使用命令行覆盖。"""
import argparse
import hashlib
import json
import logging
import os
import numpy as np
import torch
import csv
from tqdm import tqdm

import logger as Logger
from models import create_model
import utils as util
from mri_dataset import create_dataloader, create_dataset


def main():
    # ========================
    # 参数解析
    # ========================
    parser = argparse.ArgumentParser(description="MCAS-Diff fastMRI 任意尺度测试")
    parser.add_argument("--opt", required=True, help="选择 configs/infer 下的 brain 配置")
    parser.add_argument("--output", help="覆盖推理结果根目录，按任务自动创建子目录")
    parser.add_argument("--data-root", help="使用其他预处理的测试切片目录")
    parser.add_argument("--weight", type=str, default=None,
                        help="模型权重路径（覆盖配置文件中的设置）")
    parser.add_argument("--size", type=int, default=None, help="低分辨率尺寸，默认按配置读取")
    parser.add_argument("--full_size", type=int, default=None,
                        help="目标 HR 尺寸（默认从配置 datasets.val.full_size 读取）")
    parser.add_argument("--name", type=str, default=None,
                        help="覆盖实验名（默认按 hr{full_size}-{scale}x 动态生成）")
    parser.add_argument("--dpm_steps", type=int, default=None,
                        help="采样步数（默认读取 sampling.dpm_steps）")
    parser.add_argument("--use_hard_dc", action=argparse.BooleanOptionalAction, default=None,
                        help="是否在每步采样后执行硬数据一致性")
    parser.add_argument("--use_tv", action=argparse.BooleanOptionalAction, default=None,
                        help="是否在每步采样后执行总变差正则")
    parser.add_argument("--max_images", type=int, default=None, help="仅处理前若干张切片")
    args = parser.parse_args()

    # ========================
    # 加载配置
    # ========================
    import yaml
    with open(args.opt, 'r') as f:
        _raw = yaml.safe_load(f)
    sampling_opt = _raw.get("sampling", {})
    dpm_steps = args.dpm_steps if args.dpm_steps is not None else sampling_opt.get("dpm_steps", 12)
    use_hard_dc = args.use_hard_dc if args.use_hard_dc is not None else sampling_opt.get("use_hard_dc", True)
    use_tv = args.use_tv if args.use_tv is not None else sampling_opt.get("use_tv", True)
    paths = _raw["path"]
    weight = args.weight or paths.get("pretrain_model")
    output = args.output or paths.get("output_dir")
    if not weight or weight == "<CHECKPOINT_PATH>":
        parser.error("请在推理配置中填写 path.pretrain_model，或使用 --weight 传入模型文件。")
    if not output or output == "<OUTPUT_DIR>":
        parser.error("请在推理配置中填写 path.output_dir，或使用 --output 传入保存目录。")
    _path = os.path.abspath(os.path.expanduser(weight))
    output = os.path.abspath(os.path.expanduser(output))
    if not os.path.isfile(_path):
        parser.error(f"模型文件不存在：{_path}")
    if os.path.exists(output) and not os.path.isdir(output):
        parser.error(f"保存位置必须是目录：{output}")
    if args.max_images is not None and args.max_images < 1:
        parser.error("--max_images 必须为正整数")
    dataset = _raw["datasets"]["val"]
    low_size = args.size if args.size is not None else dataset["low_size"]
    high_size = args.full_size if args.full_size is not None else dataset["full_size"]
    if not 0 < low_size < high_size or (high_size - low_size) % 2:
        parser.error("输入尺寸应小于目标尺寸，且尺寸差必须为偶数")
    if high_size != _raw["net"]["mcas"]["image_size"]:
        parser.error("请使用与目标网格相符的模型配置")
    if (high_size-low_size)//2 > _raw["sde"]["T"]:
        parser.error("输入尺寸超出当前退化调度的范围")
    t_degrade = (high_size - low_size) // 2   # 退化级别: 8×(size=40,full=320)→140
    scale_label = f"{high_size / low_size:g}×"      # 显示用，如 "8×"
    scale_tag = f"{high_size / low_size:g}x"        # 命名用，如 "8x"

    # 动态实验名：hr{full_size}-{scale}x（不写死尺度）
    name = args.name or f"mcas-dpm-test-brain-hr{high_size}-{scale_tag}"

    if not name or os.path.basename(name) != name or name in (".", ".."):
        parser.error("实验名请勿包含路径")
    opt = Logger.parse(args.opt, low=low_size, high=high_size, use_y=True,
                       path_name=_path, is_train=False, name=name, output_root=output)
    opt = Logger.dict_to_nonedict(opt)
    opt["dist"] = False

    opt["path"]["pretrain_model"] = _path
    if args.data_root:
        ds = opt["datasets"]["val"]
        ds["dataroot"] = os.path.abspath(os.path.expanduser(args.data_root))
        ds.pop("manifest_path", None)
        ds.pop("files_sha256", None)
    opt["datasets"]["val"]["low_size"] = low_size
    opt["test"]["size"] = low_size

    # CuDNN 加速
    torch.backends.cudnn.benchmark = True

    # ========================
    # 创建日志
    # ========================
    os.makedirs(opt["path"]["experiments_root"], exist_ok=False)
    os.makedirs(opt["path"]["val_images"], exist_ok=True)

    util.setup_logger(
        "base", opt["path"]["log"], "test_" + opt["name"],
        level=logging.INFO, screen=True, tofile=True,
    )
    logger = logging.getLogger("base")
    logger.info(Logger.dict2str(opt))
    logger.info(f"{scale_label} 测试：{low_size}→{high_size}，退化级别 t={t_degrade}，"
                f"采样步数={dpm_steps}，硬数据一致性={use_hard_dc}，总变差={use_tv}")

    # ========================
    # 创建数据集
    # ========================
    for phase, dataset_opt in opt["datasets"].items():
        if phase == "val":
            test_set = create_dataset(dataset_opt)
            test_loader = create_dataloader(test_set, dataset_opt, opt)
            logger.info(f"测试图片数: {len(test_set)}")

    # ========================
    # 创建模型（内部自动加载 pretrain_model）
    # ========================
    model = create_model(opt)
    device = model.device

    # 测试模式无 train 段，use_ema 未初始化；直接使用已加载的 EMA 权重
    if not hasattr(model, "use_ema"):
        model.use_ema = False

    # ========================
    # 创建 SDE（传入 full_size 使 mask/res 与目标 HR 对齐）
    # ========================
    sde = util.SRDPM(
        max_sigma=opt["sde"]["max_sigma"], N=opt["sde"]["T"],
        noise_schedule=opt["sde"]["schedule"], eps=opt["sde"]["eps"], device=device,
        full_size=high_size,
    )
    sde.set_model(model.model)

    # ========================
    # 结果保存路径
    # ========================
    result_dir = opt["path"]["val_images"]
    os.makedirs(result_dir, exist_ok=True)
    csv_path = opt["path"]["result_csv"]
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)

    logger.info(f"结果目录: {result_dir}")
    logger.info(f"CSV路径: {csv_path}")
    with open(args.opt, "rb") as config_file:
        config_sha256 = hashlib.sha256(config_file.read()).hexdigest()
    manifest_path = opt["datasets"]["val"].get("manifest_path")
    manifest_sha256 = None
    if manifest_path and os.path.isfile(manifest_path):
        with open(manifest_path, "rb") as manifest_file:
            manifest_sha256 = hashlib.sha256(manifest_file.read()).hexdigest()
    metadata = {
        "config_path": os.path.abspath(args.opt),
        "config_sha256": config_sha256,
        "checkpoint_path": opt["path"]["pretrain_model"],
        "dataset_manifest_path": manifest_path,
        "dataset_manifest_file_sha256": manifest_sha256,
        "low_size": low_size,
        "full_size": high_size,
        "dpm_steps": dpm_steps,
        "use_hard_dc": use_hard_dc,
        "use_tv": use_tv,
    }
    with open(os.path.join(opt["path"]["experiments_root"], "experiment_metadata.json"), "w", encoding="utf-8") as meta_file:
        json.dump(metadata, meta_file, ensure_ascii=False, indent=2)

    # ========================
    # 测试循环
    # ========================
    psnr_list, ssim_list, nrmse_list, sample_ids = [], [], [], []

    for idx, test_data in enumerate(tqdm(test_loader, desc=f"{scale_label}测试")):
        if args.max_images is not None and idx >= args.max_images:
            break
        x0 = test_data[0] if isinstance(test_data, (list, tuple)) else test_data
        x0 = x0.to(device)
        sample_id = f"slice_{idx:04d}"
        if isinstance(test_data, (list, tuple)) and len(test_data) > 1:
            raw_id = test_data[1]
            sample_id = raw_id[0] if isinstance(raw_id, (list, tuple)) else str(raw_id)
        img_name = os.path.splitext(os.path.basename(sample_id))[0]

        # ---- 退化：t_degrade（8×，mask 宽度 40）----
        deg_xt, mask_t, y, condition = sde.get_deg_t(
            x0, t=torch.tensor([t_degrade]).long())

        # ---- 送入模型 ----
        model.feed_data(deg_xt, x0=x0, condition=condition)

        # ---- DPM-Solver++ 推理（t_start 对齐退化级别）----
        model.test_dpm(sde, mask=mask_t, y=y, N=dpm_steps,
                       use_inver_fp=use_hard_dc, use_tv=use_tv, t_start=t_degrade)

        # ---- 获取结果（LR=退化低分辨率图, GT=原始高分辨率图, SR=超分结果）----
        visuals = model.get_current_visuals()
        lr_img = visuals["Input"]
        gt_img = visuals["GT"]
        sr_img = visuals["Re"]

        # ---- 计算指标 ----
        lr_np = util.tensor2mriimg(lr_img.squeeze())
        gt_np = util.tensor2mriimg(gt_img.squeeze())
        sr_np = util.tensor2mriimg(sr_img.squeeze())
        psnr = util.cal_psnr(sr_np, gt_np)
        ssim = util.cal_ssim(np.abs(sr_np), np.abs(gt_np))
        nrmse = util.cal_nrmse(sr_np, gt_np)

        psnr_list.append(psnr)
        ssim_list.append(ssim)
        nrmse_list.append(nrmse)
        sample_ids.append(sample_id)

        # ---- 每个切片一个单独文件夹，存 GT/LR/SR 三张图 ----
        slice_dir = os.path.join(result_dir, img_name)
        os.makedirs(slice_dir, exist_ok=True)

        # 统一归一化（以 GT 幅度为基准），三张图用同一尺度便于目视对比
        vmin, vmax = gt_np.min(), gt_np.max()
        gt_save = np.clip((gt_np - vmin) / (vmax - vmin + 1e-8), 0, 1)
        lr_save = np.clip((lr_np - vmin) / (vmax - vmin + 1e-8), 0, 1)
        sr_save = np.clip((sr_np - vmin) / (vmax - vmin + 1e-8), 0, 1)

        util.save_mriimg(gt_save, os.path.join(slice_dir, "gt.png"))
        util.save_mriimg(lr_save, os.path.join(slice_dir, "lr.png"))
        util.save_mriimg(sr_save, os.path.join(slice_dir, "sr.png"))

        # ---- 打印进度 ----
        if (idx + 1) % 100 == 0:
            logger.info(
                f"[{idx + 1}/{len(test_set)}] PSNR: {np.mean(psnr_list[-100:]):.2f}, "
                f"SSIM: {np.mean(ssim_list[-100:]):.4f}"
            )

    # ========================
    # 统计结果
    # ========================
    avg_psnr = np.mean(psnr_list)
    avg_ssim = np.mean(ssim_list)
    avg_nrmse = np.mean(nrmse_list)
    std_psnr = np.std(psnr_list)
    std_ssim = np.std(ssim_list)
    std_nrmse = np.std(nrmse_list)

    # ---- 保存 CSV ----
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["样本名", "PSNR", "SSIM", "NRMSE"])
        for i in range(len(psnr_list)):
            writer.writerow([sample_ids[i], psnr_list[i], ssim_list[i], nrmse_list[i]])
        writer.writerow([])
        writer.writerow(["Average", avg_psnr, avg_ssim, avg_nrmse])
        writer.writerow(["Std", std_psnr, std_ssim, std_nrmse])

    # ---- 打印结果 ----
    logger.info(f"\n{'='*60}")
    logger.info(f"MCAS-Diff {scale_label} 测试结果 ({len(psnr_list)} 张)")
    logger.info(f"{'='*60}")
    logger.info(f"PSNR:  {avg_psnr:.4f} ± {std_psnr:.4f} dB")
    logger.info(f"SSIM:  {avg_ssim:.4f} ± {std_ssim:.4f}")
    logger.info(f"NRMSE: {avg_nrmse:.4f} ± {std_nrmse:.4f}")
    logger.info(f"{'='*60}")
    logger.info(f"结果CSV: {csv_path}")
    logger.info(f"超分图像: {result_dir}/")
    logger.info(f"测试完成！")


if __name__ == "__main__":
    main()
