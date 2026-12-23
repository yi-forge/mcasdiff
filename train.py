"""MCAS-Diff 单模态训练、验证与分阶段训练。训练参数见 configs/train。"""
import argparse
import logging
import math
import os
import sys
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import logger as Logger
from models import create_model
import utils as util
from mri_dataset import create_dataloader, create_dataset
from mri_dataset.data_sampler import DistIterSampler


def init_dist(backend="nccl", **kwargs):
    """初始化分布式训练"""
    if mp.get_start_method(allow_none=True) != "spawn":
        mp.set_start_method("spawn", force=True)
    rank = int(os.environ["RANK"])
    num_gpus = torch.cuda.device_count()
    torch.cuda.set_device(rank % num_gpus)
    dist.init_process_group(backend=backend, **kwargs)


def main():
    # ========================
    # 参数解析
    # ========================
    parser = argparse.ArgumentParser(description="MCAS-Diff 训练脚本")
    parser.add_argument("--opt", type=str, required=True,
                        help="配置文件路径")
    parser.add_argument("--launcher", choices=["none", "pytorch"], default="none")
    parser.add_argument("--local_rank", type=int, default=0)
    parser.add_argument("--train-root", help="指定新的训练切片目录")
    parser.add_argument("--val-root", help="指定新的验证切片目录")
    parser.add_argument("--output", help="指定本轮训练产出目录")
    parser.add_argument("--pretrain", help="分阶段训练时覆盖第一阶段的权重路径")
    args = parser.parse_args()

    # ========================
    # 加载配置
    # ========================
    opt = Logger.parse(args.opt, is_train=True, output_root=args.output)
    for split, folder in [("train", args.train_root), ("val", args.val_root)]:
        if folder:
            ds = opt["datasets"][split]
            ds["dataroot"] = os.path.abspath(os.path.expanduser(folder))
            ds.pop("manifest_path", None)
            ds.pop("files_sha256", None)
    if args.pretrain:
        opt["path"]["pretrain_model"] = os.path.abspath(os.path.expanduser(args.pretrain))
    initial = opt["path"].get("pretrain_model")
    if initial and not opt["path"].get("resume_state") and not os.path.isfile(initial):
        parser.error(f"找不到初始权重 {initial}，续训时可用 --pretrain 指定。")
    # 原配置可能指向已有的训练结果，防止新训练覆盖同名权重。
    model_dir = opt["path"]["models"]
    if not opt["path"].get("resume_state") and os.path.isdir(model_dir):
        if any(name.endswith(".pth") for name in os.listdir(model_dir)):
            parser.error("指定的模型目录已有权重，请使用 --output 设置本次训练目录。")
    for split in ("train", "val"):
        base = opt["datasets"][split]["dataroot"]
        if not os.path.isdir(base):
            parser.error(f"数据目录不可用，请检查路径或数据盘：{base}")
    opt = Logger.dict_to_nonedict(opt)

    seed = opt["train"]["manual_seed"]
    util.set_random_seed(seed)

    # ========================
    # 分布式训练配置
    # ========================
    if args.launcher == "none":
        opt["dist"] = False
        rank = -1
        print("禁用分布式训练。")
    else:
        opt["dist"] = True
        init_dist()
        world_size = torch.distributed.get_world_size()
        rank = torch.distributed.get_rank()

    # CuDNN加速
    torch.backends.cudnn.benchmark = True

    # ========================
    # 检查恢复状态
    # ========================
    if opt["path"].get("resume_state", None):
        device_id = torch.cuda.current_device()
        resume_state = torch.load(
            opt["path"]["resume_state"],
            map_location=lambda storage, loc: storage.cuda(device_id),
        )
        Logger.check_resume(opt, resume_state["iter"])
    else:
        resume_state = None

    # ========================
    # 创建实验日志
    # ========================
    tb_logger = None
    if rank <= 0:
        if resume_state is None:
            util.mkdirs([opt["path"]["experiments_root"]])  # 时间戳命名，无需rename
            util.mkdirs(
                path for key, path in opt["path"].items()
                if not key == "experiments_root"
                and "pretrain_model" not in key
                and "resume" not in key and isinstance(path, str)
            )

        util.setup_logger(
            "base", opt["path"]["log"],
            "train_" + opt["name"],
            level=logging.INFO, screen=True, tofile=True,
        )
        util.setup_logger(
            "val", opt["path"]["log"],
            "val_" + opt["name"],
            level=logging.INFO, screen=False, tofile=True,
        )
        logger = logging.getLogger("base")
        logger.info(Logger.dict2str(opt))

        if opt["use_tb_logger"] and "debug" not in opt["name"]:
            from tensorboardX import SummaryWriter
            tb_logger = SummaryWriter(log_dir=os.path.join(opt["path"]["log"], "tb_logger"))
    else:
        util.setup_logger("base", opt["path"]["log"], "train",
                          level=logging.INFO, screen=False)
        logger = logging.getLogger("base")

    # ========================
    # 创建数据集
    # ========================
    dataset_ratio = 10

    for phase, dataset_opt in opt["datasets"].items():
        if phase == "train":
            train_set = create_dataset(dataset_opt)
            train_size = int(math.ceil(len(train_set) / dataset_opt["batch_size"]))
            total_iters = int(opt["train"]["niter"])
            total_epochs = int(math.ceil(total_iters / train_size))

            if opt["dist"]:
                train_sampler = DistIterSampler(train_set, world_size, rank, dataset_ratio)
                total_epochs = int(math.ceil(total_iters / (train_size * dataset_ratio)))
            else:
                train_sampler = None

            train_loader = create_dataloader(train_set, dataset_opt, opt, train_sampler)
            if rank <= 0:
                logger.info(f"训练图片数: {len(train_set):,d}, iters: {train_size:,d}")
                logger.info(f"总epoch: {total_epochs:d} 对应iters {total_iters:,d}")

        elif phase == "val":
            val_set = create_dataset(dataset_opt)
            val_loader = create_dataloader(val_set, dataset_opt, phase)
            if rank <= 0:
                logger.info(f"验证图片数 [{dataset_opt['name']}]: {len(val_set):d}")
        else:
            raise NotImplementedError(f"未知阶段: {phase}")

    assert train_loader is not None
    assert val_loader is not None

    # ========================
    # 创建模型
    # ========================
    model = create_model(opt)
    device = model.device
    logger.info(f"模型: {model.model}")

    if resume_state:
        logger.info(f"从 epoch: {resume_state['epoch']}, iter: {resume_state['iter']} 恢复训练")
        start_epoch = resume_state["epoch"]
        current_step = resume_state["iter"]
        model.resume_training(resume_state)
    else:
        current_step = int(opt["train"].get("start_iter", 0))
        if current_step > 0:
            pretrain_model = opt["path"].get("pretrain_model", None)
            if not pretrain_model or pretrain_model == "~":
                raise ValueError("设置 start_iter 时必须同时提供 pretrain_model。")
            if current_step >= total_iters:
                raise ValueError(
                    f"start_iter={current_step} 必须小于 niter={total_iters}。"
                )
            start_epoch = current_step // train_size
            logger.info(
                f"从预训练权重热启动: iter {current_step}，"
                "优化器和学习率调度器将从新配置初始化。"
            )
        else:
            start_epoch = 0

    # ========================
    # 创建SDE
    # ========================
    # 目标 HR 尺寸（full_size）：320 或 256 等。mask/res_in/res_out 随 full_size 缩放。
    full_size = opt["datasets"]["train"].get("full_size", 320)
    sde = util.SRDPM(max_sigma=opt["sde"]["max_sigma"], N=opt["sde"]["T"],
                     noise_schedule=opt["sde"]["schedule"],
                     eps=opt["sde"]["eps"], device=device,
                     full_size=full_size,
                     full_gt_prob=opt["train"].get("full_gt_prob", 0.0))
    sde.set_model(model.model)

    logger.info(f"开始训练: epoch {start_epoch}, iter {current_step}")

    # ========================
    # 训练状态跟踪
    # ========================
    best_sde_psnr = float(opt["train"].get("initial_best_psnr", 0.0))
    best_sde_psnr_iter = int(opt["train"].get("initial_best_psnr_iter", 0))
    best_sde_plus_psnr = 0.0
    best_sde_plus_psnr_iter = 0
    error = mp.Value('b', False)

    # ========================
    # 训练尺度采样 (对齐 PRDDiff 原版: 任意尺度 t ∈ [15, 140] → s ∈ [1.1, 8.0])
    # 全程随机采样, 无课程学习。尺度 s 作为条件输入(res_embed)实现任意尺度。
    # 注意: t_max 必须覆盖到 8×(t=140)，曾错误收窄为128导致5×~8×样本丢失、
    #       任意尺度能力退化。验证尺度(4×→t=120)在范围内。
    # ========================
    scale_config = opt["train"].get("scale", {})
    t_min = scale_config.get("t_min", 15)   # s=1.1 → mask≈290 → t=15
    t_max = scale_config.get("t_max", 140)  # s=8.0 → mask=40  → t=140 (对齐PRDDiff原版)

    # DPM-Solver++ 验证步数
    dpm_steps = opt["train"].get("dpm_steps", 12)
    sampling_opt = opt.get("sampling", {})
    use_hard_dc = sampling_opt.get("use_hard_dc", True)
    use_tv = sampling_opt.get("use_tv", True)

    # 验证退化级别 (4× 超分: full_size=320→size=80,t=120; full_size=256→size=64,t=96)
    # t = (full_size - low_size) / 2
    val_low_size = opt["test"].get("size", 80)
    val_t = (full_size - val_low_size) // 2

    # ========================
    # 训练循环
    # ========================
    for epoch in range(start_epoch, total_epochs + 1):
        if opt["dist"]:
            train_sampler.set_epoch(epoch)

        for _, train_data in enumerate(train_loader):
            current_step += 1
            if current_step > total_iters:
                break

            # 数据加载器返回单张复数切片和文件名。
            x0 = train_data[0] if isinstance(train_data, (list, tuple)) else train_data

            # ---- 生成随机退化 (全程随机采样 t∈[t_min,t_max], 对齐PRDDiff任意尺度) ----
            timesteps, xt, condition, time_s, xs, res, mask_s = \
                sde.generate_random_degenerate_gu(x0=x0, is_con=True,
                                                  t_min=t_min, t_max=t_max)

            # ---- 送入模型 ----
            model.feed_data(xt, x0, xs, condition=condition, res=res, mask_s=mask_s)

            # ---- 优化 ----
            model.optimize_parameters(current_step, timesteps, res, sde)

            # ---- 更新学习率 ----
            model.update_learning_rate(current_step,
                                       warmup_iter=opt["train"].get("warmup_iter", -1))

            # ---- 日志输出 ----
            if current_step % opt["logger"]["print_freq"] == 0:
                logs = model.get_current_log()
                message = f"<epoch:{epoch:3d}, iter:{current_step:8,d}, "
                message += f"lr:{model.get_current_learning_rate():.3e}> "

                for k, v in logs.items():
                    message += f"{k}: {v:.4e} "
                    if opt["use_tb_logger"] and "debug" not in opt["name"] and rank <= 0:
                        if tb_logger is not None:
                            tb_logger.add_scalar(k, v, current_step)

                if rank <= 0:
                    logger.info(message)

            # ========================
            # 验证
            # ========================
            if opt["train"].get("need_vel", False):
                if current_step % opt["train"]["val_freq"] == 0 and rank <= 0:
                    result_path = f'{opt["path"]["val_images"]}/epoch_{epoch}_iter_{current_step}'
                    os.makedirs(result_path, exist_ok=True)

                    avg_sde_psnr = 0.0
                    avg_sde_ssim = 0.0
                    idx = 0

                    for _, val_data in enumerate(val_loader):
                        idx += 1
                        x0_val = val_data[0] if isinstance(val_data, (list, tuple)) else val_data
                        deg_xt, mask_t, y, condition = sde.get_deg_t(
                            x0_val, t=torch.tensor([val_t]).long())
                        model.feed_data(deg_xt, x0_val, condition=condition)
                        model.test_dpm(sde, mask=mask_t, y=y, N=dpm_steps,
                                       use_inver_fp=use_hard_dc, use_tv=use_tv,
                                       t_start=val_t)

                        visuals = model.get_current_visuals()

                        gt = util.tensor2mriimg(visuals["GT"].squeeze())
                        de = util.tensor2mriimg(visuals["Input"].squeeze())
                        re_sde = util.tensor2mriimg(visuals["Re"].squeeze())

                        gt_img = np.abs(gt)
                        de_img = np.abs(de)
                        re_sde_img = np.abs(re_sde)

                        # 统一归一化: 以GT为基准，三张图用同一尺度
                        vmin, vmax = gt_img.min(), gt_img.max()
                        de_img_norm = np.clip((de_img - vmin) / (vmax - vmin + 1e-8), 0, 1)
                        gt_img_norm = np.clip((gt_img - vmin) / (vmax - vmin + 1e-8), 0, 1)
                        re_img_norm = np.clip((re_sde_img - vmin) / (vmax - vmin + 1e-8), 0, 1)

                        avg_sde_psnr += util.cal_psnr(re_sde, gt)
                        avg_sde_ssim += util.cal_ssim(re_sde_img, gt_img)

                        # 保存验证图像（统一归一化后保存）
                        util.save_mriimg(gt_img_norm, f'{result_path}/{idx:04d}_gt.png')
                        util.save_mriimg(de_img_norm, f'{result_path}/{idx:04d}_de.png')
                        util.save_mriimg(re_img_norm, f'{result_path}/{idx:04d}_re_sde.png')

                        if tb_logger is not None and idx <= 5:
                            tb_logger.add_image(
                                f'Val_Iter_{current_step}',
                                np.expand_dims(np.concatenate(
                                    (de_img, re_sde_img, gt_img), axis=1), axis=0),
                                idx)

                    avg_sde_psnr /= max(idx, 1)
                    avg_sde_ssim /= max(idx, 1)

                    if avg_sde_psnr > best_sde_psnr:
                        best_sde_psnr = avg_sde_psnr
                        best_sde_psnr_iter = current_step

                    logger.info(f"{'='*60}")
                    logger.info(f"| epoch:{epoch:3d}  Iter {current_step}")
                    logger.info(f"# SDE PSNR: {avg_sde_psnr:.6f} dB")
                    logger.info(f"# SDE SSIM: {avg_sde_ssim:.6f}")
                    logger.info(f"# Best PSNR: {best_sde_psnr:.6f} | Iter: {best_sde_psnr_iter}")
                    logger.info(f"{'='*60}")

                    # 记录验证日志
                    logger_val = logging.getLogger("val")
                    logger_val.info(
                        f"epoch:{epoch:3d} iter:{current_step} "
                        f"psnr:{avg_sde_psnr:.6f} ssim:{avg_sde_ssim:.6f}"
                    )

                    if tb_logger is not None:
                        tb_logger.add_scalar("val/psnr", avg_sde_psnr, current_step)
                        tb_logger.add_scalar("val/ssim", avg_sde_ssim, current_step)

            if error.value:
                sys.exit(0)

            # ========================
            # 保存模型
            # ========================
            if current_step % opt["logger"]["save_checkpoint_freq"] == 0:
                if rank <= 0:
                    logger.info("保存模型和训练状态...")
                    model.save(current_step, epoch)
                    state_freq = int(opt["logger"].get(
                        "save_training_state_freq",
                        opt["logger"]["save_checkpoint_freq"] * 20,
                    ))
                    if current_step % state_freq == 0:
                        model.save_training_state(epoch, current_step)

    # ========================
    # 训练结束
    # ========================
    if rank <= 0:
        logger.info("保存最终模型...")
        model.save_last("latest")
        logger.info("MCAS-Diff 训练结束。")
    if tb_logger is not None:
        tb_logger.close()


if __name__ == "__main__":
    main()
