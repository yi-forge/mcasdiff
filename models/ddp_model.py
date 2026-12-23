import logging
from collections import OrderedDict
import os
import copy
import numpy as np

import fastmri
import math
import torch
import torch.nn as nn
from torch.nn.parallel import DataParallel, DistributedDataParallel


import models.lr_scheduler as lr_scheduler
import models.networks as networks
from models.optimizer import Lion

from models.loss import MatchingLoss

from .base_model import BaseModel
import math


def _timestep_embedding(timesteps, dim, max_period=10000):
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(0, half, dtype=torch.float32, device=timesteps.device) / half)
    args = timesteps.float().unsqueeze(1) * freqs.unsqueeze(0)
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

logger = logging.getLogger("base")


class Diffusion_Model(BaseModel):
    def __init__(self, opt):
        super(Diffusion_Model, self).__init__(opt)

        if opt["dist"]:
            self.rank = torch.distributed.get_rank()
        else:
            self.rank = -1
        train_opt = opt["train"]

        # define network
        self.model = networks.get_net(opt).to(self.device)

        if opt["dist"]:
            self.model = DistributedDataParallel(
                self.model, device_ids=[torch.cuda.current_device()]
            )
        else:
            self.model = DataParallel(self.model)
        

        self.load()


        if self.is_train:
            self.model.train()

            is_weighted = opt['train']['is_weighted']
            loss_type = opt['train']['loss_type']

            # VGG辅助损失（与L2配合提升SSIM）
            self.vgg_loss_fn = None
            self.vgg_weight = train_opt.get('vgg_weight', 0.0)
            if self.vgg_weight > 0:
                from models.loss import VGGPerceptualLoss
                self.vgg_loss_fn = VGGPerceptualLoss().to(self.device)
                logger.info(f"启用VGG辅助损失, 权重={self.vgg_weight}")
            # LPIPS感知损失（替代L2，突破PSNR天花板）
            self.lpips_loss_fn = None
            self.lpips_weight = train_opt.get('lpips_weight', 0.0)
            if self.lpips_weight > 0:
                import lpips
                self.lpips_loss_fn = lpips.LPIPS(net='alex').to(self.device)
                logger.info(f"启用LPIPS感知损失, 权重={self.lpips_weight}")

            requested_soft_dc = train_opt.get('use_soft_dc', False)
            # 当前单模态训练接口没有传入独立、无噪的观测 y；旧代码将预测
            # 同时作为 pred 和 y 输入，SoftDC 退化为恒等映射且门控无有效梯度。
            # 在补齐独立观测接口与专项消融前，明确禁用它，避免产生误导性日志。
            self.use_soft_dc = False
            if requested_soft_dc:
                logger.warning("检测到 use_soft_dc=true，但当前训练接口未提供独立观测量；已禁用 SoftDC。"
                               "请勿将其作为当前实验的有效创新。")

            if loss_type == 'mcass':
                from models.loss import MCASLoss
                mcas_opt = train_opt.get('mcas_loss', {})
                self.loss_fn = MCASLoss(
                    freq_weight=mcas_opt.get('freq_weight', 1.0),
                    percep_weight=mcas_opt.get('percep_weight', 0.1),
                    contrast_weight=mcas_opt.get('contrast_weight', 0.05),
                    dc_weight=mcas_opt.get('dc_weight', 0.5),
                    use_percep=mcas_opt.get('use_percep', True),
                    use_contrast=mcas_opt.get('use_contrast', True),
                ).to(self.device)
                self.use_mcas_loss = True
                # k空间损失始终用简单L2（MCASLoss不支持复数k空间数据）
                self.kloss_fn = MatchingLoss('l2', False).to(self.device)
            else:
                self.loss_fn = MatchingLoss(loss_type, is_weighted).to(self.device)
                self.kloss_fn = self.loss_fn
                self.use_mcas_loss = False
            self.weight = opt['train']['weight']
            self.reg_weight = opt['train']['reg_weight']
            self.skip_weight = opt['train']['skip_weight']
            self.distill_weight = opt['train']['distill_weight']
            wd_G = train_opt["weight_decay_G"] if train_opt["weight_decay_G"] else 0


            optim_params = []
            for (
                k,
                v,
            ) in self.model.named_parameters(): 
                if v.requires_grad:
                    optim_params.append(v)
                else:
                    if self.rank <= 0:
                        logger.warning("Params [{:s}] will not optimize.".format(k))

            if train_opt['optimizer'] == 'Adam':
                self.optimizer = torch.optim.Adam(
                    optim_params,
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            elif train_opt['optimizer'] == 'AdamW':
                self.optimizer = torch.optim.AdamW(
                    optim_params,
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            elif train_opt['optimizer'] == 'Lion':
                self.optimizer = Lion(
                    optim_params, 
                    lr=train_opt["lr_G"],
                    weight_decay=wd_G,
                    betas=(train_opt["beta1"], train_opt["beta2"]),
                )
            else:
                print('Not implemented optimizer, default using Adam!')

            self.optimizers.append(self.optimizer)

            if train_opt["lr_scheme"] == "MultiStepLR":
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        lr_scheduler.MultiStepLR_Restart(
                            optimizer,
                            train_opt["lr_steps"],
                            restarts=train_opt["restarts"],
                            weights=train_opt["restart_weights"],
                            gamma=train_opt["lr_gamma"],
                            clear_state=train_opt["clear_state"],
                        )
                    )
            elif train_opt["lr_scheme"] == "TrueCosineAnnealingLR":
                for optimizer in self.optimizers:
                    self.schedulers.append(
                        torch.optim.lr_scheduler.CosineAnnealingLR(
                            optimizer, 
                            T_max=train_opt["niter"],
                            eta_min=train_opt["eta_min"])
                    ) 
            else:
                raise NotImplementedError("MultiStepLR learning rate scheme is enough.")


            self.op_loss = train_opt["op_loss"]
            self.time_small = train_opt["time_small"]
            # FP16混合精度支持
            self.use_fp16 = train_opt.get("use_fp16", False)
            self.scaler = torch.cuda.amp.GradScaler() if self.use_fp16 else None

            # ============== EMA（指数移动平均） ==============
            self.use_ema = train_opt.get("use_ema", True)
            self.ema_decay = train_opt.get("ema_decay", 0.999)
            self.ema_shadow = {}  # EMA参数影子副本
            self.ema_backup = {}  # 验证/保存时的参数备份
            if self.use_ema:
                self._ema_register()
                logger.info(f"启用EMA, decay={self.ema_decay}")

            # ============== 频域加权L2损失 ==============
            self.use_freq_weighted = train_opt.get("use_freq_weighted", False)
            self.freq_loss_fn = None
            if self.use_freq_weighted:
                from models.loss import FreqWeightedL2Loss
                fw_opt = train_opt.get("freq_weighted", {})
                self.freq_loss_fn = FreqWeightedL2Loss(
                    w_hh=fw_opt.get("w_hh", 3.0),
                    w_lh=fw_opt.get("w_lh", 1.5),
                    w_hl=fw_opt.get("w_hl", 1.5),
                    freq_ratio=fw_opt.get("freq_ratio", 0.1),
                ).to(self.device)
                logger.info("启用频域加权L2损失 (FreqWeightedL2Loss)")

            # ============== SSIM结构损失（对齐评测 util.cal_ssim 口径） ==============
            self.ssim_loss_fn = None
            self.ssim_weight = train_opt.get("ssim_weight", 0.0)
            if self.ssim_weight > 0:
                from models.loss import SSIMLoss
                self.ssim_loss_fn = SSIMLoss(win_size=7).to(self.device)
                logger.info(f"启用SSIM结构损失, 权重={self.ssim_weight}")

            # ============== GAN对抗训练（治L2平滑，恢复高频纹理） ==============
            self.use_gan = train_opt.get("use_gan", False)
            self.gan_weight = train_opt.get("gan_weight", 0.0)   # 生成器对抗损失权重
            self.d_net = None
            self.d_optimizer = None
            if self.use_gan:
                from models.discriminator import PatchGANDiscriminator
                self.d_net = PatchGANDiscriminator(in_channels=1).to(self.device)
                d_lr = train_opt.get("d_lr", 1e-4)
                self.d_optimizer = torch.optim.Adam(
                    self.d_net.parameters(), lr=d_lr, betas=(0.5, 0.999))
                logger.info(f"启用GAN对抗训练, 生成器权重={self.gan_weight}, 判别器lr={d_lr}")

            self.log_dict = OrderedDict()
        

        if self.is_test_plus:
           print('test plus')

    def feed_data(self, xt, x0, xs=None, condition=None, res=None, mask_s=None):
        xt =  xt.to(self.device)
        condition = condition.to(self.device)
        xt = xt.float()
        self.xt =xt
        self.input = self.xt
        self.condition = condition
        self.xs = xs.to(self.device) if xs is not None else None
        self.res = res.to(self.device) if res is not None else None
        if mask_s is not None:
            self.mask_s = mask_s.to(self.device)
        if x0 is not None:
            x0 = x0.to(self.device)
            x0 = x0.float()
            self.gt = x0  # gt

    def optimize_parameters(self, step, timesteps, res, dpm=None):

        self.optimizer.zero_grad()

        timesteps = timesteps.to(self.device)
        timestepsnet = timesteps.float()
        res = res.to(self.device)  # 修复: 分辨率条件res需与模型同设备(CPU→GPU)

        # 模型前向（不用autocast，因为cuFFT不支持FP16+非2的幂尺寸）
        pred = dpm.pred_fn(self.xt, timestepsnet, res)

        # 损失计算用autocast（FP16加速矩阵乘法）
        with torch.cuda.amp.autocast(enabled=self.use_fp16):
            if self.op_loss == "mean":
                mask_t = dpm.set_mask(timesteps)
                At_gt = dpm.get_xt_mean(self.gt, mask_t)
                loss = self.weight * self.loss_fn(pred, At_gt)
            elif self.op_loss == "pred_xs":
                pred_xs = dpm.process_x0(pred)
                loss = self.weight * self.loss_fn(pred_xs, self.xs)
            elif self.op_loss == "pred_x0":
                pred_x0 = dpm.process_x0(pred)
                loss = self.weight * self.loss_fn(pred_x0, self.gt)
            elif self.op_loss == "pred_x0+":
                pred_x0 = dpm.process_x0(pred)
                timesteps_small = torch.clamp(timesteps - 1, min=0.0)
                timesteps_small = timesteps_small.long()
                mask_t_prev = dpm.set_mask(timesteps_small)
                At_x = dpm.get_xt_mean_k(pred_x0, mask_t_prev)
                At_gt = dpm.get_xt_mean_k(self.gt, mask_t_prev)
                loss_k = self.weight * self.loss_fn(At_x, At_gt)
                loss = loss_k
            elif self.op_loss == 'sec':
                pred_xs = dpm.process_x0(pred)
                # Soft DC: 可学习门控替代硬DC
                if getattr(self, 'use_soft_dc', False):
                    inner = self.model.module if hasattr(self.model, 'module') else self.model
                    soft_dc = inner.soft_dc
                    t_emb = inner.time_embed(
                        _timestep_embedding(timestepsnet, inner.model_channels))
                    mask_4d = self.mask_s.permute(0, 2, 3, 1) if self.mask_s.shape[1] == 2 else self.mask_s
                    pred_xs = soft_dc(pred_xs, pred_xs, mask_4d, t_emb)
                # ---- 图像域损失: LPIPS优先, 回退L2 ----
                loss_i = torch.tensor(0.0, device=self.device)
                if self.lpips_loss_fn is not None:
                    # LPIPS: 幅值→3通道灰度
                    pred_mag = torch.sqrt(pred_xs[:, 0:1]**2 + pred_xs[:, 1:2]**2 + 1e-8)
                    xs_mag = torch.sqrt(self.xs[:, 0:1]**2 + self.xs[:, 1:2]**2 + 1e-8)
                    pred_3ch = pred_mag.repeat(1, 3, 1, 1)
                    xs_3ch = xs_mag.repeat(1, 3, 1, 1)
                    loss_i = self.lpips_loss_fn(pred_3ch, xs_3ch).mean() * self.lpips_weight
                else:
                    loss_i = self.weight * self.loss_fn(pred_xs, self.xs)

                # ---- k空间L2 (数据一致性) ----
                pred_xs_k = fastmri.fft2c(pred_xs.permute(0, 2, 3, 1))
                xs_k = fastmri.fft2c(self.xs.permute(0, 2, 3, 1))
                loss_k = self.kloss_fn(pred_xs_k * self.mask_s, xs_k * self.mask_s)

                # ---- 频域加权L2 (纹理细节) ----
                loss_freq = torch.tensor(0.0, device=self.device)
                if self.freq_loss_fn is not None:
                    loss_freq = self.freq_loss_fn(pred_xs, self.xs)

                # ---- SSIM结构损失 (低频预测 vs 低频GT，与loss_i/loss_k对齐) ----
                # 注意：target 必须用 self.xs（低频GT），而非 self.gt（完整GT）。
                # 单步去噪输入 xt 的高频是纯噪声，网络单步只能恢复低频；
                # 用完整GT会强迫拟合够不到的高频，与L1低频监督冲突导致训练崩。
                loss_ssim = torch.tensor(0.0, device=self.device)
                if self.ssim_loss_fn is not None:
                    pred_mag = torch.sqrt(pred_xs[:, 0:1] ** 2 + pred_xs[:, 1:2] ** 2 + 1e-8)
                    xs_mag = torch.sqrt(self.xs[:, 0:1] ** 2 + self.xs[:, 1:2] ** 2 + 1e-8)
                    loss_ssim = self.ssim_weight * self.ssim_loss_fn(pred_mag, xs_mag)

                # ---- VGG感知损失 (多层特征L1，治L2条件均值抹平纹理) ----
                # 历史修复：vgg_loss_fn 之前在 __init__ 定义但从未进 loss 计算(死代码)，
                # 导致 vgg_weight>0 也不生效。现作为辅助损失加入总损失。
                loss_vgg = torch.tensor(0.0, device=self.device)
                if self.vgg_loss_fn is not None:
                    loss_vgg = self.vgg_weight * self.vgg_loss_fn(pred_xs, self.xs)

                # ---- GAN对抗损失 (判别器区分真假幅值图，逼生成器恢复高频纹理) ----
                # 顺序：先训判别器D(用detach切断梯度)，再算生成器对抗损失G(用更新后的D)。
                loss_adv = torch.tensor(0.0, device=self.device)
                if self.use_gan:
                    pred_mag = torch.sqrt(pred_xs[:, 0:1] ** 2 + pred_xs[:, 1:2] ** 2 + 1e-8)
                    xs_mag = torch.sqrt(self.xs[:, 0:1] ** 2 + self.xs[:, 1:2] ** 2 + 1e-8)
                    # LSGAN判别器损失: D(real)→1, D(fake=detach)→0
                    d_real = self.d_net(xs_mag)
                    d_fake = self.d_net(pred_mag.detach())
                    d_loss = 0.5 * (nn.functional.mse_loss(d_real, torch.ones_like(d_real)) +
                                    nn.functional.mse_loss(d_fake, torch.zeros_like(d_fake)))
                    self.d_optimizer.zero_grad()
                    d_loss.backward()
                    self.d_optimizer.step()
                    # 生成器对抗损失: 让更新后的D把生成图判为真
                    d_fake_g = self.d_net(pred_mag)
                    loss_adv = self.gan_weight * nn.functional.mse_loss(
                        d_fake_g, torch.ones_like(d_fake_g))
                    self.log_dict["loss_d"] = d_loss.item()

                loss = loss_i + loss_k + loss_freq + loss_ssim + loss_vgg + loss_adv
            else:
                raise NotImplementedError("Not op_loss, default using score_loss.")

        # 反向传播
        if self.use_fp16:
            self.scaler.scale(loss).backward()
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            self.optimizer.step()

        # EMA更新（在每次optimizer.step()之后）
        if self.use_ema:
            self._ema_update()

        self.log_dict["loss"] = loss.item()
        if self.op_loss == 'sec':
            self.log_dict["loss_k"] = loss_k.item()
            self.log_dict["loss_i"] = loss_i.item()
            if self.freq_loss_fn is not None:
                self.log_dict["loss_freq"] = loss_freq.item()
            if self.ssim_loss_fn is not None:
                self.log_dict["loss_ssim"] = loss_ssim.item()
            if self.vgg_loss_fn is not None:
                self.log_dict["loss_vgg"] = loss_vgg.item()
            if self.use_gan:
                self.log_dict["loss_adv"] = loss_adv.item()
        else:
            self.log_dict["loss_k"] = loss.item()
            self.log_dict["loss_i"] = loss.item()

    def test_base(self, sde=None,mask=None,y=None, save_states=False,save_dir=None):

        self.model.eval()
        if self.use_ema:
            self._ema_apply()
        with torch.no_grad():
            sde.set_model(self.model.module if isinstance(self.model, DataParallel) else self.model)
            if mask != None:
                print('test_base_plus')
                self.output = sde.reverse_re_plus(self.xt,y,mask,save_states=save_states,save_dir=save_dir)
            else:
                print('test_base')
                self.output = sde.reverse_re(self.xt, save_states=save_states,save_dir=save_dir)
            sde.set_model(self.model)

        self.model.train()
        if self.use_ema:
            self._ema_restore()


    def test_sde(self, sde=None, y=None,condition=None,mask=None,N=-1,save_states=False,save_dir=None,use_inver_fp=False,use_tv=False):
        self.model.eval()
        if self.use_ema:
            self._ema_apply()
        with torch.no_grad():
            print('test_sde_plus')
            # DataParallel eval模式有bug, 临时unwrap
            sde.set_model(self.model.module if isinstance(self.model, DataParallel) else self.model)
            self.output = sde.reverse_sde_plus_add(self.xt,y,condition,mask,N=N, save_states=save_states, save_dir='sde_state',use_inver_fp=use_inver_fp,use_tv=use_tv)
            sde.set_model(self.model)
        self.model.train()
        if self.use_ema:
            self._ema_restore()

    def test_dpm(self, sde=None, y=None, condition=None, mask=None, N=12,
                 use_inver_fp=True, use_tv=True, t_start=None):
        """DPM-Solver++ 验证（替代SDE 140步，速度快+精度高）

        Args:
            t_start: 退化级别(None=从self.N开始)。验证时必须传入实际退化t
                     (如4×→t=120)，否则DPM从t=140起步导致时间步错位。
        """
        self.model.eval()
        if self.use_ema:
            self._ema_apply()
        with torch.no_grad():
            # DataParallel eval模式有bug, 临时unwrap
            sde.set_model(self.model.module if isinstance(self.model, DataParallel) else self.model)
            self.output = sde.reverse_dpm_solver_plus(
                self.xt, y, mask, N=N, use_inver_fp=use_inver_fp, use_tv=use_tv,
                t_start=t_start)
            sde.set_model(self.model)
        self.model.train()
        if self.use_ema:
            self._ema_restore()

    def test_dpm_progressive(self, sde=None, y=None, condition=None, mask=None,
                             step_list=None, steps_per_scale=4,
                             use_inver_fp=True, use_tv=True, t_start=None):
        """渐进式 DPM 验证（分阶段，每阶段 res_out=中间尺度，对齐训练范式）

        与 test_dpm 的区别：不走单阶段 reverse_dpm_solver_plus（res_out 硬编码
        full_size，落在训练分布外→平滑），而是 reverse_dpm_progressive 分阶段，
        每阶段 res_out=该阶段中间目标尺度，与训练 generate_random_degenerate_gu
        的 res_s 语义一致，用于修复 SSIM 偏低。

        Args:
            step_list: mask 宽度列表(从退化到完整)，如 4×(64→256)→[64,128,256]，
                       8×(40→320)→[40,80,160,320]。None 用默认 5 级列表。
            steps_per_scale: 每阶段 DPM 去噪步数。
            t_start: 退化级别，用于过滤比输入退化更严重的阶段。
        """
        self.model.eval()
        if self.use_ema:
            self._ema_apply()
        with torch.no_grad():
            sde.set_model(self.model.module if isinstance(self.model, DataParallel) else self.model)
            self.output = sde.reverse_dpm_progressive(
                self.xt, step_list=step_list, steps_per_scale=steps_per_scale,
                use_inver_fp=use_inver_fp, mask=mask, y=y, use_tv=use_tv,
                t_start=t_start)
            sde.set_model(self.model)
        self.model.train()
        if self.use_ema:
            self._ema_restore()

    def test_sde_t_s(self, sde=None, y=None,condition=None,mask=None,N=-1,save_states=False,save_dir=None,use_inver_fp=False,use_tv=False,time_t=None,time_s=None):
        self.model.eval()
        with torch.no_grad():
            print('test_sde_plus')
            sde.set_model(self.model.module if isinstance(self.model, DataParallel) else self.model)
            _, self.output = sde.reverse_sde_plus_add_t_s(self.xt,y,condition,mask,N=N, save_states=save_states, save_dir='sde_state',use_inver_fp=use_inver_fp,use_tv=use_tv,time_t=time_t,time_s=time_s)
            sde.set_model(self.model)

        self.model.train()




    def get_current_log(self):
        return self.log_dict

    def get_current_visuals(self, need_GT=True):

        out_dict = OrderedDict()

        out_dict["Input"] = self.input.detach()[0].float().cpu()
        out_dict["Re"] = self.output.detach()[0].float().cpu()
        if need_GT:
            out_dict["GT"] = self.gt.detach()[0].float().cpu()
        return out_dict

    def print_network(self):
        s, n = self.get_network_description(self.model)
        if isinstance(self.model, nn.DataParallel) or isinstance(
            self.model, DistributedDataParallel
        ):
            net_struc_str = "{} - {}".format(
                self.model.__class__.__name__, self.model.module.__class__.__name__
            )
        else:
            net_struc_str = "{}".format(self.model.__class__.__name__)
        if self.rank <= 0:
            logger.info(
                "Network G structure: {}, with parameters: {:,d}".format(
                    net_struc_str, n
                )
            )
            logger.info(s)


    def load(self):
        load_path_M = self.opt["path"]["pretrain_model"]
        if load_path_M is not None:
            logger.info("Loading model for  [{:s}] ...".format(load_path_M))
            self.load_network(load_path_M, self.model, self.opt["path"]["strict_load"])


    def save(self, iter_label,epoch):
        # 保存时默认使用EMA权重（更好的泛化性能）
        if self.use_ema:
            self._ema_apply()
        self.save_network(self.model, "RG", iter_label)
        if self.use_ema:
            self._ema_restore()


    def save_last(self, iter_label):
        self.save_network(self.model, 'NOEMA' ,iter_label)

    # ============================================================
    # EMA（指数移动平均）方法
    # ============================================================

    def _ema_register(self):
        """注册EMA影子参数（从底层模型复制）"""
        # 获取底层模型（Unwrap DataParallel/DDP）
        inner = self.model.module if hasattr(self.model, 'module') else self.model
        for name, param in inner.named_parameters():
            if param.requires_grad:
                self.ema_shadow[name] = param.data.clone().detach()

    def _ema_update(self):
        """更新EMA影子参数: shadow = decay * shadow + (1-decay) * current"""
        inner = self.model.module if hasattr(self.model, 'module') else self.model
        for name, param in inner.named_parameters():
            if param.requires_grad:
                if name in self.ema_shadow:
                    self.ema_shadow[name].data = (
                        self.ema_decay * self.ema_shadow[name].data +
                        (1.0 - self.ema_decay) * param.data
                    )

    def _ema_apply(self):
        """将EMA影子参数应用到模型（用于验证/保存）"""
        inner = self.model.module if hasattr(self.model, 'module') else self.model
        for name, param in inner.named_parameters():
            if param.requires_grad and name in self.ema_shadow:
                self.ema_backup[name] = param.data.clone()
                param.data = self.ema_shadow[name].data

    def _ema_restore(self):
        """恢复原始参数（验证/保存后）"""
        inner = self.model.module if hasattr(self.model, 'module') else self.model
        for name, param in inner.named_parameters():
            if param.requires_grad and name in self.ema_backup:
                param.data = self.ema_backup[name]
        self.ema_backup = {}

