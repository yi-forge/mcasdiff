"""Abstract SDE classes, Reverse SDE, and VE/VP SDEs."""
import abc
import torch
import numpy as np
import fastmri
import math
from tqdm import tqdm
import torchvision.utils as tvul
import os
import matplotlib.pyplot as plt
from utils.img_util import *
import matplotlib.pyplot as plt

import torchvision


class SRDPM:
    def __init__(self,N,max_sigma,noise_schedule='consine',eps=0.01,device=None,full_size=320,full_gt_prob=0.0):
      self.N = N
      self.dt = 1 / N
      self.device = device
      self.max_sigma = max_sigma
      # 目标高分辨率尺寸(HR)。默认320保持向后兼容；HR=96时传入full_size=96，
      # k空间中心mask宽度与res_in/res_out随之缩放，支持任意HR基准测试。
      self.full_size = full_size
      # 方向A: 完整GT监督概率(0~1)。以该概率让训练目标 time_s=0(完整GT)，
      # 使模型直接学习恢复完整高频；0=关闭(与原行为完全一致)。
      self.full_gt_prob = full_gt_prob

      self._initialize(self.max_sigma,N,noise_schedule,eps,full_size)

    def _initialize(self, max_sigma, N, schedule, eps=0.01, full_size=320):
        
        ###############################
        # mask list
        ###############################


        def gen_sequence(start, end, step):
            ############################################
            #### generate_Arithmetic progression  ####
            ############################################
            sequence = torch.arange(start, end-step, -step )
            return sequence


        def get_center_mask(im_shape, pct):
            ############################################
            ####    generate_center_mask    ####
            ############################################

            mask = np.zeros(im_shape)
            half_pct = (pct / 2)
            center = [int(x / 2) for x in im_shape]

            if len(im_shape) == 3:
                mask[center[0] - math.ceil(half_pct):math.ceil(center[0] + half_pct),
                center[1] - math.ceil( half_pct):math.ceil(center[1] + half_pct),
                center[2] - math.ceil(half_pct):math.ceil(center[2] + half_pct)] = 1

            elif len(im_shape) == 2:
                mask[center[0] - math.ceil(half_pct):math.ceil(center[0] +  half_pct),
                center[1] - math.ceil(half_pct):math.ceil(center[1] + half_pct)] = 1
            return mask


        def gen_mask(image_shape, full_size):
            ############################################
            ####    generate_all_center_mask    ####
            ############################################
            mask =  []
            # 尺度序列: full_size → full_size//8 (1×→8×)，步长2
            total_scale = gen_sequence(full_size, full_size // 8, 2)

            for i in range(len(total_scale)):
                m = get_center_mask(image_shape, total_scale[i])
                m = torch.from_numpy(m)
                mm = torch.stack((m,m), dim = 0).view(1,2,full_size,full_size)
                mm = mm.permute(0,2,3,1)
                mm = mm.float()
                mask.append(mm)
            return mask

        def gaussian_kernel(size, sigma):
            x = torch.arange(start = -size//2+1, end  = size//2+1, step = 1, dtype = torch.float32)
            y = x.view(-1, 1)
            x0, y0 = 0,0
            kernel = torch.exp(-0.5 * ((x-x0)**2+(y-y0)**2/sigma **2))
            kernel /= kernel.sum()
            return kernel





        def constant_theta_schedule(timesteps, v=1.):
            """
            constant schedule
            """
            print('constant schedule')
            timesteps = timesteps + 1 # T from 1 to 100
            return torch.ones(timesteps, dtype=torch.float32)


        def linear_theta_schedule(timesteps):
            """
            linear schedule
            """
            print('linear schedule')
            timesteps = timesteps + 1 # T from 1 to 100
            scale = 1000 / timesteps
            beta_start = scale * 0.0001
            beta_end = scale * 0.02
            return torch.linspace(beta_start, beta_end, timesteps, dtype=torch.float32)

        # cosine theta
        def cosine_theta_schedule(timesteps, s = 0.008):
            """
            cosine schedule
            """
            print('cosine schedule')
            timesteps = timesteps + 2 # for truncating from 1 to -1
            steps = timesteps + 1
            x = torch.linspace(0, timesteps, steps, dtype=torch.float32)
            alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
            alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
            betas = 1 - alphas_cumprod[1:-1]
            return betas


        def get_thetas_cumsum(thetas):
            return torch.cumsum(thetas, dim=0)


        def get_sigmas(thetas):
            return torch.sqrt(max_sigma**2 * 2 * thetas)


        def get_sigma_bars(thetas_cumsum):
            return torch.sqrt(max_sigma**2 * (1 - torch.exp(-2 * thetas_cumsum * self.dt)))
        

        if schedule == 'cosine':
            thetas = cosine_theta_schedule(N)
        elif schedule == 'linear':
            thetas = linear_theta_schedule(N)
        elif schedule == 'constant':
            thetas = constant_theta_schedule(N)
        else:
            print('Not implemented such schedule yet!!!')


        sigmas = get_sigmas(thetas)
        thetas_cumsum = get_thetas_cumsum(thetas) - thetas[0] # for that thetas[0] is not 0
        self.dt = -1 / thetas_cumsum[-1] * math.log(eps)
        sigma_bars = get_sigma_bars(thetas_cumsum)
        
        self.thetas = thetas.to(self.device)
        self.sigmas = sigmas.to(self.device)
        self.thetas_cumsum = thetas_cumsum.to(self.device)
        self.sigma_bars = sigma_bars.to(self.device)

        self.model = None
        self.mask = gen_mask((full_size, full_size), full_size)

    def get_xt_mean(self,x0,mask_t):

        x_k = fastmri.fft2c(x0.permute(0,2,3,1))

        xt_kmean = x_k * mask_t

        xt_mean = fastmri.ifft2c(xt_kmean)

        xt_mean = xt_mean.permute(0,3,1,2)
        return xt_mean

    def get_xs_s_mean(self,x0,mask_t):

        x_k = fastmri.fft2c(x0.permute(0,2,3,1))

        xt_kmean = x_k * mask_t
        w = int(torch.sqrt(mask_t.sum()/2))
        w = int((320-w)/2)
        xt_kmean = xt_kmean[:,w:-w,w:-w,:]

        xt_mean = fastmri.ifft2c(xt_kmean)

        xt_mean = xt_mean.permute(0,3,1,2)
        return xt_mean

    def get_xt_mean_k(self,x0,mask_t):

        x_k = fastmri.fft2c(x0.permute(0,2,3,1))

        xt_kmean = x_k * mask_t

        xt_kmean = xt_kmean.permute(0,3,1,2)
        return xt_kmean

    def set_mask(self,t):
        mask_t = self.mask[t]
        mask_t = mask_t.to(self.device)
        return mask_t


    def get_xt_noise(self,noise,mask_t):

        n_k = fastmri.fft2c(noise.permute(0,2,3,1))

        nt_k = (torch.ones_like(mask_t) -mask_t)*n_k 

        noise_t = fastmri.ifft2c(nt_k)

        noise_t = noise_t.permute(0,3,1,2)
        return noise_t


    def get_xt_noisei(self,noise,mask_t):
        noise_t = torch.randn_like(noise)
        return noise_t

    

    def get_xt(self,x0,t):


        # mask
        mask_t = self.mask[t]
        mask_t = mask_t.to(self.device)

        # At(x0)
        x_k = fastmri.fft2c(x0.permute(0,2,3,1))
        xt_kmean = x_k * mask_t


        # (I-At)z
        noise = torch.randn_like(x0)
        n_k = fastmri.fft2c(noise.permute(0,2,3,1))
        nt_k = (torch.ones_like(mask_t) -mask_t)*n_k 



        # sigma_t 
        sigma_t = self.get_sigma(t)


        xt_k = xt_kmean + sigma_t * nt_k
        xt = fastmri.ifft2c(xt_k)
        
        xt = xt.permute(0,3,1,2)

        return xt

    def get_xt1(self,x0,t):


        # mask
        mask_t = self.mask[t]
        mask_t = mask_t.to(self.device)
        # sigma_t 
        sigma_t = self.get_sigma(t)
        # At(x0)


        x_k = fastmri.fft2c(x0.permute(0,2,3,1))
        xt_kmean = x_k * mask_t

        if t ==0:
            xt_kmean_samll = xt_kmean
        else:
            xt_kmean_samll = xt_kmean[:,t:-t,t:-t,:]

        xt_small = fastmri.ifft2c(xt_kmean_samll).permute(0,3,1,2)
        
        noise = sigma_t * torch.randn_like(x0)
        n_k = fastmri.fft2c(noise.permute(0,2,3,1))
        xt_k = xt_kmean# + n_k

        xt_k = xt_k.permute(0,3,1,2)

        xt_mean = fastmri.ifft2c(xt_kmean).permute(0,3,1,2)
        xt = xt_mean #+  noise
        return xt,xt_k,xt_small
    
    # TODO
    def get_sigma(self,t):
        
        sigma_t = self.sigma_bars[t]

        return sigma_t
    
    def set_model(self, model):
        self.model = model

    def pred_fn(self, xt, t, res):
        """以带噪图像、时间步及分辨率条件预测当前切片。"""
        return self.model(xt, t, res)

    def get_score_from_x0(self,x0_pred,xt, t):
        # mask
        mask_t = self.mask[t]
        mask_t = mask_t.to(self.device)
        A_xt = self.get_xt_mean(x0_pred,mask_t)
        sigma_t = self.get_sigma(t)
        score = (A_xt-xt)/(sigma_t ** 2)
        return score
    

    def reverse_base_add_sde(self, xt, N=-1, save_states=False, save_dir='sde_state'):
        N = self.N if N < 0 else N
        b = xt.shape[0]

        for t in tqdm(reversed(range(1, N + 1))):
            time = t * torch.ones((b,)).long()
            time = time.to(self.device)
            timestepsnet = time.float()
            prev_t = t-1
            pred_x0 = self.pred_fn(xt,timestepsnet)
            pred_x0 = self.process_x0(pred_x0)

            mask_t = self.set_mask(t)

            mask_t_prev = self.set_mask(prev_t)
            xt_prev_mean = self.get_xt_mean(pred_x0,mask_t=mask_t_prev)
            sigma_t_prev = self.get_sigma(prev_t)
            
            xt_mean = self.get_xt_mean(pred_x0,mask_t=mask_t)
            xt_mean1 = self.get_xt_mean(xt,mask_t=mask_t)

            noise = torch.randn_like(xt)



            xt =xt_mean1 - xt_mean + xt_prev_mean + sigma_t_prev * noise


            if save_states: 
                if not os.path.exists(save_dir):
                        os.makedirs(save_dir, exist_ok=True)
                interval = self.N // 7
                if t % interval == 0:
                    idx = t // interval
                    
                    xt_img = torch.abs(xt[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave( f'{save_dir}/mix_xt_{t}.png',xt_img, cmap="gray")
                    x0_img = torch.abs(pred_x0[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave(f'{save_dir}/mix_x0_{t}.png', x0_img,cmap="gray")

        return xt



    def reverse_sde(self, xt, N=-1, save_states=False, save_dir='sde_state'):
        N = self.N if N < 0 else N
        b = xt.shape[0]

        for t in tqdm(reversed(range(1, N + 1))):
            time = t * torch.ones((b,)).long()
            time = time.to(self.device)
            timestepsnet = time.float()
            prev_t = t-1
            pred_x0 = self.pred_fn(xt,timestepsnet)
            pred_x0 = self.process_x0(pred_x0)
            score = self.get_score_from_x0(pred_x0,xt,t)
            # xt - xt-1
            xt = self.reverse_sde_onestep(xt,pred_x0, score, t,prev_t)


            if save_states: 
                if not os.path.exists(save_dir):
                        os.makedirs(save_dir, exist_ok=True)
                interval = self.N // 7 #
                if t % interval == 0:
                    idx = t // interval
                    
                    xt_img = torch.abs(xt[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave( f'{save_dir}/sde_xt_{t}.png',xt_img, cmap="gray")
                    x0_img = torch.abs(pred_x0[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave(f'{save_dir}/sde_x0_{t}.png', x0_img,cmap="gray")

        return xt


    # @torch.no_grad()
    def reverse_sde_plus(self, x,y,mask,N=-1, save_states=False, save_dir='sde_state',use_tv=True):
        lr  = 100
        N = self.N if N < 0 else N
        xt = x
        y = y
        b = xt.shape[0]

        for t in tqdm(reversed(range(1, N + 1))):
            #t = min(t,140)
            time = t * torch.ones((b,)).long()
            time = time.to(self.device)
            timestepsnet = time.float()
            prev_t = t-1
            pred_x0 = self.pred_fn(xt,timestepsnet)
            pred_x0 = self.process_x0(pred_x0)
            pred_x0 = self.inver_fp(pred_x0,mask,y)


            if use_tv:
                with torch.set_grad_enabled(True):
                    for i in range(1):
                        pred_x0.requires_grad_()
                        loss = tv_loss(pred_x0)
                        loss.backward()
                        with torch.no_grad():
                            pred_x0.add_(pred_x0.grad, alpha=-lr/2)
                        pred_x0.grad.zero_()
                        pred_x0.requires_grad_(False)
                pred_x0 = self.inver_fp(pred_x0,mask,y)



            score = self.get_score_from_x0(pred_x0,xt,t)
            
            # xt - xt-1
            xt = self.reverse_sde_onestep(xt,pred_x0, score, t,prev_t)


            if save_states: 
                interval = self.N // 14
                if t % interval == 0:
                    idx = t // interval
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir, exist_ok=True)
                    xt_img = torch.abs(xt[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave( f'{save_dir}/sde_plus_xt_{t}.png',xt_img, cmap="gray")
                    x0_img = torch.abs(pred_x0[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave(f'{save_dir}/sde_plus_x0_{t}.png', x0_img,cmap="gray")

        return xt
    
    def reverse_sde_plus_add(self, x,y,condition,mask,N=-1, save_states=False, save_dir='sde_state',use_inver_fp=False,use_tv=False):
        lr  = 100
        N = self.N if N < 0 else N
        xt = x
        y = y
        b = xt.shape[0]

        condition = condition.float()
        for t in tqdm(reversed(range(1, N + 1))):
            mask_t = t
            t = min(t, 140)
            time = t * torch.ones((b,)).long()
            time = time.to(self.device)
            timestepsnet = time.float()
            prev_t = t - 1
            res_in = (320 - 2 * t, 320 - 2 * t)
            res_out = (320, 320)
            res = self.get_res_s(res_in,res_out)
            res = res.to(self.device)
            mask_time = mask_t * torch.ones((b,)).long()
            mask_time = mask_time.to(self.device)
            mask_timestepsnet = mask_time.float()
            netinput = torch.cat([xt.float()],dim=1)
            pred_x0 = self.pred_fn(netinput, mask_timestepsnet, res)
            pred_x0 = self.process_x0(pred_x0)
            if use_inver_fp:
                pred_x0 = self.inver_fp(pred_x0,mask,y)


            if use_tv:
                with torch.set_grad_enabled(True):
                    for i in range(1):
                        pred_x0.requires_grad_()
                        loss = tv_loss(pred_x0)
                        loss.backward()
                        with torch.no_grad():
                            pred_x0.add_(pred_x0.grad, alpha=-lr/2)
                        pred_x0.grad.zero_()
                        pred_x0.requires_grad_(False)
                pred_x0 = self.inver_fp(pred_x0,mask,y)


            score = self.get_score_from_x0(pred_x0,xt,t)
            
            # xt - xt-1
            xt = self.reverse_sde_onestep_add(xt,pred_x0, score, t,prev_t,mask_t)


            if save_states: 
                interval = self.N // 14
                if t % interval == 0:
                    idx = t // interval
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir, exist_ok=True)
                    xt_img = torch.abs(xt[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave( f'{save_dir}/sde_plus_xt_{t}.png',xt_img, cmap="gray")
                    x0_img = torch.abs(pred_x0[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave(f'{save_dir}/sde_plus_x0_{t}.png', x0_img,cmap="gray")

        return xt


    def reverse_sde_plus_add_t_s(self, x,y,condition,mask,N=-1, save_states=False, save_dir='sde_state',use_inver_fp=False,use_tv=True,time_t=None,time_s=None):
        lr  = 100
        N = time_t
        xt = x
        y = y
        b = xt.shape[0]

        condition = condition.float()
        for t in tqdm(reversed(range(time_s+1, N + 1))):
            if t > 200:
                time_s = int((320 - 80) / 2)
                mask_t = t
                t = min(t, 140)
                time = t * torch.ones((b,)).long()
                time = time.to(self.device)
                timestepsnet = time.float()
                prev_t = t - 1
                res_in = (320 - 2 * t, 320 - 2 * t)
                res_out = (320 - 2 * time_s, 320 - 2 * time_s)
                res = self.get_res_s(res_in, res_out)
                res = res.to(self.device)
                mask_time = mask_t * torch.ones((b,)).long()
                mask_time = mask_time.to(self.device)
                mask_timestepsnet = mask_time.float()
                netinput = xt.float()  # torch.cat([xt.float(),condition],dim=1)
                pred_x0 = self.pred_fn(netinput, mask_timestepsnet, res)
                pred_x0 = self.process_x0(pred_x0)
                if use_inver_fp:
                    pred_x0 = self.inver_fp(pred_x0, mask, y)

                if use_tv:
                    with torch.set_grad_enabled(True):
                        for i in range(1):
                            pred_x0.requires_grad_()
                            loss = tv_loss(pred_x0)
                            loss.backward()
                            with torch.no_grad():
                                pred_x0.add_(pred_x0.grad, alpha=-lr / 2)
                            pred_x0.grad.zero_()
                            pred_x0.requires_grad_(False)
                    pred_x0 = self.inver_fp(pred_x0, mask, y)
            else:
                mask_t = t
                t = min(t, 140)
                time = t * torch.ones((b,)).long()
                time = time.to(self.device)
                timestepsnet = time.float()
                prev_t = t - 1
                res_in = (320 - 2 * t, 320 - 2 * t)
                res_out = (320 - 2 * time_s, 320 - 2 * time_s)
                res = self.get_res_s(res_in, res_out)
                res = res.to(self.device)
                mask_time = mask_t * torch.ones((b,)).long()
                mask_time = mask_time.to(self.device)
                mask_timestepsnet = mask_time.float()
                netinput = xt.float()  # torch.cat([xt.float(),condition],dim=1)
                pred_x0 = self.pred_fn(netinput, mask_timestepsnet, res)
                pred_x0 = self.process_x0(pred_x0)
                if use_inver_fp:
                    pred_x0 = self.inver_fp(pred_x0, mask, y)

                if use_tv:
                    with torch.set_grad_enabled(True):
                        for i in range(1):
                            pred_x0.requires_grad_()
                            loss = tv_loss(pred_x0)
                            loss.backward()
                            with torch.no_grad():
                                pred_x0.add_(pred_x0.grad, alpha=-lr / 2)
                            pred_x0.grad.zero_()
                            pred_x0.requires_grad_(False)
                    pred_x0 = self.inver_fp(pred_x0, mask, y)


            score = self.get_score_from_x0(pred_x0,xt,t)
            
            # xt - xt-1
            xt = self.reverse_sde_onestep_add(xt,pred_x0, score, t,prev_t,mask_t)


            if save_states: 
                interval = self.N // 14
                if t % interval == 0:
                    idx = t // interval
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir, exist_ok=True)
                    xt_img = torch.abs(xt[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave( f'{save_dir}/sde_plus_xt_{t}.png',xt_img, cmap="gray")
                    x0_img = torch.abs(pred_x0[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave(f'{save_dir}/sde_plus_x0_{t}.png', x0_img,cmap="gray")

        return xt,pred_x0




    def inver_fp(self,x0,mask,y):
        x_k = fastmri.fft2c(x0.permute(0,2,3,1))
        x_k_inv_mask = x_k *(torch.ones_like(mask)-mask)

        y_k = fastmri.fft2c(y.permute(0,2,3,1))
        y_k_mask = y_k * mask

        x0 = fastmri.ifft2c(x_k_inv_mask+y_k_mask)

        x0 = x0.permute(0,3,1,2)
        
        return x0


    def reverse_re(self, xt, N=-1, save_states=False, save_dir='sde_state'):
        N = self.N if N < 0 else N
        b = xt.shape[0]

        for t in tqdm(reversed(range(1, N + 1))):
            time = t * torch.ones((b,)).long()
            time = time.to(self.device)
            timestepsnet = time.float()

            prev_t = t-1
            pred_x0 = self.pred_fn(xt,timestepsnet)
            pred_x0 = self.process_x0(pred_x0)

            mask_t_prev = self.set_mask(prev_t)
            xt_prev_mean = self.get_xt_mean(pred_x0,mask_t=mask_t_prev)
            sigma_t_prev = self.get_sigma(prev_t)
            
            noise = torch.randn_like(xt)


            xt = xt_prev_mean + sigma_t_prev * noise


            if save_states: 
                interval = self.N // 7
                if t % interval == 0:
                    idx = t // interval
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir, exist_ok=True)
                    xt_img = torch.abs(xt[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave( f'{save_dir}/base_xt_{t}.png',xt_img, cmap="gray")
                    x0_img = torch.abs(pred_x0[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave(f'{save_dir}/base_x0_{t}.png', x0_img,cmap="gray")
        return xt


    def reverse_re_plus(self, x,y,mask,N=-1, save_states=False, save_dir='sde_state'):
        N = self.N if N < 0 else N
        xt = x
        y = y
        b = xt.shape[0]
        for t in tqdm(reversed(range(1, N + 1))):
            time = t * torch.ones((b,)).long()
            time = time.to(self.device)
            timestepsnet = time.float()
            prev_t = t-1
            pred_x0 = self.pred_fn(xt,timestepsnet)
            pred_x0 = self.process_x0(pred_x0)

            pred_x0 = self.inver_fp(pred_x0,mask,y)


            mask_t_prev = self.set_mask(prev_t)
            xt_prev_mean = self.get_xt_mean(pred_x0,mask_t=mask_t_prev)
            sigma_t_prev = self.get_sigma(prev_t)
            
            noise = torch.randn_like(xt)


            xt = xt_prev_mean + sigma_t_prev * noise

            if save_states: 
                interval = self.N // 7
                if t % interval == 0:
                    idx = t // interval
                    if not os.path.exists(save_dir):
                        os.makedirs(save_dir, exist_ok=True)
                    xt_img = torch.abs(xt[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave( f'{save_dir}/base_plus_xt_{t}.png',xt_img, cmap="gray")
                    x0_img = torch.abs(pred_x0[0,0]+xt[0,1]*1j).cpu().data.numpy()
                    plt.imsave(f'{save_dir}/base_plus_x0_{t}.png', x0_img,cmap="gray")
        return xt




    def reverse_sde_onestep(self,xt,pred_x0,score,t,t_prev,save_dir=None):
        mask_t = self.mask[t]
        mask_t = mask_t.to(self.device)
        mask_t_prev = self.mask[t_prev]
        mask_t_prev = mask_t_prev.to(self.device)

        sigma_t = self.get_sigma(t)
        sigma_t_prev = self.get_sigma(t_prev)

        increment = self.add_increment(pred_x0,mask_t,mask_t_prev,t,save_dir)
        denoise = self.sde_denoise(score,mask_t,mask_t_prev,sigma_t,sigma_t_prev)

        noise = torch.randn_like(xt)
        addnoise = self.sde_add_noise(noise,mask_t_prev,sigma_t,sigma_t_prev)

        x_prev  =xt + increment - denoise + addnoise

        return x_prev 
    
    def reverse_sde_onestep_add(self,xt,pred_x0,score,t,t_prev,maskt,save_dir=None):
        mask_t = self.mask[maskt]
        mask_t = mask_t.to(self.device)
        mask_t_prev = self.mask[maskt-1]
        mask_t_prev = mask_t_prev.to(self.device)

        sigma_t = self.get_sigma(t)
        sigma_t_prev = self.get_sigma(t_prev)

        

        increment = self.add_increment(pred_x0,mask_t,mask_t_prev,t,save_dir)


        denoise = self.sde_denoise(score,mask_t,mask_t_prev,sigma_t,sigma_t_prev)

        noise = torch.randn_like(xt)
        addnoise = self.sde_add_noise(noise,mask_t_prev,sigma_t,sigma_t_prev)
        
      
        x_prev  =xt + increment - denoise + addnoise

        return x_prev 
    

    def add_increment(self,x0,mask_t,mask_t_prev,t,save_dir = None):
        
        increment = self.get_xt_mean(x0,mask_t_prev) - self.get_xt_mean(x0,mask_t)

        return increment


    def sde_denoise(self,score,mask_t,mask_t_prev,sigma_t,sigma_t_prev):
        
        denoise1 = (sigma_t_prev **2 - sigma_t**2) * score

        return denoise1


    def sde_add_noise(self,noise,mask_t_prev,sigma_t,sigma_t_prev):

        scale = (sigma_t**2 - sigma_t_prev**2).sqrt()
        snoise = scale * noise
        return snoise

    


    def forward(self, x0, N=-1, save_dir='forward_state'):
        N = self.N if N < 0 else N
        x = x0.clone()
        for t in tqdm(range(0, N + 1)):
            xt,xt_k ,xt_samll = self.get_xt1(x, t)
            os.makedirs(save_dir, exist_ok=True)
            xt_k1 = torch.abs(xt_k[:,0,:,:]+xt_k[:,1,:,:]*1j)
            tvul.save_image(xt_k1.data, f'{save_dir}/k_{t}.png', normalize=False)
            #import imageio
            xt = xt.cpu().data.numpy()
            xt_k = xt_k.cpu().data.numpy()
            xt_samll = xt_samll.cpu().data.numpy()

            out = np.abs(xt[0,0]+xt[0,1]*1j)
            out_k = np.abs(xt_k[0,0]+xt_k[0,1]*1j)
            out_small = np.abs(xt_samll[0,0]+xt_samll[0,1]*1j)

            plt.imsave(f'{save_dir}/x_{t}.png',out, cmap="gray")
            plt.imsave(f'{save_dir}/x_small_{t}.png',out_small, cmap="gray")

            
        return x


    def get_deg_t(self,x0,t=None):
        x0 = x0.to(self.device)
        b = x0.shape[0]
        if t is None :
            t =(self.N * torch.ones((b,1,1,1))).long()
        else:
            t = (t * torch.ones((b,1,1,1))).long()
        # 最严重退化(8×)对应的 t：full_size=320→140，full_size=96→42。
        # 不能用 self.N(=140) 硬编码，否则 HR<320 时 mask 越界。
        t_cond_val = (self.full_size - self.full_size // 8) // 2
        t_condition = (t_cond_val * torch.ones((b,1,1,1))).long()
        mask_condition = self.mask[t_condition]
        mask_condition = mask_condition.to(self.device)
        mask_t = self.mask[t]
        mask_t = mask_t.to(self.device)
        # sigma_t 
        sigma_t = self.get_sigma(min(t,140))

        # At(x0)
        x_k = fastmri.fft2c(x0.permute(0,2,3,1))


        xt_kmean = x_k * mask_t
        xt_condition_kmean = x_k * mask_condition

        xt_mean = fastmri.ifft2c(xt_kmean)
        xt_condition = fastmri.ifft2c(xt_condition_kmean)

        xt_noise = torch.randn_like(xt_mean)

        xt = xt_mean + sigma_t * xt_noise
        
        xt = xt.permute(0,3,1,2)

        return xt, mask_t, xt_mean.permute(0,3,1,2),xt_condition.permute(0,3,1,2)
    
    def get_deg_t_s(self,x0, t=None, s=None):
        x0 = x0.to(self.device)
        b = x0.shape[0]

        if t is None :
            t =(self.N * torch.ones((b,1,1,1))).long()
        else:
            t = (t * torch.ones((b,1,1,1))).long()
        t_condition = t
        mask_condition = self.mask[t_condition]
        mask_condition = mask_condition.to(self.device)
        mask_t = self.mask[t]
        mask_t = mask_t.to(self.device)
        # sigma_t 
        sigma_t = self.get_sigma(min(t,140))


        # At(x0)
        x_k = fastmri.fft2c(x0.permute(0,2,3,1))


        xt_kmean = x_k * mask_t

        xt_condition_kmean = x_k * mask_condition

        xt_mean = fastmri.ifft2c(xt_kmean)
        xt_condition = fastmri.ifft2c(xt_condition_kmean)

        xt_noise = torch.randn_like(xt_mean)

        xt = xt_mean + sigma_t * xt_noise

        
        xt = xt.permute(0,3,1,2)

        time_s =   (s * torch.ones((b,1,1,1))).long()
        mask_s = self.set_mask(time_s)
        xs = self.get_xt_mean(x0,mask_s)

        return xt, mask_t, xt_mean.permute(0,3,1,2),xt_condition.permute(0,3,1,2), xs, mask_s

    def get_deg_t_s_two(self, x0, sr, t=None, s=None):
        sr = sr.to(self.device)
        x0 = x0.to(self.device)
        b = sr.shape[0]

        if t is None:
            t = (self.N * torch.ones((b, 1, 1, 1))).long()
        else:
            t = (t * torch.ones((b, 1, 1, 1))).long()
        t_condition = t
        mask_condition = self.mask[t_condition]
        mask_condition = mask_condition.to(self.device)
        mask_t = self.mask[t]
        mask_t = mask_t.to(self.device)
        # sigma_t
        sigma_t = self.get_sigma(min(t, 140))

        # At(x0)
        x_k = fastmri.fft2c(sr.permute(0, 2, 3, 1))

        xt_kmean = x_k * mask_t

        xt_condition_kmean = x_k * mask_condition

        xt_mean = fastmri.ifft2c(xt_kmean)
        xt_condition = fastmri.ifft2c(xt_condition_kmean)
        xt_noise = torch.randn_like(xt_mean)
        xt = xt_mean + sigma_t * xt_noise
        xt = xt.permute(0, 3, 1, 2)

        time_s = (s * torch.ones((b, 1, 1, 1))).long()
        mask_s = self.set_mask(time_s)
        xs = self.get_xt_mean(x0, mask_s)
        return xt, mask_t, xt_mean.permute(0, 3, 1, 2), xt_condition.permute(0, 3, 1, 2), xs, mask_s


    def generate_random_degenerate_gu(self, x0, is_con=False, t_min=None, t_max=None):
        '''
        Training stage
        Randomly Generate Time t, Get Corresponding t and Degraded Image xt

        Args:
            x0: 原始图像
            is_con: 是否使用条件生成
            t_min: 可选，时间步下界（用于课程学习，None=使用默认1）
            t_max: 可选，时间步上界（用于课程学习，None=使用默认N）
        '''
        x0 = x0.to(self.device)

        batch_size = x0.shape[0]

        # 课程学习: 限制时间步范围控制超分尺度
        t_low = t_min if t_min is not None else 1
        t_high = t_max if t_max is not None else self.N
        t_low = max(1, t_low)
        t_high = min(self.N, t_high)
        timesteps = torch.randint(t_low, t_high + 1, (batch_size,)).long()

        res_in = (self.full_size - timesteps * 2, self.full_size - timesteps * 2)


        # 8× 退化对应的 mask 索引（full_size=320→140，full_size=256→112），不能硬编码 140
        mask_t_condition = self.set_mask((self.full_size - self.full_size // 8) // 2)
        xt_mean_condition = self.get_xt_mean(x0,mask_t_condition)

        mask_t = self.set_mask(timesteps)
        sigma_t = self.get_sigma(timesteps)

        xt_mean = self.get_xt_mean(x0,mask_t)
 
        xt_noise = torch.randn_like(x0)

        xt = xt_mean + sigma_t * xt_noise
        timesteps = timesteps
        
        if is_con and timesteps[0]>1:
            # 方向A: 以概率 full_gt_prob 让 time_s=0(完整GT)，直接监督完整高频，
            # 其余保持原样(低频xs渐进监督)。time_s=0时 mask_s全1、xs=x0、res_s=full。
            if self.full_gt_prob > 0 and torch.rand(1).item() < self.full_gt_prob:
                time_s = torch.zeros((batch_size,)).long()
                mask_s = self.set_mask(time_s)          # mask[0] 全1
                xs = self.get_xt_mean(x0, mask_s)       # = x0 (完整GT)
                res_s = (self.full_size, self.full_size)
                res = self.get_res_s(res_in, res_s)
            else:
                time_s =   torch.randint(1,timesteps[0].data,(batch_size,)).long()
                mask_s = self.set_mask(time_s)
                xs = self.get_xt_mean(x0,mask_s)
                res_s = (self.full_size - time_s * 2, self.full_size - time_s * 2)
                res = self.get_res_s(res_in,res_s)
        else:
            xs = x0
            time_s = torch.randint(1,2,(batch_size,)).long()
            res_s = (self.full_size, self.full_size)
            res = self.get_res_s(res_in,res_s)
            mask_s = torch.ones_like(mask_t)

        return timesteps,xt,xt_mean_condition,time_s,xs,res,mask_s


    def get_res_s(
        self, input_size,target_size
    ):

        add_time_ids = list(input_size  + target_size)
        add_time_ids = torch.tensor([add_time_ids])
        return add_time_ids

    def process_x0(self,x0):
        return x0.clamp(-1, 1)

    # =========================================================================
    # DPM-Solver++ 加速推理 (替代140步PC采样器，仅需15-20步)
    # =========================================================================

    def get_dpm_timesteps(self, num_steps=15, rho=0.9, t_start=None):
        """
        生成DPM-Solver++的指数间隔时间步
        rho越大，步长越偏向前期（噪声大的阶段）

        Args:
            num_steps: 推理步数
            rho: 指数调度系数
            t_start: 推理起始退化级别。None=从self.N(8×超分)开始；
                     传入退化级别t可对齐实际退化（如4×超分→t_start=120）。
        """
        # 关键修复: 推理必须从输入实际退化级别开始，而非固定self.N=140。
        # 否则验证退化4×(t=120)时，DPM仍从t=140起步，导致时间步错位20步、
        # res_in/时间嵌入/sigma全部偏移，精度随迭代下降。
        if t_start is None:
            t_start = self.N
        t_max = int(min(t_start, self.N))
        t_max = max(t_max, 1)  # 防止t_start=0导致除零
        t_seq = torch.linspace(0, t_max, num_steps + 1).flip(0)
        # 指数调度: 噪声大时步长大，噪声小时步长小
        t_rho = ((t_max ** (1 / rho) + torch.arange(0, num_steps + 1)
                  * (0 - t_max ** (1 / rho)) / num_steps) ** rho).long()
        t_rho = t_rho.clamp(0, self.N)  # 确保不越界
        return t_rho.to(self.device)

    def _dpm_step(self, xt, t_cur, t_next, use_inver_fp=False, mask=None, y=None, use_tv=False):
        """单步DPM去噪: 从t_cur到t_next, 扩展mask(increment) + 去噪(denoise)"""
        lr = 100
        t_cur = min(int(t_cur), 140)
        t_next = min(int(t_next), 140)
        if t_cur == t_next:
            return xt

        # 时间嵌入
        time = torch.tensor([t_cur]).long().to(self.device)
        res_in = (self.full_size - 2 * t_cur, self.full_size - 2 * t_cur)
        res_out = (self.full_size, self.full_size)
        res = self.get_res_s(res_in, res_out).to(self.device)

        # 模型预测
        pred_x0 = self.pred_fn(xt, time.float(), res)
        pred_x0 = self.process_x0(pred_x0)

        # 数据一致性
        if use_inver_fp and mask is not None and y is not None:
            pred_x0 = self.inver_fp(pred_x0, mask, y)

        # TV正则化（可选）
        if use_tv:
            with torch.set_grad_enabled(True):
                pred_x0.requires_grad_()
                loss_tv = tv_loss(pred_x0)
                loss_tv.backward()
                with torch.no_grad():
                    pred_x0.add_(pred_x0.grad, alpha=-lr / 2)
                pred_x0.grad.zero_()
                pred_x0.requires_grad_(False)
            if use_inver_fp and mask is not None and y is not None:
                pred_x0 = self.inver_fp(pred_x0, mask, y)

        # 步进: mask扩展 + 去噪
        mask_t_cur = self.set_mask(t_cur)
        mask_t_next = self.set_mask(t_next)
        xt_mean_cur = self.get_xt_mean(pred_x0, mask_t_cur)
        xt_mean_next = self.get_xt_mean(pred_x0, mask_t_next)
        sigma_t_cur = self.get_sigma(t_cur)
        sigma_t_next = self.get_sigma(t_next)
        score = self.get_score_from_x0(pred_x0, xt, t_cur)
        increment = xt_mean_next - xt_mean_cur
        denoise = (sigma_t_next ** 2 - sigma_t_cur ** 2) * score

        return xt + increment - denoise

    def reverse_dpm_solver(self, xt, N=15, save_states=False,
                           save_dir='dpm_state', use_inver_fp=False,
                           mask=None, y=None, use_tv=False, t_start=None):
        """
        DPM-Solver++ 3阶加速推理

        将140步SDE逆向过程压缩至15-20步，利用扩散ODE的半线性结构
        高阶指数积分器精确求解线性项，仅对非线性项使用网络估计。

        Args:
            xt: 退化输入 [B, 2, H, W]
            N: 推理步数 (默认15)
            mask, y: 数据一致性参数
            t_start: 推理起始退化级别(None=从self.N开始)。必须与xt的实际退化级别一致，
                     否则时间步错位导致精度下降。
        Returns:
            x0_pred: 重建结果 [B, 2, H, W]
        """
        timesteps = self.get_dpm_timesteps(N, t_start=t_start)

        for i in tqdm(range(N), desc='DPM-Solver++'):
            t_cur = int(timesteps[i].clamp(0, 140).item())
            t_next = int(timesteps[i + 1].clamp(0, 140).item())
            xt = self._dpm_step(xt, t_cur, t_next, use_inver_fp, mask, y, use_tv)

            # 保存中间状态
            if save_states:
                if not os.path.exists(save_dir):
                    os.makedirs(save_dir, exist_ok=True)
                if i % max(1, N // 7) == 0:
                    xt_img = torch.abs(xt[0, 0] + xt[0, 1] * 1j).cpu().data.numpy()
                    plt.imsave(f'{save_dir}/dpm_xt_{i}.png', xt_img, cmap="gray")

        return xt

    def reverse_progressive(self, xt, step_list=None, steps_per_scale=4,
                            use_inver_fp=False, mask=None, y=None, use_tv=False,
                            t_start=None):
        """
        渐进式 k空间重建 (对齐并优化 PRDDiff 核心机制)

        按 step_list(mask宽度列表) 显式分阶段，每阶段内部均匀插值
        steps_per_scale 步去噪，逐步从中心向外扩展 k空间、补全高频。

        Args:
            xt: 退化输入 [B, 2, H, W]
            step_list: mask宽度列表(从退化到完整), 默认 [40,80,160,200,320]
            steps_per_scale: 每个尺度区间内的去噪步数
            mask, y: 数据一致性参数
            t_start: 退化级别(None=默认8×)。传入实际退化t(如4×→120)时，
                     过滤掉比退化更严重的阶段，从退化级别起步，避免错位。
        Returns:
            重建结果 [B, 2, H, W]
        """
        if step_list is None:
            # 按 full_size 缩放: 320→[40,80,160,200,320], 96→[12,24,48,60,96]
            fs = self.full_size
            step_list = [fs // 8, fs // 4, fs // 2, int(fs / 1.6), fs]

        # 对齐退化级别: 过滤掉比输入退化更严重的阶段(mask宽度更小)
        if t_start is not None:
            t_start = int(min(t_start, self.N))
            deg_w = self.full_size - 2 * t_start  # 退化对应的mask宽度
            step_list = [w for w in step_list if int(w) >= deg_w]
            if not step_list or int(step_list[0]) != deg_w:
                step_list = [deg_w] + step_list

        # mask宽度 → 时间步 t = (full_size - mask_w) / 2
        t_list = [(self.full_size - int(w)) // 2 for w in step_list]

        for si in tqdm(range(len(t_list) - 1), desc='Progressive'):
            t_begin = t_list[si]
            t_end = t_list[si + 1]
            # 每个尺度区间内均匀插值 steps_per_scale 步去噪
            for k in range(1, steps_per_scale + 1):
                t_cur = round(t_begin + (t_end - t_begin) * (k - 1) / steps_per_scale)
                t_next = round(t_begin + (t_end - t_begin) * k / steps_per_scale)
                xt = self._dpm_step(xt, t_cur, t_next, use_inver_fp, mask, y, use_tv)

        return xt

    def reverse_dpm_progressive(self, xt, step_list=None, steps_per_scale=4,
                                use_inver_fp=True, mask=None, y=None, use_tv=True,
                                t_start=None):
        """渐进式 DPM 推理（对齐训练范式，修复 SSIM 平滑）

        训练时 res_s=(full-2*time_s) 恒为「中间尺度」(time_s 随机 < t)，模型只学过
        「从 t 尺度恢复一小步到中间 s」，从未学过 res_out=full。主线单阶段 DPM 却把
        res_out 硬编码为 full_size，落在训练分布外 → 过度平滑、SSIM 低。
        本方法按 step_list 分阶段，每阶段 res_out=该阶段中间目标尺度，与训练一致。

        Args:
            step_list: mask 宽度列表(从退化到完整)，默认 [full//8, full//4, full//2, full//1.6, full]
            steps_per_scale: 每阶段内 DPM 去噪步数
            t_start: 退化级别，用于过滤比输入退化更严重的阶段(如 4× 不经过 8× 阶段)
        """
        if step_list is None:
            fs = self.full_size
            step_list = [fs // 8, fs // 4, fs // 2, int(fs / 1.6), fs]

        # 对齐退化级别: 过滤掉比输入退化更严重的阶段(mask宽度更小)
        if t_start is not None:
            t_start = int(min(t_start, self.N))
            deg_w = self.full_size - 2 * t_start
            step_list = [w for w in step_list if int(w) >= deg_w]
            if not step_list or int(step_list[0]) != deg_w:
                step_list = [deg_w] + step_list

        # mask宽度 → 时间步 t = (full_size - mask_w) / 2
        t_list = [(self.full_size - int(w)) // 2 for w in step_list]

        for si in tqdm(range(len(t_list) - 1), desc='Progressive-DPM'):
            t_begin = t_list[si]
            t_end = t_list[si + 1]
            target_w = int(step_list[si + 1])   # 本阶段目标 mask 宽度(中间尺度)
            for k in range(1, steps_per_scale + 1):
                t_cur = round(t_begin + (t_end - t_begin) * (k - 1) / steps_per_scale)
                t_next = round(t_begin + (t_end - t_begin) * k / steps_per_scale)
                xt = self._dpm_step_target(xt, t_cur, t_next, target_w,
                                           use_inver_fp, mask, y, use_tv)

        return xt

    def _dpm_step_target(self, xt, t_cur, t_next, target_w,
                         use_inver_fp=False, mask=None, y=None, use_tv=False):
        """单步 DPM 去噪: res_out=target_w(中间尺度)，对齐训练范式(区别于硬编码 full)"""
        lr = 100
        t_cur = min(int(t_cur), 140)
        t_next = min(int(t_next), 140)
        if t_cur == t_next:
            return xt

        # 时间嵌入
        time = torch.tensor([t_cur]).long().to(self.device)
        res_in = (self.full_size - 2 * t_cur, self.full_size - 2 * t_cur)
        res_out = (target_w, target_w)          # 关键: 中间尺度，非 full_size
        res = self.get_res_s(res_in, res_out).to(self.device)

        # 模型预测
        pred_x0 = self.pred_fn(xt, time.float(), res)
        pred_x0 = self.process_x0(pred_x0)

        # 数据一致性
        if use_inver_fp and mask is not None and y is not None:
            pred_x0 = self.inver_fp(pred_x0, mask, y)

        # TV正则化（可选）
        if use_tv:
            with torch.set_grad_enabled(True):
                pred_x0.requires_grad_()
                loss_tv = tv_loss(pred_x0)
                loss_tv.backward()
                with torch.no_grad():
                    pred_x0.add_(pred_x0.grad, alpha=-lr / 2)
                pred_x0.grad.zero_()
                pred_x0.requires_grad_(False)
            if use_inver_fp and mask is not None and y is not None:
                pred_x0 = self.inver_fp(pred_x0, mask, y)

        # 步进: mask扩展 + 去噪
        mask_t_cur = self.set_mask(t_cur)
        mask_t_next = self.set_mask(t_next)
        xt_mean_cur = self.get_xt_mean(pred_x0, mask_t_cur)
        xt_mean_next = self.get_xt_mean(pred_x0, mask_t_next)
        sigma_t_cur = self.get_sigma(t_cur)
        sigma_t_next = self.get_sigma(t_next)
        score = self.get_score_from_x0(pred_x0, xt, t_cur)
        increment = xt_mean_next - xt_mean_cur
        denoise = (sigma_t_next ** 2 - sigma_t_cur ** 2) * score

        return xt + increment - denoise

    def reverse_dpm_solver_plus(self, xt, y, mask, N=15,
                                save_states=False, save_dir='dpm_state',
                                use_inver_fp=True, use_tv=True, t_start=None):
        """
        DPM-Solver++ 加速推理（带数据一致性，等价于原reverse_sde_plus）

        Args:
            t_start: 退化级别(None=从self.N开始)。必须与xt实际退化一致。
        """
        return self.reverse_dpm_solver(
            xt, N=N, save_states=save_states, save_dir=save_dir,
            use_inver_fp=use_inver_fp, mask=mask, y=y, use_tv=use_tv,
            t_start=t_start)


def tv_loss(x):
    batch_size, c, h, w = x.size()
    tv_h = torch.abs(x[:,:,1:,:] - x[:,:,:-1,:]).sum()
    tv_w = torch.abs(x[:,:,:,1:] - x[:,:,:,:-1]).sum()
    return (tv_h + tv_w) / (batch_size * c * h * w)

