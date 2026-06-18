import numpy as np
import os
import random
import torch
import copy
import torch.nn as nn
from lib.utils.tools import read_pkl
from lib.utils.utils_data import flip_data, crop_scale_3d
    
class Augmenter2D(object):
    """
        Make 2D augmentations on the fly. PyTorch batch-processing GPU version.
    """
    def __init__(self, args):
        self.d2c_params = read_pkl(args.d2c_params_path)
        self.noise = torch.load(args.noise_path)
        self.mask_ratio = args.mask_ratio
        self.mask_T_ratio = args.mask_T_ratio
        self.num_Kframes = 27
        self.noise_std = 0.002

    def dis2conf(self, dis, a, b, m, s):
        f = a/(dis+a)+b*dis
        shift = torch.randn(*dis.shape)*s + m
        # if torch.cuda.is_available():
        shift = shift.to(dis.device)
        return f + shift
    
    def add_noise(self, motion_2d):
        a, b, m, s = self.d2c_params["a"], self.d2c_params["b"], self.d2c_params["m"], self.d2c_params["s"]
        if "uniform_range" in self.noise.keys():
            uniform_range = self.noise["uniform_range"]
        else:
            uniform_range = 0.06
        motion_2d = motion_2d[:,:,:,:2]
        batch_size = motion_2d.shape[0]
        num_frames = motion_2d.shape[1]
        num_joints = motion_2d.shape[2]
        mean = self.noise['mean'].float()
        std = self.noise['std'].float()
        weight = self.noise['weight'][:,None].float()
        sel = torch.rand((batch_size, self.num_Kframes, num_joints, 1))
        gaussian_sample = (torch.randn(batch_size, self.num_Kframes, num_joints, 2) * std + mean) 
        uniform_sample = (torch.rand((batch_size, self.num_Kframes, num_joints, 2))-0.5) * uniform_range
        noise_mean = 0
        delta_noise = torch.randn(num_frames, num_joints, 2) * self.noise_std + noise_mean
        # if torch.cuda.is_available():
        mean = mean.to(motion_2d.device)
        std = std.to(motion_2d.device)
        weight = weight.to(motion_2d.device)
        gaussian_sample = gaussian_sample.to(motion_2d.device)
        uniform_sample = uniform_sample.to(motion_2d.device)
        sel = sel.to(motion_2d.device)
        delta_noise = delta_noise.to(motion_2d.device)
            
        delta = gaussian_sample*(sel<weight) + uniform_sample*(sel>=weight)
        delta_expand = torch.nn.functional.interpolate(delta.unsqueeze(1), [num_frames, num_joints, 2], mode='trilinear', align_corners=True)[:,0]
        delta_final = delta_expand + delta_noise      
        motion_2d = motion_2d + delta_final 
        dx = delta_final[:,:,:,0]
        dy = delta_final[:,:,:,1]
        dis2 = dx*dx+dy*dy
        dis = torch.sqrt(dis2)
        conf = self.dis2conf(dis, a, b, m, s).clip(0,1).reshape([batch_size, num_frames, num_joints, -1])
        return torch.cat((motion_2d, conf), dim=3)
        
    # Joint groups for H36M 17-joint skeleton (matches loss.py:105-110 and utils_data.py:61-62).
    LIMB_CHAINS = {
        'r_leg':  [1, 2, 3],
        'l_leg':  [4, 5, 6],
        'r_arm':  [14, 15, 16],
        'l_arm':  [11, 12, 13],
        'head':   [9, 10],
        'spine':  [7, 8],
    }

    def add_mask(self, x):
        """x: (N, T, J, C). Per-sample structured occlusion augmentation.

        Each sample independently draws one of five occlusion patterns so the
        model sees a realistic distribution of missing-joint scenarios:
          35% — random per-(frame, joint) at the curriculum mask_ratio
          25% — whole limb-chain zeroed for the full clip (1-2 chains)
          20% — temporal: 1-3 joints zeroed across a contiguous frame window
          10% — single joint, full clip
          10% — clean (no occlusion)
        """
        N, T, J, C = x.shape
        device = x.device
        out = x.clone()
        rng = torch.rand(N, device=device)
        chain_keys = list(self.LIMB_CHAINS.keys())

        for i in range(N):
            r = rng[i].item()
            if r < 0.35:
                # Random per-(frame, joint) at curriculum rate.
                mask = (torch.rand(T, J, 1, device=device) > self.mask_ratio).float()
                mask_T = (torch.rand(T, 1, 1, device=device) > self.mask_T_ratio).float()
                out[i] = out[i] * mask * mask_T
            elif r < 0.60:
                # Whole limb-chain dropout for the full clip.
                n_chains = 2 if torch.rand(1).item() < 0.4 else 1
                picks = [chain_keys[k] for k in torch.randperm(len(chain_keys))[:n_chains].tolist()]
                for ch in picks:
                    out[i, :, self.LIMB_CHAINS[ch], :] = 0.0
            elif r < 0.80:
                # Temporal occlusion: 1-3 joints, contiguous 30-80% frame window.
                n_j = int(torch.randint(1, 4, (1,)).item())
                joints = torch.randperm(J)[:n_j].tolist()
                seg_len = int(T * (0.3 + 0.5 * torch.rand(1).item()))
                seg_start = int(torch.randint(0, max(1, T - seg_len), (1,)).item())
                out[i, seg_start:seg_start + seg_len, joints, :] = 0.0
            elif r < 0.90:
                # Single joint dropped for the full clip.
                j = int(torch.randint(0, J, (1,)).item())
                out[i, :, j, :] = 0.0
            # else: 10% clean — no occlusion applied.

        return out

    def augment2D(self, motion_2d, mask=False, noise=False):
        # noise must run first so that add_noise regenerates conf before
        # add_mask zeroes the occluded joints (including the conf channel).
        if noise:
            motion_2d = self.add_noise(motion_2d)
        if mask:
            motion_2d = self.add_mask(motion_2d)
        return motion_2d
    
class Augmenter3D(object):
    """
        Make 3D augmentations when dataloaders get items. NumPy single motion version.
    """
    def __init__(self, args):
        self.flip = args.flip
        if hasattr(args, "scale_range_pretrain"):
            self.scale_range_pretrain = args.scale_range_pretrain
        else:
            self.scale_range_pretrain = None
    
    def augment3D(self, motion_3d):
        if self.scale_range_pretrain:
            motion_3d = crop_scale_3d(motion_3d, self.scale_range_pretrain)
        if self.flip and random.random()>0.5:                       
            motion_3d = flip_data(motion_3d)
        return motion_3d
