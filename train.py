import os
import numpy as np
import argparse
import errno
import math
import pickle
import datetime
import tensorboardX
try:
    import wandb
    _WANDB_OK = True
except ImportError:
    _WANDB_OK = False
import torch.distributed
from tqdm import tqdm
import time
import copy
import random
import prettytable
import yaml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')

from lib.utils.tools import *
from lib.utils.learning import *
from lib.utils.utils_data import flip_data
from lib.data.dataset_motion_2d import PoseTrackDataset2D, InstaVDataset2D
from lib.data.dataset_motion_3d import MotionDataset3D
from lib.data.augmentation import Augmenter2D
from lib.data.datareader_h36m import DataReaderH36M  
from lib.model.loss import *
import logger
from logger import colorlogger
from lib.data.occlusion_mask import generate_occlusion_mask, generate_realistic_occlusion
from lib.model.loss import loss_mpjpe_occ, masked_mpjpe, loss_mpjpe_visibility_weighted, anatomy_metrics


def _pose_out(o):
    """Unwrap (pose, vis_logits) tuple from models with a visibility head."""
    return o[0] if isinstance(o, (tuple, list)) else o


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/pretrain.yaml", help="Path to the config file.")
    parser.add_argument('-c', '--checkpoint', default='checkpoint', type=str, metavar='PATH', help='checkpoint directory')
    parser.add_argument('-p', '--pretrained', default='checkpoint', type=str, metavar='PATH', help='pretrained checkpoint directory')
    parser.add_argument('-r', '--resume', default='', type=str, metavar='FILENAME', help='checkpoint to resume (file name)')
    parser.add_argument('-e', '--evaluate', default='', type=str, metavar='FILENAME', help='checkpoint to evaluate (file name)')
    parser.add_argument('-ms', '--selection', default='latest_epoch.bin', type=str, metavar='FILENAME', help='checkpoint to finetune (file name)')
    parser.add_argument('-sd', '--seed', default=0, type=int, help='random seed')
    opts = parser.parse_args()
    return opts

def set_random_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def save_checkpoint(chk_path, epoch, lr, optimizer, model_pos, min_loss):
    log.info(f'Saving checkpoint to {chk_path}')
    torch.save({
        'epoch': epoch + 1,
        'lr': lr,
        'optimizer': optimizer.state_dict(),
        'model_pos': model_pos.state_dict(),
        'min_loss' : min_loss
    }, chk_path)
    
def evaluate(args, model_pos, test_loader, datareader):
    log.info('INFO: Testing')
    results_all = []
    model_pos.eval()            
    with torch.no_grad():
        for batch_input, batch_gt in tqdm(test_loader):
            N, T = batch_gt.shape[:2]
            if torch.cuda.is_available():
                batch_input = batch_input.cuda()
            if args.no_conf:
                batch_input = batch_input[:, :, :, :2]
            if not args.no_conf and getattr(args, 'eval_conf_override', None) is not None:
                batch_input = batch_input.clone()
                batch_input[..., 2] = float(args.eval_conf_override)
            if args.flip:
                batch_input_flip = flip_data(batch_input)
                predicted_3d_pos_1 = _pose_out(model_pos(batch_input))
                predicted_3d_pos_flip = _pose_out(model_pos(batch_input_flip))
                predicted_3d_pos_2 = flip_data(predicted_3d_pos_flip)                   # Flip back
                predicted_3d_pos = (predicted_3d_pos_1+predicted_3d_pos_2) / 2
            else:
                predicted_3d_pos = _pose_out(model_pos(batch_input))
            if args.rootrel:
                predicted_3d_pos[:,:,0,:] = 0     # [N,T,17,3]
            else:
                batch_gt[:,0,0,2] = 0

            if args.gt_2d:
                predicted_3d_pos[...,:2] = batch_input[...,:2]
            results_all.append(predicted_3d_pos.cpu().numpy())
    log.info(len(results_all))
    results_all = np.concatenate(results_all)
    results_all = datareader.denormalize(results_all)# [n_clips, -1, 17, 3]
    log.info(results_all.shape)
    _, split_id_test = datareader.get_split_id()
    actions = np.array(datareader.dt_dataset['test']['action'])
    factors = np.array(datareader.dt_dataset['test']['2.5d_factor'])
    gts = np.array(datareader.dt_dataset['test']['joints_2.5d_image'])
    sources = np.array(datareader.dt_dataset['test']['source'])

    num_test_frames = len(actions)
    log.info(f"num_test_frames:{num_test_frames}")
    frames = np.array(range(num_test_frames))

    log.info(len(split_id_test))
    action_clips = actions[split_id_test]
    factor_clips = factors[split_id_test]
    source_clips = sources[split_id_test]
    frame_clips = frames[split_id_test]
    gt_clips = gts[split_id_test]
    assert len(results_all)==len(action_clips)
    
    e1_all = np.zeros(num_test_frames)
    e2_all = np.zeros(num_test_frames)
    oc = np.zeros(num_test_frames)
    results = {}
    results_procrustes = {}
    action_names = sorted(set(datareader.dt_dataset['test']['action']))

    for action in action_names:
        results[action] = []
        results_procrustes[action] = []
    block_list = ['s_09_act_05_subact_02',
                  's_09_act_10_subact_02',
                  's_09_act_13_subact_01']
    anat_accum = {'bone_len_err': [], 'symmetry_err': [], 'temporal_std': []}
    for idx in range(len(action_clips)):
        source = source_clips[idx][0][:-6]
        if source in block_list:
            continue
        frame_list = frame_clips[idx]
        action = action_clips[idx][0]
        factor = factor_clips[idx][:,None,None]
        gt = gt_clips[idx]
        pred = results_all[idx]
        pred *= factor

        # Root-relative Errors
        pred = pred - pred[:,0:1,:]
        gt = gt - gt[:,0:1,:]
        err1 = mpjpe(pred, gt)
        err2 = p_mpjpe(pred, gt)
        e1_all[frame_list] += err1
        e2_all[frame_list] += err2
        oc[frame_list] += 1
        # Anatomy metrics (report-only) on this clip's denormalised poses.
        am = anatomy_metrics(pred, gt)
        for _k in anat_accum:
            anat_accum[_k].append(am[_k])
    for idx in range(num_test_frames):
        if e1_all[idx] > 0:
            err1 = e1_all[idx] / oc[idx]
            err2 = e2_all[idx] / oc[idx]
            action = actions[idx]
            results[action].append(err1)
            results_procrustes[action].append(err2)
    final_result = []
    final_result_procrustes = []
    summary_table = prettytable.PrettyTable()
    summary_table.field_names = ['test_name'] + action_names
    for action in action_names:
        # Handle nan gracefully during table creation
        r_mean = np.mean(results[action]) if len(results[action]) > 0 else np.nan
        rp_mean = np.mean(results_procrustes[action]) if len(results_procrustes[action]) > 0 else np.nan
        final_result.append(r_mean)
        final_result_procrustes.append(rp_mean)
        
    summary_table.add_row(['P1'] + final_result)
    summary_table.add_row(['P2'] + final_result_procrustes)
    log.info(summary_table)
    e1 = np.nanmean(np.array(final_result))
    e2 = np.nanmean(np.array(final_result_procrustes))
    log.info(f'Protocol #1 Error (MPJPE):{e1}mm')
    log.info(f'Protocol #2 Error (P-MPJPE):{e2}mm')
    if len(anat_accum['bone_len_err']) > 0:
        log.info('Anatomy (mm): bone_len_err=%.3f  symmetry_err=%.3f  temporal_std=%.3f' % (
            float(np.mean(anat_accum['bone_len_err'])),
            float(np.mean(anat_accum['symmetry_err'])),
            float(np.mean(anat_accum['temporal_std']))))
    log.info('----------')
    return e1, e2, results_all
        
def train_epoch_occ(args, model_pos, train_loader, losses, optimizer, has_3d, has_gt, scaler=None):
    """Training epoch with occlusion-aware loss."""
    model_pos.train()
    accum_steps = max(1, int(getattr(args, 'accum_steps', 1)))
    num_batches = len(train_loader)
    optimizer.zero_grad()
    for idx, (batch_input, batch_gt) in tqdm(enumerate(train_loader), total=num_batches):
        batch_size = len(batch_input)
        if torch.cuda.is_available():
            batch_input = batch_input.cuda()
            batch_gt = batch_gt.cuda()
 
        with torch.no_grad():
            if args.no_conf:
                batch_input = batch_input[:, :, :, :2]
            if not has_3d:
                conf = copy.deepcopy(batch_input[:, :, :, 2:])
            if args.rootrel:
                batch_gt = batch_gt - batch_gt[:, :, 0:1, :]
            else:
                batch_gt[:, :, :, 2] = batch_gt[:, :, :, 2] - batch_gt[:, 0:1, 0:1, 2]
 
            # ── Occlusion augmentation ──────────────────────────
            occ_mask = None
            clean_input = None
            if has_3d and getattr(args, 'occ_mode', '') == 'realistic':
                batch_input, occ_mask = generate_realistic_occlusion(
                    batch_input,
                    occ_prob=getattr(args, 'occ_prob', 0.5),
                    jitter_std=getattr(args, 'occ_jitter_std', 0.08),
                )
            elif has_3d and getattr(args, 'use_occ_loss', False):
                batch_input, occ_mask = generate_occlusion_mask(
                    batch_input,
                    mode=getattr(args, 'occ_mode', 'random_joints'),
                    occ_prob=getattr(args, 'occ_prob', 0.3),
                    max_joints=getattr(args, 'occ_max_joints', 5),
                    temporal_consistent=getattr(args, 'occ_temporal_consistent', True),
                )
            # ── Existing augmentation ───────────────────────────
            elif args.mask or args.noise:
                batch_input = args.aug.augment2D(
                    batch_input, noise=(args.noise and has_gt), mask=args.mask
                )
 
        # Forward pass with AMP
        vis_logits = None
        with torch.cuda.amp.autocast():
            out = model_pos(batch_input)                # (N,T,17,3) or (pose, vis_logits)
            if isinstance(out, (tuple, list)):
                predicted_3d_pos, vis_logits = out
            else:
                predicted_3d_pos = out

        # FIX: Explicitly cast back to float32 BEFORE loss calculations!
        # Computing squares/sqrt (like in MPJPE) in float16 easily overflows and causes NaNs.
        predicted_3d_pos = predicted_3d_pos.float()
        batch_gt = batch_gt.float()
        if vis_logits is not None:
            vis_logits = vis_logits.float()

        if has_3d:
            loss_3d_pos    = loss_mpjpe(predicted_3d_pos, batch_gt)
            loss_3d_scale  = n_mpjpe(predicted_3d_pos, batch_gt)
            loss_3d_velocity = loss_velocity(predicted_3d_pos, batch_gt)
            loss_lv        = loss_limb_var(predicted_3d_pos)
            loss_lg        = loss_limb_gt(predicted_3d_pos, batch_gt)
            loss_a         = loss_angle(predicted_3d_pos, batch_gt)
            loss_av        = loss_angle_velocity(predicted_3d_pos, batch_gt)
 
            w_mpjpe = torch.tensor([1, 1, 2.5, 2.5, 1, 2.5, 2.5, 1,
                                    1, 1, 1.5, 1.5, 4, 4, 1.5, 4, 4], dtype=torch.float32).cuda()
            loss_3d_w = weighted_mpjpe(predicted_3d_pos, batch_gt, w_mpjpe)
 
            dif_seq = predicted_3d_pos[:, 1:, :, :] - predicted_3d_pos[:, :-1, :, :]
            weights_joints = torch.ones_like(dif_seq, dtype=torch.float32).cuda()
            weights_joints = torch.mul(
                weights_joints.permute(0, 1, 3, 2), w_mpjpe
            ).permute(0, 1, 3, 2)
            loss_diff = torch.mean(torch.multiply(weights_joints, torch.square(dif_seq)))
 
            loss_total = (args.lambda_3d        * loss_3d_pos      +
                          args.lambda_scale      * loss_3d_scale    +
                          args.lambda_3d_velocity* loss_3d_velocity +
                          args.lambda_lv         * loss_lv          +
                          args.lambda_lg         * loss_lg          +
                          args.lambda_a          * loss_a           +
                          args.lambda_av         * loss_av          +
                          args.lambda_3dw        * loss_3d_w        +
                          args.lambda_diff       * loss_diff)

            # ── Bone-length losses ──────────────────────────────
            lam_b_gt   = getattr(args, 'lambda_bone_gt',       0.0)
            lam_b_dir  = getattr(args, 'lambda_bone_dir',      0.0)
            lam_b_tmp  = getattr(args, 'lambda_bone_temporal', 0.0)
            lam_b_sym  = getattr(args, 'lambda_bone_sym',      0.0)
            _zero = torch.tensor(0.0, device=predicted_3d_pos.device, dtype=predicted_3d_pos.dtype)
            loss_b_gt  = loss_bone_length_gt(predicted_3d_pos, batch_gt)      if lam_b_gt  > 0 else _zero
            loss_b_dir = loss_bone_direction(predicted_3d_pos, batch_gt)     if lam_b_dir > 0 else _zero
            loss_b_tmp = loss_bone_length_temporal(predicted_3d_pos)         if lam_b_tmp > 0 else _zero
            loss_b_sym = loss_bone_symmetry(predicted_3d_pos)                if lam_b_sym > 0 else _zero
            loss_total = loss_total + (lam_b_gt  * loss_b_gt
                                     + lam_b_dir * loss_b_dir
                                     + lam_b_tmp * loss_b_tmp
                                     + lam_b_sym * loss_b_sym)
            losses['bone_gt'].update(loss_b_gt.item(),  batch_size)
            losses['bone_dir'].update(loss_b_dir.item(), batch_size)
            losses['bone_temporal'].update(loss_b_tmp.item(), batch_size)
            losses['bone_sym'].update(loss_b_sym.item(), batch_size)

            if occ_mask is not None:
                occ_mask = occ_mask.float()

            # ── Visibility head (auxiliary, BCE vs 1 - occ_mask) ─
            if vis_logits is not None and occ_mask is not None:
                vis_target = (1.0 - occ_mask)                       # 1 = visible
                loss_vis_bce = F.binary_cross_entropy_with_logits(
                    vis_logits.squeeze(-1), vis_target)
                loss_total = loss_total + getattr(args, 'lambda_vis', 0.1) * loss_vis_bce
                losses['vis'].update(loss_vis_bce.item(), batch_size)
                with torch.no_grad():
                    vis_pred = (vis_logits.squeeze(-1) > 0.0)
                    vis_acc = (vis_pred == vis_target.bool()).float().mean()
                losses['vis_acc'].update(vis_acc.item(), batch_size)

            # ── Occluded-joint emphasis (visibility-weighted pose loss) ─
            occ_w = getattr(args, 'occ_weight_lambda', 0.0)
            if occ_w > 0 and occ_mask is not None:
                loss_occ_emph = masked_mpjpe(predicted_3d_pos, batch_gt, occ_mask)
                loss_total = loss_total + occ_w * loss_occ_emph
                losses['occ_emph'].update(loss_occ_emph.item(), batch_size)

            # ── Occlusion-aware loss (legacy binary, optional) ──
            if getattr(args, 'use_occ_loss', False) and occ_mask is not None:
                lambda_occ = getattr(args, 'lambda_occ', 2.0)
                # Ensure mask is also float32
                occ_mask = occ_mask.float() 
                loss_occ_total, loss_vis, loss_occ_joints = loss_mpjpe_occ(
                    predicted_3d_pos, batch_gt, occ_mask, lambda_occ=lambda_occ
                )
                loss_total = loss_total + getattr(args, 'lambda_occ_loss', 1.0) * loss_occ_total
 
                # Track separately
                losses['occ_vis'].update(loss_vis.item(), batch_size)
                losses['occ_joints'].update(loss_occ_joints.item(), batch_size)
                losses['occ_total'].update(loss_occ_total.item(), batch_size)
 
            losses['3d_pos'].update(loss_3d_pos.item(), batch_size)
            losses['3d_scale'].update(loss_3d_scale.item(), batch_size)
            losses['3d_velocity'].update(loss_3d_velocity.item(), batch_size)
            losses['lv'].update(loss_lv.item(), batch_size)
            losses['lg'].update(loss_lg.item(), batch_size)
            losses['angle'].update(loss_a.item(), batch_size)
            losses['angle_velocity'].update(loss_av.item(), batch_size)
            losses['total'].update(loss_total.item(), batch_size)
        else:
            loss_2d_proj = loss_2d_weighted(predicted_3d_pos, batch_gt, conf)
            loss_total = loss_2d_proj
            losses['2d_proj'].update(loss_2d_proj.item(), batch_size)
            losses['total'].update(loss_total.item(), batch_size)
 
        # Gradient accumulation: scale loss by 1/accum_steps, step only at cycle end.
        if not torch.isnan(loss_total) and not torch.isinf(loss_total):
            loss_for_backward = loss_total / accum_steps
            if scaler is not None:
                scaler.scale(loss_for_backward).backward()
            else:
                loss_for_backward.backward()
        else:
            log.info("Warning: NaN or Inf Loss detected in this batch. Skipping backward pass to prevent weight collapse.")

        is_cycle_end = ((idx + 1) % accum_steps == 0) or (idx + 1 == num_batches)
        if is_cycle_end:
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model_pos.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                torch.nn.utils.clip_grad_norm_(model_pos.parameters(), max_norm=1.0)
                optimizer.step()
            optimizer.zero_grad()


def get_beijing_timestamp():
    local_offset = time.localtime().tm_gmtoff   # 当前机器utc时间偏移量
    beijing_offset = int(8 * 60*60)
    offset = local_offset - beijing_offset
    timestamp = int(datetime.datetime.now().timestamp())
    beijing_timestamp = timestamp - offset

    return beijing_timestamp

def train_with_config(args, opts):

    opts.checkpoint = opts.checkpoint +'_'+ datetime.datetime.fromtimestamp(get_beijing_timestamp()).strftime('%Y_%m_%d_T_%H_%M_%S')
    global log
    log = colorlogger(opts.checkpoint, log_name='log.txt')
    log.info(args)
    with open(os.path.join(opts.checkpoint, 'config.yaml'), 'w') as f:
        yaml.dump(args, f, sort_keys=False)
    log.info(f"Number of GPUs found:{torch.cuda.device_count()}")
    try:
        os.makedirs(opts.checkpoint)
    except OSError as e:
        if e.errno != errno.EEXIST:
            raise RuntimeError('Unable to create checkpoint directory:', opts.checkpoint)
    train_writer = tensorboardX.SummaryWriter(os.path.join(opts.checkpoint, "logs"))

    use_wandb = bool(getattr(args, 'use_wandb', False)) and _WANDB_OK
    if use_wandb:
        wandb.init(
            project=getattr(args, 'wandb_project', 'kinecmamba'),
            entity=getattr(args, 'wandb_entity', None),
            name=os.path.basename(opts.checkpoint),
            config=dict(args),
            dir=opts.checkpoint,
            resume='allow',
            tags=getattr(args, 'wandb_tags', None),
        )
    elif getattr(args, 'use_wandb', False) and not _WANDB_OK:
        log.info('WARNING: use_wandb=True but the wandb package is not installed; skipping.')

    log.info('Loading dataset...')
    trainloader_params = {
          'batch_size': args.batch_size,
          'shuffle': True,
          'num_workers': 4,
          'pin_memory': True,
          'prefetch_factor': 2,
          'persistent_workers': True
    }
    
    testloader_params = {
          'batch_size': args.batch_size,
          'shuffle': False,
          'num_workers': 4,
          'pin_memory': True,
          'prefetch_factor': 2,
          'persistent_workers': True
    }

    train_dataset = MotionDataset3D(args, args.subset_list, 'train')
    test_dataset = MotionDataset3D(args, args.subset_list, 'test')
    train_loader_3d = DataLoader(train_dataset, **trainloader_params)
    test_loader = DataLoader(test_dataset, **testloader_params)
    
    if args.train_2d:
        posetrack = PoseTrackDataset2D()
        posetrack_loader_2d = DataLoader(posetrack, **trainloader_params)
        instav = InstaVDataset2D()
        instav_loader_2d = DataLoader(instav, **trainloader_params)
        
    datareader = DataReaderH36M(n_frames=args.clip_len, sample_stride=args.sample_stride, data_stride_train=args.data_stride, data_stride_test=args.clip_len, dt_root = args.data_root, dt_file=args.dt_file)
    min_loss = 100000
    # Thesis gate: track the epoch that improves BOTH P1 and P2 (best_both.bin).
    min_loss_both = 100000
    min_e2_both = 100000
    model_backbone = load_backbone(args)
    model_params = 0
    for parameter in model_backbone.parameters():
        model_params = model_params + parameter.numel()
    log.info(f'INFO: Trainable parameter count:{model_params}')

    if torch.cuda.is_available():
        model_backbone = nn.DataParallel(model_backbone)
        model_backbone = model_backbone.cuda()

    if use_wandb:
        wandb.watch(model_backbone, log='gradients', log_freq=200)

    if args.finetune:
        if opts.resume or opts.evaluate:
            chk_filename = opts.evaluate if opts.evaluate else opts.resume
            log.info(f'Loading checkpoint {chk_filename}')
            checkpoint = torch.load(chk_filename, map_location=lambda storage, loc: storage, weights_only=False)
            model_backbone.load_state_dict(checkpoint['model_pos'], strict=False)
            model_pos = model_backbone
        else:
            chk_filename = os.path.join(opts.pretrained, opts.selection)
            log.info(f'Loading checkpoint {chk_filename}')
            checkpoint = torch.load(chk_filename, map_location=lambda storage, loc: storage, weights_only=False)
            model_backbone.load_state_dict(checkpoint['model_pos'], strict=False)
            model_pos = model_backbone            
    else:
        chk_filename = os.path.join(opts.checkpoint, "latest_epoch.bin")
        if os.path.exists(chk_filename):
            opts.resume = chk_filename
        if opts.resume or opts.evaluate:
            chk_filename = opts.evaluate if opts.evaluate else opts.resume
            log.info(f'Loading checkpoint {chk_filename}')
            checkpoint = torch.load(chk_filename, map_location=lambda storage, loc: storage, weights_only=False)
            if args.backbone == 'MotionAGFormer':
                model_backbone.load_state_dict(checkpoint['model'], strict=True)
            else:
                model_backbone.load_state_dict(checkpoint['model_pos'], strict=False)
        model_pos = model_backbone
        
    if args.partial_train:
        model_pos = partial_train_layers(model_pos, args.partial_train)

    if not opts.evaluate:
        lr = args.learning_rate
        optimizer = optim.AdamW(filter(lambda p: p.requires_grad, model_pos.parameters()), lr=lr, weight_decay=args.weight_decay)
        scaler = torch.cuda.amp.GradScaler()
        lr_decay = args.lr_decay
        st = 0
        if args.train_2d:
            log.info(f'INFO: Training on {len(train_loader_3d)}(3D)+{len(instav_loader_2d) + len(posetrack_loader_2d)}(2D) batches')
        else:
            log.info(f'INFO: Training on {len(train_loader_3d)}(3D) batches')
        if opts.resume:
            st = checkpoint['epoch']
            if 'optimizer' in checkpoint and checkpoint['optimizer'] is not None:
                optimizer.load_state_dict(checkpoint['optimizer'])
            else:
                log.info('WARNING: this checkpoint does not contain an optimizer state. The optimizer will be reinitialized.')            
            lr = checkpoint['lr']
            if 'min_loss' in checkpoint and checkpoint['min_loss'] is not None:
                min_loss = checkpoint['min_loss']
                
        args.mask = (args.mask_ratio > 0 or args.mask_T_ratio > 0 or getattr(args, 'structured_mask', False))
        if args.mask or args.noise:
            args.aug = Augmenter2D(args)
        
        # Training
        for epoch in range(st, args.epochs):
            log.info(f'Training epoch {epoch}.')
            start_time = time.time()
            losses = {}
            losses['3d_pos'] = AverageMeter()
            losses['3d_scale'] = AverageMeter()
            losses['2d_proj'] = AverageMeter()
            losses['lg'] = AverageMeter()
            losses['lv'] = AverageMeter()
            losses['total'] = AverageMeter()
            losses['3d_velocity'] = AverageMeter()
            losses['angle'] = AverageMeter()
            losses['angle_velocity'] = AverageMeter()
            losses['occ_vis']    = AverageMeter()
            losses['occ_joints'] = AverageMeter()
            losses['occ_total']  = AverageMeter()
            losses['bone_gt']       = AverageMeter()
            losses['bone_dir']      = AverageMeter()
            losses['bone_temporal'] = AverageMeter()
            losses['bone_sym']      = AverageMeter()
            losses['vis']           = AverageMeter()
            losses['vis_acc']       = AverageMeter()
            losses['occ_emph']      = AverageMeter()
            N = 0
                        
            # Occlusion curriculum: linearly ramp random-mask intensity from 0 to target.
            if hasattr(args, 'aug'):
                warmup = getattr(args, 'mask_warmup_epochs', 60)
                progress = min(1.0, epoch / max(1, warmup))
                args.aug.mask_ratio   = progress * getattr(args, 'mask_ratio_target', 0.25)
                args.aug.mask_T_ratio = progress * getattr(args, 'mask_T_ratio_target', 0.10)

            # Realistic-occlusion curriculum: ramp occ_prob from 0 to its target.
            if getattr(args, 'occ_mode', '') == 'realistic':
                warmup = getattr(args, 'occ_warmup_epochs', 3)
                progress = min(1.0, epoch / max(1, warmup))
                args.occ_prob = progress * getattr(args, 'occ_prob_target', 0.5)
                log.info(f'Occlusion curriculum: occ_prob={args.occ_prob:.3f}')

            # Curriculum Learning
            if args.train_2d and (epoch >= args.pretrain_3d_curriculum):
                train_epoch_occ(args, model_pos, posetrack_loader_2d, losses, optimizer, has_3d=False, has_gt=True, scaler=scaler)
                train_epoch_occ(args, model_pos, instav_loader_2d, losses, optimizer, has_3d=False, has_gt=False, scaler=scaler)
            train_epoch_occ(args, model_pos, train_loader_3d, losses, optimizer, has_3d=True, has_gt=True, scaler=scaler)
            elapsed = (time.time() - start_time) / 60

            if args.no_eval:
                log.info('[%d] time %.2f lr %f 3d_train %f' % (
                    epoch + 1,
                    elapsed,
                    lr,
                   losses['3d_pos'].avg))
            else:
                e1, e2, results_all = evaluate(args, model_pos, test_loader, datareader)
                vis_str = ''
                if losses['vis'].count > 0:
                    vis_str = ' vis_bce %.4f vis_acc %.3f' % (losses['vis'].avg, losses['vis_acc'].avg)
                log.info('[%d] time %.2f lr %f 3d_train %f e1 %f e2 %f%s' % (
                    epoch + 1,
                    elapsed,
                    lr,
                    losses['3d_pos'].avg,
                    e1, e2, vis_str))
                log.info(f'Remaining training time: {datetime.timedelta(seconds=time.time() - start_time) * (args.epochs - epoch)}')
                
                # Safeguard against writing NaNs to Tensorboard
                if not math.isnan(e1): train_writer.add_scalar('Error P1', e1, epoch + 1)
                if not math.isnan(e2): train_writer.add_scalar('Error P2', e2, epoch + 1)
                if not math.isnan(losses['3d_pos'].avg): train_writer.add_scalar('loss_3d_pos', losses['3d_pos'].avg, epoch + 1)
                if not math.isnan(losses['2d_proj'].avg): train_writer.add_scalar('loss_2d_proj', losses['2d_proj'].avg, epoch + 1)
                if not math.isnan(losses['total'].avg): train_writer.add_scalar('loss_total', losses['total'].avg, epoch + 1)
                for _k in ('bone_gt', 'bone_dir', 'bone_temporal', 'bone_sym',
                           'occ_vis', 'occ_joints', 'occ_total', 'vis'):
                    _v = losses[_k].avg
                    if not math.isnan(_v):
                        train_writer.add_scalar(f'loss_{_k}', _v, epoch + 1)
                if losses['vis_acc'].count > 0:
                    train_writer.add_scalar('vis_accuracy', losses['vis_acc'].avg, epoch + 1)

                if use_wandb:
                    wandb_log = {'epoch': epoch + 1, 'lr': lr}
                    if not math.isnan(e1): wandb_log['P1_mm'] = e1
                    if not math.isnan(e2): wandb_log['P2_mm'] = e2
                    for _k in ('total', '3d_pos', '3d_scale', '3d_velocity',
                               'lv', 'lg', 'angle', 'angle_velocity', '2d_proj',
                               'bone_gt', 'bone_dir', 'bone_temporal', 'bone_sym',
                               'occ_vis', 'occ_joints', 'occ_total'):
                        _v = losses[_k].avg
                        if not math.isnan(_v):
                            wandb_log[f'loss/{_k}'] = _v
                    wandb.log(wandb_log, step=epoch + 1)

            # Decay learning rate exponentially
            lr *= lr_decay
            for param_group in optimizer.param_groups:
                param_group['lr'] *= lr_decay

            # Save checkpoints
            chk_path = os.path.join(opts.checkpoint, 'epoch_{}.bin'.format(epoch))
            chk_path_latest = os.path.join(opts.checkpoint, 'latest_epoch.bin')
            chk_path_best = os.path.join(opts.checkpoint, 'best_epoch.bin'.format(epoch))
            
            save_checkpoint(chk_path_latest, epoch, lr, optimizer, model_pos, min_loss)
            if (epoch + 1) % args.checkpoint_frequency == 0:
                save_checkpoint(chk_path, epoch, lr, optimizer, model_pos, min_loss)
            if not math.isnan(e1) and e1 < min_loss:
                min_loss = e1
                save_checkpoint(chk_path_best, epoch, lr, optimizer, model_pos, min_loss)
            # Best epoch improving BOTH P1 and P2 (the thesis gate metric).
            if (not math.isnan(e1)) and (not math.isnan(e2)) and (e1 < min_loss_both) and (e2 < min_e2_both):
                min_loss_both = e1
                min_e2_both = e2
                save_checkpoint(os.path.join(opts.checkpoint, 'best_both.bin'), epoch, lr, optimizer, model_pos, min_loss_both)
                log.info(f'New best-both checkpoint: P1={e1:.4f}mm P2={e2:.4f}mm (epoch {epoch+1})')

    if opts.evaluate:
        e1, e2, results_all = evaluate(args, model_pos, test_loader, datareader)

    if use_wandb:
        try:
            wandb.run.summary['best_P1_mm'] = float(min_loss)
        except Exception:
            pass
        wandb.finish()

if __name__ == "__main__":
    opts = parse_args()
    set_random_seed(opts.seed)
    args = get_config(opts.config)
    train_with_config(args, opts)
