"""
Occluded-input evaluation for KinecMamba (Pillar 4a of the occlusion plan).

Clean H36M P1/P2 does NOT measure occlusion handling. This script applies the
SAME realistic occlusion generator used in training to the H36M *test* set at
several rates and reports, for BOTH our model and the original-L baseline fed
IDENTICAL occluded inputs:
  - overall P1 (MPJPE) / P2 (PA-MPJPE)   [official per-frame reassembly]
  - occluded-joint MPJPE  (the headline robustness number, clip-level)
  - visible-joint MPJPE
  - our visibility-head accuracy
The gap (baseline - ours) on occluded joints, widening with the rate, is the
evidence of "proper occlusion handling".

Usage (run inside the kinecmamba conda env):
  python eval_occ.py \
    --config configs/pose3d/PoseMamba_occ_realistic_L_C2.yaml \
    --ours checkpoint/occ_realistic_C2_<ts>/best_both.bin \
    --baseline checkpoint/PoseMamba-L-h36m.pth.tr \
    --rates 0,0.25,0.5
Pass --ours only to evaluate a single model (baseline columns are skipped).
"""
import os
import copy
import argparse
import numpy as np
import torch
import torch.nn as nn
from tqdm import tqdm

from lib.utils.tools import get_config
from lib.utils.learning import load_backbone
from lib.utils.utils_data import flip_data
from lib.data.datareader_h36m import DataReaderH36M
from lib.data.dataset_motion_3d import MotionDataset3D
from lib.model.loss import mpjpe, p_mpjpe
from lib.data.occlusion_mask import generate_realistic_occlusion
from torch.utils.data import DataLoader

BLOCK_LIST = ['s_09_act_05_subact_02', 's_09_act_10_subact_02', 's_09_act_13_subact_01']


def _pose_out(o):
    return o[0] if isinstance(o, (tuple, list)) else o


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ours', required=True, help='our checkpoint (.bin with model_pos)')
    p.add_argument('--baseline', default=None, help='original-L checkpoint for the gap')
    p.add_argument('--rates', default='0,0.25,0.5', help='comma list of occlusion probs')
    p.add_argument('--seed', type=int, default=1234)
    return p.parse_args()


def build_model(args, ckpt_path, use_vis_head):
    a = copy.deepcopy(args)
    a.use_vis_head = use_vis_head
    m = load_backbone(a)
    if torch.cuda.is_available():
        m = nn.DataParallel(m).cuda()
    ck = torch.load(ckpt_path, map_location=lambda s, l: s, weights_only=False)
    sd = ck['model_pos'] if 'model_pos' in ck else ck
    missing, unexpected = m.load_state_dict(sd, strict=False)
    print(f'[load] {os.path.basename(ckpt_path)}: '
          f'{len(missing)} missing, {len(unexpected)} unexpected keys')
    m.eval()
    return m


@torch.no_grad()
def run_rate(args, models, test_loader, datareader, rate, seed):
    """Feed identical occluded input to every model; collect preds + occ masks."""
    torch.manual_seed(seed); np.random.seed(seed)
    preds = {name: [] for name in models}
    occ_all = []
    vis_correct, vis_total = 0, 0
    for batch_input, batch_gt in tqdm(test_loader, desc=f'rate={rate}'):
        if torch.cuda.is_available():
            batch_input = batch_input.cuda()
        if args.no_conf:
            batch_input = batch_input[:, :, :, :2]
        N, T = batch_input.shape[:2]
        if rate > 0:
            occ_input, occ_mask = generate_realistic_occlusion(
                batch_input, occ_prob=rate,
                jitter_std=getattr(args, 'occ_jitter_std', 0.08))
        else:
            occ_input = batch_input
            occ_mask = torch.zeros(N, T, args.num_joints, device=batch_input.device)
        occ_all.append(occ_mask.cpu().numpy())

        occ_input_flip = flip_data(occ_input) if args.flip else None
        for name, m in models.items():
            out = m(occ_input)
            pred1 = _pose_out(out)
            if args.flip:
                pred_f = _pose_out(m(occ_input_flip))
                pred = (pred1 + flip_data(pred_f)) / 2
            else:
                pred = pred1
            if args.rootrel:
                pred[:, :, 0, :] = 0
            preds[name].append(pred.cpu().numpy())
            # visibility-head accuracy (ours only, non-flip pass)
            if name == 'ours' and isinstance(out, (tuple, list)) and len(out) > 1 and rate > 0:
                vis_logits = out[1].squeeze(-1)
                vis_pred = (vis_logits > 0.0)
                vis_target = (1.0 - occ_mask).bool()
                vis_correct += (vis_pred == vis_target).float().sum().item()
                vis_total += vis_target.numel()
    preds = {n: datareader.denormalize(np.concatenate(v)) for n, v in preds.items()}
    occ_all = np.concatenate(occ_all)  # [n_clips, T, 17]
    vis_acc = (vis_correct / vis_total) if vis_total > 0 else float('nan')
    return preds, occ_all, vis_acc


def aggregate(results_all, occ_all, datareader):
    """Official per-frame P1/P2 + clip-level occluded/visible MPJPE."""
    _, split_id_test = datareader.get_split_id()
    actions = np.array(datareader.dt_dataset['test']['action'])
    factors = np.array(datareader.dt_dataset['test']['2.5d_factor'])
    gts = np.array(datareader.dt_dataset['test']['joints_2.5d_image'])
    sources = np.array(datareader.dt_dataset['test']['source'])
    num_test_frames = len(actions)
    frames = np.array(range(num_test_frames))
    action_clips = actions[split_id_test]
    factor_clips = factors[split_id_test]
    source_clips = sources[split_id_test]
    frame_clips = frames[split_id_test]
    gt_clips = gts[split_id_test]

    e1_all = np.zeros(num_test_frames); e2_all = np.zeros(num_test_frames)
    oc = np.zeros(num_test_frames)
    results, results_p = {}, {}
    for a in sorted(set(actions)):
        results[a] = []; results_p[a] = []
    # clip-level occluded/visible accumulators
    occ_sum = occ_cnt = vis_sum = vis_cnt = 0.0

    for idx in range(len(action_clips)):
        source = source_clips[idx][0][:-6]
        if source in BLOCK_LIST:
            continue
        frame_list = frame_clips[idx]
        action = action_clips[idx][0]
        factor = factor_clips[idx][:, None, None]
        gt = gt_clips[idx]
        pred = results_all[idx] * factor
        pred = pred - pred[:, 0:1, :]
        gt = gt - gt[:, 0:1, :]
        e1_all[frame_list] += mpjpe(pred, gt)
        e2_all[frame_list] += p_mpjpe(pred, gt)
        oc[frame_list] += 1
        # occluded vs visible joint MPJPE on this clip
        m = occ_all[idx]  # [T,17]
        dist = np.sqrt(((pred - gt) ** 2).sum(axis=-1) + 1e-8)  # [T,17]
        occ_sum += float((dist * m).sum()); occ_cnt += float(m.sum())
        vis_sum += float((dist * (1 - m)).sum()); vis_cnt += float((1 - m).sum())

    for idx in range(num_test_frames):
        if e1_all[idx] > 0:
            results[actions[idx]].append(e1_all[idx] / oc[idx])
            results_p[actions[idx]].append(e2_all[idx] / oc[idx])
    e1 = np.nanmean([np.mean(results[a]) if results[a] else np.nan for a in results])
    e2 = np.nanmean([np.mean(results_p[a]) if results_p[a] else np.nan for a in results_p])
    occ_mpjpe = occ_sum / occ_cnt if occ_cnt > 0 else float('nan')
    vis_mpjpe = vis_sum / vis_cnt if vis_cnt > 0 else float('nan')
    return e1, e2, occ_mpjpe, vis_mpjpe


def main():
    opts = parse_args()
    args = get_config(opts.config)
    rates = [float(x) for x in opts.rates.split(',')]

    test_dataset = MotionDataset3D(args, args.subset_list, 'test')
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                             num_workers=8, pin_memory=True)
    datareader = DataReaderH36M(n_frames=args.clip_len, sample_stride=args.sample_stride,
                                data_stride_train=args.data_stride, data_stride_test=args.clip_len,
                                dt_root=args.data_root, dt_file=args.dt_file)

    models = {'ours': build_model(args, opts.ours, use_vis_head=getattr(args, 'use_vis_head', False))}
    if opts.baseline:
        models['baseline'] = build_model(args, opts.baseline, use_vis_head=False)

    print('\n' + '=' * 78)
    print(f'{"rate":>6} {"model":>9} {"P1":>8} {"P2":>8} {"occ-MPJPE":>10} {"vis-MPJPE":>10} {"vis-acc":>8}')
    print('-' * 78)
    rows = []
    for rate in rates:
        preds, occ_all, vis_acc = run_rate(args, models, test_loader, datareader, rate, opts.seed)
        for name in models:
            e1, e2, occ_m, vis_m = aggregate(preds[name], occ_all, datareader)
            va = vis_acc if name == 'ours' else float('nan')
            rows.append((rate, name, e1, e2, occ_m, vis_m, va))
            print(f'{rate:>6} {name:>9} {e1:>8.3f} {e2:>8.3f} {occ_m:>10.3f} {vis_m:>10.3f} {va:>8.3f}')
        if len(models) > 1 and rate > 0:
            o = [r for r in rows if r[0] == rate and r[1] == 'ours'][0]
            b = [r for r in rows if r[0] == rate and r[1] == 'baseline'][0]
            print(f'{"":>6} {"gap":>9} {b[2]-o[2]:>+8.3f} {b[3]-o[3]:>+8.3f} '
                  f'{b[4]-o[4]:>+10.3f} {b[5]-o[5]:>+10.3f}  (baseline - ours)')
        print('-' * 78)
    print('=' * 78)


if __name__ == '__main__':
    main()
