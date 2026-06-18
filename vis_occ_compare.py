"""
Comparison visualization under occlusion (Pillar 4b — the headline deliverable).

For a chosen H36M test clip, applies the realistic occlusion generator and
renders, per frame, a 4-panel figure:
  [1] occluded 2D input  (occluded joints marked with a red X)
  [2] OUR 3D prediction  (occluded joints highlighted green)
  [3] original-L 3D prediction (collapses on hidden joints)
  [4] ground-truth 3D
Optionally overlays our visibility-head prediction. Frames are stitched into an
MP4 so you can see our occluded limbs staying anatomically stable while the
baseline jitters/collapses. `--clip auto` picks the clip with the most occluded
joints (the most dramatic example).

Usage (kinecmamba conda env):
  python vis_occ_compare.py \
    --config configs/pose3d/PoseMamba_occ_realistic_L_C2.yaml \
    --ours checkpoint/occ_realistic_C2_<ts>/best_both.bin \
    --baseline checkpoint/PoseMamba-L-h36m.pth.tr \
    --rate 0.5 --clip auto --out vis_out/occ_compare --topk-frames 60
"""
import os
import argparse
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
import imageio

from lib.utils.tools import get_config
from lib.utils.utils_data import flip_data
from lib.data.datareader_h36m import DataReaderH36M
from lib.data.dataset_motion_3d import MotionDataset3D
from lib.data.occlusion_mask import generate_realistic_occlusion
from torch.utils.data import DataLoader
from eval_occ import build_model, _pose_out

# H36M skeleton (same convention as vis.py:show3Dpose)
I = np.array([0, 0, 1, 4, 2, 5, 0, 7, 8, 8, 14, 15, 11, 12, 8, 9])
J = np.array([1, 4, 2, 5, 3, 6, 7, 8, 14, 11, 15, 16, 12, 13, 9, 10])
LR = np.array([0, 1, 0, 1, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0], dtype=bool)


def _draw3d(ax, vals, occ=None, title=''):
    ax.view_init(elev=15., azim=70)
    lcolor, rcolor = (0, 0, 1), (1, 0, 0)
    for i in range(len(I)):
        x, y, z = [np.array([vals[I[i], j], vals[J[i], j]]) for j in range(3)]
        # dashed if either endpoint is occluded
        dashed = occ is not None and (occ[I[i]] or occ[J[i]])
        ax.plot(x, y, z, lw=2, ls='--' if dashed else '-',
                color=lcolor if LR[i] else rcolor, alpha=0.6 if dashed else 1.0)
    if occ is not None:
        oc = occ.astype(bool)
        if oc.any():
            ax.scatter(vals[oc, 0], vals[oc, 1], vals[oc, 2], c='lime', s=40,
                       marker='o', edgecolors='k', depthshade=False, zorder=5)
    R, RZ = 0.72, 0.7
    xr, yr, zr = vals[0, 0], vals[0, 1], vals[0, 2]
    ax.set_xlim3d([-R + xr, R + xr]); ax.set_ylim3d([-R + yr, R + yr])
    ax.set_zlim3d([-RZ + zr, RZ + zr])
    for pane in (ax.xaxis, ax.yaxis, ax.zaxis):
        pane.set_pane_color((1, 1, 1, 0))
    ax.tick_params('x', labelbottom=False); ax.tick_params('y', labelleft=False)
    ax.tick_params('z', labelleft=False)
    ax.set_title(title, fontsize=11)


def _draw2d(ax, kp2d, occ, title=''):
    # kp2d in normalized screen coords; flip y for image-like orientation
    pts = kp2d.copy(); pts[:, 1] = -pts[:, 1]
    for i in range(len(I)):
        if occ[I[i]] or occ[J[i]]:
            continue  # bone to an occluded joint is "missing" in the input
        ax.plot([pts[I[i], 0], pts[J[i], 0]], [pts[I[i], 1], pts[J[i], 1]],
                color='royalblue' if LR[i] else 'crimson', lw=2)
    vis = ~occ.astype(bool)
    ax.scatter(pts[vis, 0], pts[vis, 1], c='g', s=20, zorder=5)
    if occ.any():
        ax.scatter(pts[occ.astype(bool), 0], pts[occ.astype(bool), 1],
                   c='red', s=70, marker='x', linewidths=2.5, zorder=6)
    ax.set_aspect('equal'); ax.axis('off'); ax.set_title(title, fontsize=11)


def _center(p):
    return p - p[:, 0:1, :]


@torch.no_grad()
def collect_clip(args, models, loader, target_idx, rate, seed):
    """Iterate to target_idx (per-batch seeding) and return that clip's tensors."""
    bs = args.batch_size
    for bidx, (batch_input, batch_gt) in enumerate(loader):
        if torch.cuda.is_available():
            batch_input = batch_input.cuda()
        if args.no_conf:
            batch_input = batch_input[:, :, :, :2]
        torch.manual_seed(seed + bidx); np.random.seed(seed + bidx)
        if rate > 0:
            occ_in, occ_mask = generate_realistic_occlusion(
                batch_input, occ_prob=rate, jitter_std=getattr(args, 'occ_jitter_std', 0.08))
        else:
            occ_in = batch_input
            occ_mask = torch.zeros(*batch_input.shape[:2], args.num_joints, device=batch_input.device)
        lo, hi = bidx * bs, bidx * bs + batch_input.shape[0]
        if not (lo <= target_idx < hi):
            continue
        k = target_idx - lo
        preds = {}
        flip_in = flip_data(occ_in) if args.flip else None
        for name, m in models.items():
            out = m(occ_in)
            p1 = _pose_out(out)
            if args.flip:
                pf = _pose_out(m(flip_in)); p1 = (p1 + flip_data(pf)) / 2
            preds[name] = p1[k].cpu().numpy()
        vis_logits = None
        out_ours = models['ours'](occ_in)
        if isinstance(out_ours, (tuple, list)) and len(out_ours) > 1:
            vis_logits = (out_ours[1].squeeze(-1)[k] > 0).cpu().numpy()
        return {
            'occ2d': occ_in[k].cpu().numpy(),       # [T,17,2]
            'occ_mask': occ_mask[k].cpu().numpy(),  # [T,17]
            'gt': batch_gt[k].cpu().numpy(),        # [T,17,3]
            'preds': preds, 'vis_pred': vis_logits,
        }
    raise IndexError(f'target_idx {target_idx} beyond dataset')


@torch.no_grad()
def pick_auto_clip(args, loader, rate, seed):
    """Clip (global index) with the most occluded joint-frames under the seed."""
    bs = args.batch_size
    best_idx, best_score = 0, -1
    for bidx, (batch_input, _) in enumerate(loader):
        if torch.cuda.is_available():
            batch_input = batch_input.cuda()
        if args.no_conf:
            batch_input = batch_input[:, :, :, :2]
        torch.manual_seed(seed + bidx); np.random.seed(seed + bidx)
        _, occ_mask = generate_realistic_occlusion(
            batch_input, occ_prob=max(rate, 0.01), jitter_std=getattr(args, 'occ_jitter_std', 0.08))
        scores = occ_mask.sum(dim=(1, 2)).cpu().numpy()  # per-clip occluded joint-frames
        for k, s in enumerate(scores):
            if s > best_score:
                best_score, best_idx = s, bidx * bs + k
    print(f'[auto] clip {best_idx}  (occluded joint-frames={best_score:.0f})')
    return best_idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--ours', required=True)
    ap.add_argument('--baseline', default=None)
    ap.add_argument('--clip', default='auto', help="global clip index or 'auto'")
    ap.add_argument('--rate', type=float, default=0.5)
    ap.add_argument('--seed', type=int, default=1234)
    ap.add_argument('--out', default='vis_out/occ_compare')
    ap.add_argument('--topk-frames', type=int, default=60, help='render the N most-occluded frames')
    ap.add_argument('--fps', type=int, default=10)
    opts = ap.parse_args()
    args = get_config(opts.config)
    os.makedirs(opts.out, exist_ok=True)

    test_dataset = MotionDataset3D(args, args.subset_list, 'test')
    loader = DataLoader(test_dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=8, pin_memory=True)

    models = {'ours': build_model(args, opts.ours, use_vis_head=getattr(args, 'use_vis_head', False))}
    if opts.baseline:
        models['baseline'] = build_model(args, opts.baseline, use_vis_head=False)

    target = pick_auto_clip(args, loader, opts.rate, opts.seed) if opts.clip == 'auto' else int(opts.clip)
    clip = collect_clip(args, models, loader, target, opts.rate, opts.seed)

    gt = _center(clip['gt'])
    preds = {n: _center(p) for n, p in clip['preds'].items()}
    occ_mask = clip['occ_mask']  # [T,17]
    T = gt.shape[0]

    # choose the most-occluded frames
    occ_per_frame = occ_mask.sum(axis=1)
    order = np.argsort(-occ_per_frame)[:min(opts.topk_frames, T)]
    frames = sorted(order.tolist())

    n_panels = 2 + len(preds)  # 2D + each model + GT folded in below
    png_paths = []
    for fi, t in enumerate(frames):
        occ_t = occ_mask[t]
        ncol = 2 + len(preds)
        fig = plt.figure(figsize=(4.2 * ncol, 4.4))
        c = 1
        ax2d = fig.add_subplot(1, ncol, c); c += 1
        _draw2d(ax2d, clip['occ2d'][t], occ_t,
                title=f'occluded 2D  ({int(occ_t.sum())}/17 occ)')
        # ours
        e_ours = np.sqrt(((preds['ours'][t] - gt[t]) ** 2).sum(-1)).mean()
        ax = fig.add_subplot(1, ncol, c, projection='3d'); c += 1
        _draw3d(ax, preds['ours'][t], occ_t, title=f'ours  (MPJPE {e_ours:.3f})')
        if 'baseline' in preds:
            e_b = np.sqrt(((preds['baseline'][t] - gt[t]) ** 2).sum(-1)).mean()
            axb = fig.add_subplot(1, ncol, c, projection='3d'); c += 1
            _draw3d(axb, preds['baseline'][t], occ_t, title=f'original-L  (MPJPE {e_b:.3f})')
        axg = fig.add_subplot(1, ncol, c, projection='3d')
        _draw3d(axg, gt[t], occ_t, title='ground truth')
        fig.suptitle(f'clip {target}  frame {t}', fontsize=10)
        fig.tight_layout()
        p = os.path.join(opts.out, f'frame_{fi:04d}.png')
        fig.savefig(p, dpi=90, bbox_inches='tight'); plt.close(fig)
        png_paths.append(p)
    # stitch video
    vid = os.path.join(opts.out, f'clip{target}_rate{opts.rate}.mp4')
    with imageio.get_writer(vid, fps=opts.fps) as w:
        for p in png_paths:
            w.append_data(imageio.imread(p))
    print(f'[done] {len(png_paths)} frames -> {opts.out}')
    print(f'[done] video -> {vid}')


if __name__ == '__main__':
    main()
