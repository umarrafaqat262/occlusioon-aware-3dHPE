# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

Occlusion-aware extension of **PoseMamba-L** (AAAI 2025) for monocular 3D human pose estimation on Human3.6M. The goal is to beat original PoseMamba-L on **both** P1 (MPJPE) and P2 (PA-MPJPE).

- Paper: [arxiv 2408.03540](https://arxiv.org/abs/2408.03540)
- Base model: PoseMamba-L (depth=20, dim_feat=128, 6.7M params, input T=243 frames)
- Baseline to beat: original PoseMamba-L (`checkpoint/PoseMamba-L-h36m.pth.tr`) — P1=38.122mm, P2=32.517mm

## Environment

```bash
conda activate posemamba   # Python 3.8.5, PyTorch 1.13.1+cu117, CUDA 11.7
```

- **GPU**: A10G — OOMs at `batch_size > 4`; use `accum_steps` to scale effective batch
- **Dataset root**: `/opt/dlami/nvme/posemamba/datasets/motion3d/MB3D_f243s81/`
- **Pretrained original-L**: `checkpoint/PoseMamba-L-h36m.pth.tr`
- **Best checkpoint so far**: `checkpoint/checkpoint_2026_05_21_T_13_45_19/` — 38.09mm P1

## Training Commands

```bash
# From scratch
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/pose3d/PoseMamba_train_h36m_L.yaml \
  --checkpoint checkpoint/my_run

# Fine-tune from pretrained (--pretrained loads weights only, fresh optimizer)
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/pose3d/PoseMamba_occ_realistic_L_B.yaml \
  --pretrained checkpoint \
  --selection PoseMamba-L-h36m.pth.tr \
  --checkpoint checkpoint/occ_stage_B

# Resume (restores optimizer state too)
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/pose3d/PoseMamba_occ_realistic_L_B.yaml \
  --checkpoint checkpoint/occ_stage_B \
  --resume checkpoint/occ_stage_B_2026_05_21_T_13_45_19/epoch_4.bin

# Evaluate only
CUDA_VISIBLE_DEVICES=0 python train.py \
  --config configs/pose3d/PoseMamba_train_h36m_L.yaml \
  --evaluate checkpoint/occ_stage_B_<ts>/best_epoch.bin
```

> **Note**: `train_with_config` appends a Beijing-timestamp suffix to `--checkpoint`, so the actual directory becomes e.g. `checkpoint/occ_stage_B_2026_05_21_T_13_45_19/`. The config is also auto-saved there as `config.yaml`.

```bash
# Evaluate under occlusion: compare ours vs original-L at multiple rates
python eval_occ.py \
  --config configs/pose3d/PoseMamba_occ_realistic_L_C2.yaml \
  --ours checkpoint/occ_realistic_C2_<ts>/best_both.bin \
  --baseline checkpoint/PoseMamba-L-h36m.pth.tr \
  --rates 0,0.25,0.5
# Reports: overall P1/P2, occluded-joint MPJPE, visible-joint MPJPE, vis-head accuracy

# Generate side-by-side comparison video (occluded input / ours / baseline / GT)
python vis_occ_compare.py \
  --config configs/pose3d/PoseMamba_occ_realistic_L_C2.yaml \
  --ours checkpoint/occ_realistic_C2_<ts>/best_both.bin \
  --baseline checkpoint/PoseMamba-L-h36m.pth.tr \
  --rate 0.5 --clip auto --out vis_out/occ_compare

# Chain stages B → C → D automatically (run inside tmux)
tmux new-session -d -s chain 'bash run_stages.sh > run_logs/chain.out 2>&1'
```

## Config Stages (Occlusion Pipeline)

| Config | Stage | What it adds |
|--------|-------|-------------|
| `PoseMamba_train_h36m_L.yaml` | Baseline | Standard H36M training, no occ |
| `PoseMamba_occ_h36_L.yaml` | Legacy occ | Random-joint occlusion, binary upweighting |
| `PoseMamba_occ_realistic_L_B.yaml` | **Stage B** | Realistic occ patterns, curriculum ramp (0→0.5 prob over 3 epochs) |
| `PoseMamba_occ_realistic_L_C.yaml` | Stage C | Adds visibility head + occluded-joint MPJPE emphasis |
| `PoseMamba_occ_realistic_L_D.yaml` | Stage D | Adds privileged distillation from frozen original-L teacher |

Run in order B → C → D, each fine-tuning from the previous stage's `best_epoch.bin`.

## Model Architecture

**Forward pass** (`PoseMamba.forward`, `lib/model/PoseMamba.py`):
1. `STE_forward`: Embed `(b,f,n,c) → (b,f,n,D)` via `Spatial_patch_to_embedding`; detect occluded joints (conf<threshold or xy=0); replace those embeddings with the learnable `occlusion_token`; add `Spatial_pos_embed`; run through `STEblocks[0]`.
2. `TTE_forward`: Add `Temporal_pos_embed`; run through `TTEblocks[0]`.
3. `ST_forward`: Alternating `STEblocks[i]` → spatial norm → `TTEblocks[i]` → temporal norm for `i=1..depth-1`.
4. `head`: LayerNorm → Linear → `(b, f, n, 3)` 3D poses. Optionally also `visibility_head` → `(b, f, n, 1)` logits when `use_vis_head=True`.

- **Input**: `(N, T=243, 17, C)` — C=2 `(x,y)` or C=3 `(x,y,conf)` depending on `no_conf`
- **Output**: `(N, T, 17, 3)` or `(pose, vis_logits)` when `use_vis_head=True`
- **Occlusion token**: Learnable embedding replacing hidden representations of occluded joints before `STEblocks[0]`, giving the SSM blocks an explicit "missing" signal.
- **BiSTSSMBlock** (`lib/model/mambablocks.py`): A `BiSTSSM` SSM module (using `CrossScan_plus_poselimbs` / `CrossMerge_plus_poselimbs` scan pattern) + MLP, with residual connection.
- **Channel mode**: Original-L uses `no_conf: True` (2-channel). Mismatch with pretrained weights reinitializes the input layer — verify `no_conf` before fine-tuning.

## Loss Functions

All defined in `lib/model/loss.py`:

| Loss | Config key | Purpose |
|------|-----------|---------|
| `loss_mpjpe` | `lambda_3d` | Protocol #1 MPJPE |
| `loss_velocity` | `lambda_3d_velocity` | Temporal smoothness |
| `loss_bone_length_gt` | `lambda_bone_gt` | Bone length vs GT |
| `loss_bone_direction` | `lambda_bone_dir` | Bone direction (cosine) |
| `loss_bone_length_temporal` | `lambda_bone_temporal` | Per-bone temporal variance |
| `loss_bone_symmetry` | `lambda_bone_sym` | L/R anatomical symmetry |
| `masked_mpjpe` | `occ_weight_lambda` | MPJPE emphasis on occluded joints (Stage C+) |
| `loss_vis_bce` | `lambda_vis` | Visibility head BCE (Stage C+) |
| `masked_mpjpe` (distill) | `lambda_distill` | Teacher→student on occluded joints (Stage D) |

AMP is enabled in training (`autocast` + `GradScaler`). Predictions are cast back to float32 before MPJPE/sqrt computations to prevent float16 overflow/NaN. NaN/Inf batches are skipped without crashing.

## Realistic Occlusion (`lib/data/occlusion_mask.py`)

`generate_realistic_occlusion()` draws one pattern per sample:
- **30%**: Whole limb-chain dropout (1–2 chains, full clip)
- **30%**: Temporal window occlusion (1–3 joints over 30–80% of frames)
- **15%**: Single joint full-clip dropout
- **15%**: Random per-(frame, joint) dropout
- **10%**: Clean (no occlusion)

For 3-channel input: sets `conf→0` AND jitters `(x,y)` by N(0, σ).
For 2-channel input: zeros `(x,y)` coordinates.

## Metrics & Checkpointing

- **P1** = MPJPE (mm, Protocol #1) → saved as `best_epoch.bin`
- **P2** = PA-MPJPE (mm, Protocol #2, Procrustes-aligned) → `best_both.bin` saves only when BOTH P1 AND P2 improve vs prior best
- `latest_epoch.bin`: last epoch (resume point)
- `epoch_N.bin`: periodic (every `checkpoint_frequency` epochs)
- TensorBoard logs in `<checkpoint_dir>/logs/`; optionally WandB (set `use_wandb: true` in config).

## Hard Constraints

- **Never modify `timymamba/`** — external library, out of scope
- A result only counts if it beats original-L on **both** P1 and P2
- The A10G GPU is often busy with other runs — prefer CPU-only analysis; check GPU usage before launching

## Common Config Fields

| Field | Meaning |
|-------|---------|
| `finetune: True` | Load pretrained weights with `strict=False` (allows shape mismatch) |
| `accum_steps` | Gradient accumulation — effective batch = `batch_size × accum_steps` |
| `occ_prob_target` | Final occlusion probability after curriculum warmup |
| `occ_warmup_epochs` | Epochs to ramp `occ_prob` from 0 → target |
| `use_vis_head` | Enable auxiliary visibility prediction head |
| `use_distill` | Enable privileged distillation from frozen teacher |
| `teacher_checkpoint` | Path to frozen teacher checkpoint (Stage D) |
| `partial_train` | List of layer name substrings to train (rest frozen) |
| `no_conf` | 2-channel input if True, 3-channel (xy+conf) if False |
| `eval_conf_override` | Override all confidence values at eval time (e.g. `1.0` for full confidence) |
