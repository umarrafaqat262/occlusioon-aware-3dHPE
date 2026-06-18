# ---------------------------------------------------------------
# Occlusion Mask Generator
# Save as lib/data/occlusion_mask.py
# ---------------------------------------------------------------
import torch
import numpy as np
import random


# H3.6M joint names for reference
JOINT_NAMES = [
    'Hip',        # 0  - root
    'RHip',       # 1
    'RKnee',      # 2
    'RAnkle',     # 3
    'LHip',       # 4
    'LKnee',      # 5
    'LAnkle',     # 6
    'Spine',      # 7
    'Thorax',     # 8
    'Neck',       # 9
    'Head',       # 10
    'LShoulder',  # 11
    'LElbow',     # 12
    'LWrist',     # 13
    'RShoulder',  # 14
    'RElbow',     # 15
    'RWrist',     # 16
]

# Anatomically meaningful joint groups for structured occlusion
JOINT_GROUPS = {
    'lower_body' : [1, 2, 3, 4, 5, 6],        # both legs
    'upper_body' : [7, 8, 9, 10, 11, 14],      # spine, thorax, neck, head, shoulders
    'left_arm'   : [11, 12, 13],               # LShoulder, LElbow, LWrist
    'right_arm'  : [14, 15, 16],               # RShoulder, RElbow, RWrist
    'left_leg'   : [4, 5, 6],                  # LHip, LKnee, LAnkle
    'right_leg'  : [1, 2, 3],                  # RHip, RKnee, RAnkle
    'extremities': [3, 6, 13, 16],             # hands and feet
    'torso'      : [0, 7, 8],                  # Hip, Spine, Thorax
}


# Limb chains for structured (object-in-front) occlusion — H36M 17-joint.
# Mirrors Augmenter2D.LIMB_CHAINS in lib/data/augmentation.py:68-75.
LIMB_CHAINS = {
    'r_leg': [1, 2, 3],
    'l_leg': [4, 5, 6],
    'r_arm': [14, 15, 16],
    'l_arm': [11, 12, 13],
    'head':  [9, 10],
    'spine': [7, 8],
}


def generate_realistic_occlusion(batch_input, occ_prob=0.5, conf_signal=None,
                                  jitter_std=0.08, max_temporal_joints=3,
                                  random_ratio=0.15):
    """Realistic, temporally-varying, structured occlusion for a 2D pose batch.

    Replaces the unrealistic `generate_occlusion_mask` (which zeroes the SAME
    joints across all T frames to exactly (0,0)). Each sample independently
    draws one of several real-world-like patterns:
      30% — whole limb-chain dropout (object in front of an arm/leg, full clip)
      30% — temporal occlusion: 1..max_temporal_joints joints over a contiguous
            30-80% frame window (joint goes behind something, then reappears)
      15% — single joint dropped for the full clip
      15% — random per-(frame, joint) dropout at `random_ratio`
      10% — clean (no occlusion)

    Occlusion signalling is matched to the channel count:
      - 3-channel input (x, y, conf): set conf -> 0 AND jitter (x, y) by
        N(0, jitter_std) so the true position is NOT leaked (a real detector
        emits a displaced, low-confidence point for an occluded joint).
      - 2-channel input (x, y): zero (x, y) (structured/temporal "missing"
        detection) — conf channel is unavailable.

    Args:
        batch_input : (N, T, 17, C) tensor, C in {2, 3}
        occ_prob    : probability a sample receives ANY occlusion
        conf_signal : force conf-based signalling; None -> auto (C >= 3)
        jitter_std  : std of coordinate displacement for occluded joints (3-ch)
        max_temporal_joints : max joints in the temporal-window pattern
        random_ratio: per-(frame, joint) drop rate in the random pattern

    Returns:
        masked_input : (N, T, 17, C) — occluded entries corrupted
        occ_mask     : (N, T, 17)    — 1 = occluded, 0 = visible
    """
    N, T, J, C = batch_input.shape
    device = batch_input.device
    if conf_signal is None:
        conf_signal = (C >= 3)

    occ_mask = torch.zeros(N, T, J, device=device)
    chain_keys = list(LIMB_CHAINS.keys())

    for i in range(N):
        if random.random() > occ_prob:
            continue  # clean sample (also covers the nominal "10% clean")
        r = random.random()
        if r < 0.30:
            # Whole limb-chain dropout for the full clip (1-2 chains).
            n_chains = 2 if random.random() < 0.4 else 1
            for ch in random.sample(chain_keys, n_chains):
                occ_mask[i, :, LIMB_CHAINS[ch]] = 1.0
        elif r < 0.60:
            # Temporal occlusion: a few joints over a contiguous window.
            n_j = random.randint(1, max_temporal_joints)
            joints = random.sample(range(1, J), n_j)  # never the root
            seg_len = max(1, int(T * (0.3 + 0.5 * random.random())))
            seg_start = random.randint(0, max(0, T - seg_len))
            occ_mask[i, seg_start:seg_start + seg_len, joints] = 1.0
        elif r < 0.75:
            # Single joint dropped for the full clip.
            j = random.randint(1, J - 1)
            occ_mask[i, :, j] = 1.0
        elif r < 0.90:
            # Random per-(frame, joint) dropout (never the root).
            rnd = (torch.rand(T, J, device=device) < random_ratio).float()
            rnd[:, 0] = 0.0
            occ_mask[i] = rnd
        # else: 10% clean — leave occ_mask[i] all zeros.

    masked_input = batch_input.clone()
    m = occ_mask.unsqueeze(-1)  # (N, T, J, 1)
    if conf_signal and C >= 3:
        if jitter_std > 0:
            noise = torch.randn(N, T, J, 2, device=device) * jitter_std
            masked_input[..., :2] = masked_input[..., :2] + m * noise
        masked_input[..., 2] = masked_input[..., 2] * (1.0 - occ_mask)  # conf -> 0
    else:
        masked_input[..., :2] = masked_input[..., :2] * (1.0 - m)  # zero (x, y)

    return masked_input, occ_mask


def generate_occlusion_mask(batch_input, mode='random_joints', occ_prob=0.3,
                             max_joints=5, group=None, temporal_consistent=True):
    """
    Generate a binary occlusion mask for a batch of 2D pose sequences.
    Also applies the mask to batch_input by zeroing out occluded joints.

    Args:
        batch_input       : (N, T, 17, 3) tensor — 2D keypoints (x, y, conf)
        mode              : occlusion strategy:
                            'random_joints'   — randomly pick K joints per sample
                            'random_group'    — occlude an entire anatomical group
                            'fixed_group'     — occlude a specific group (set group=)
                            'lower_body'      — always occlude lower body
                            'random_frames'   — randomly occlude all joints in some frames
        occ_prob          : probability of applying occlusion to a sample (default 0.3)
        max_joints        : max joints to occlude in random_joints mode (default 5)
        group             : which group to use in fixed_group mode
        temporal_consistent: if True, same joints occluded across all T frames
                             if False, occlusion varies per frame

    Returns:
        masked_input : (N, T, 17, 3) — input with occluded joints zeroed
        occ_mask     : (N, T, 17)   — binary mask, 1 = occluded
    """
    N, T, J, D = batch_input.shape
    device = batch_input.device

    occ_mask = torch.zeros(N, T, J, device=device)
    masked_input = batch_input.clone()

    for i in range(N):
        # Apply occlusion with probability occ_prob
        if random.random() > occ_prob:
            continue  # no occlusion for this sample

        if mode == 'random_joints':
            # Randomly select K joints to occlude (never occlude root joint 0)
            n_occ = random.randint(1, max_joints)
            joints_to_occ = random.sample(range(1, J), min(n_occ, J - 1))

        elif mode == 'random_group':
            # Pick a random anatomical group
            group_name = random.choice(list(JOINT_GROUPS.keys()))
            joints_to_occ = JOINT_GROUPS[group_name]

        elif mode == 'fixed_group':
            assert group is not None, "Must specify group= for fixed_group mode"
            joints_to_occ = JOINT_GROUPS[group]

        elif mode == 'lower_body':
            joints_to_occ = JOINT_GROUPS['lower_body']

        elif mode == 'random_frames':
            # Randomly occlude all joints in some frames
            n_frames = random.randint(1, T // 3)
            frame_ids = random.sample(range(T), n_frames)
            occ_mask[i, frame_ids, :] = 1.0
            masked_input[i, frame_ids, :, :] = 0.0
            continue  # skip joint-level logic below
        else:
            raise ValueError(f"Unknown occlusion mode: {mode}")

        if temporal_consistent:
            # Same joints occluded across all frames
            occ_mask[i, :, joints_to_occ] = 1.0
            masked_input[i, :, joints_to_occ, :] = 0.0
        else:
            # Each frame independently decides which joints to occlude
            for t in range(T):
                if random.random() < 0.5:  # 50% chance per frame
                    occ_mask[i, t, joints_to_occ] = 1.0
                    masked_input[i, t, joints_to_occ, :] = 0.0

    return masked_input, occ_mask
