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

