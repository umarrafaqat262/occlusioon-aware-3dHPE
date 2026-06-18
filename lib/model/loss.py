import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F

# Numpy-based errors

def mpjpe(predicted, target):
    """
    Mean per-joint position error (i.e. mean Euclidean distance),
    often referred to as "Protocol #1" in many papers.
    """
    assert predicted.shape == target.shape
    return np.mean(np.linalg.norm(predicted - target, axis=len(target.shape)-1), axis=1)

def p_mpjpe(predicted, target):
    """
    Pose error: MPJPE after rigid alignment (scale, rotation, and translation),
    often referred to as "Protocol #2" in many papers.
    """
    assert predicted.shape == target.shape
    
    muX = np.mean(target, axis=1, keepdims=True)
    muY = np.mean(predicted, axis=1, keepdims=True)
    
    X0 = target - muX
    Y0 = predicted - muY

    normX = np.sqrt(np.sum(X0**2, axis=(1, 2), keepdims=True))
    normY = np.sqrt(np.sum(Y0**2, axis=(1, 2), keepdims=True))
    
    X0 /= normX
    Y0 /= normY

    H = np.matmul(X0.transpose(0, 2, 1), Y0)
    try:
        U, s, Vt = np.linalg.svd(H)
    except np.linalg.LinAlgError:
        return np.mean(np.linalg.norm(predicted - target, axis=len(target.shape)-1), axis=1)
        
    V = Vt.transpose(0, 2, 1)
    R = np.matmul(V, U.transpose(0, 2, 1))
    
    # Avoid reflection
    sign_detR = np.sign(np.expand_dims(np.linalg.det(R), axis=1))
    V[:, :, -1] *= sign_detR
    s[:, -1] *= sign_detR.flatten()
    R = np.matmul(V, U.transpose(0, 2, 1))
    
    tr = np.expand_dims(np.sum(s, axis=1, keepdims=True), axis=2)
    a = tr * normX / normY
    t = muX - a * np.matmul(muY, R)
    predicted_aligned = a * np.matmul(predicted, R) + t
    
    return np.mean(np.linalg.norm(predicted_aligned - target, axis=len(target.shape)-1), axis=1)

def n_mpjpe(predicted, target):
    """
    Normalized MPJPE (scale only), adapted from PyTorch implementations
    """
    assert predicted.shape == target.shape
    norm_predicted = torch.mean(torch.sum(predicted**2, dim=3, keepdim=True), dim=2, keepdim=True)
    norm_target = torch.mean(torch.sum(target*predicted, dim=3, keepdim=True), dim=2, keepdim=True)
    scale = norm_target / norm_predicted
    return loss_mpjpe(scale * predicted, target)

# PyTorch-based errors

def loss_mpjpe(predicted, target):
    """
    Mean per-joint position error (i.e. mean Euclidean distance),
    often referred to as "Protocol #1" in many papers.
    """
    assert predicted.shape == target.shape
    return torch.mean(torch.sqrt(torch.sum((predicted - target)**2, dim=len(target.shape)-1) + 1e-8))

def weighted_mpjpe(predicted, target, w):
    """
    Weighted mean per-joint position error (i.e. mean Euclidean distance)
    """
    assert predicted.shape == target.shape
    return torch.mean(w * torch.sqrt(torch.sum((predicted - target)**2, dim=len(target.shape)-1) + 1e-8))

def loss_2d_weighted(predicted, target, conf):
    assert predicted.shape == target.shape
    return torch.mean(conf * torch.sqrt(torch.sum((predicted - target)**2, dim=len(target.shape)-1) + 1e-8))

def loss_velocity(predicted, target):
    """
    Mean per-joint velocity error (i.e. mean Euclidean distance of the 1st derivative)
    """
    assert predicted.shape == target.shape
    if predicted.shape[1]>1:
        velocity_predicted = predicted[:,1:] - predicted[:,:-1]
        velocity_target = target[:,1:] - target[:,:-1]
        return torch.mean(torch.sqrt(torch.sum((velocity_predicted - velocity_target)**2, dim=-1) + 1e-8))
    else:
        return torch.tensor(0.0).cuda()

def loss_limb_var(predicted):
    if predicted.shape[1]<=1:
        return torch.FloatTensor(1).fill_(0.0)[0].cuda()
    predicted_seq = predicted[:,1:,:,:] - predicted[:,:-1,:,:]
    predicted_seq = torch.mean(torch.sqrt(torch.sum(predicted_seq**2, dim=-1) + 1e-8), dim=-1) # (N, T-1)
    return torch.mean(predicted_seq)

def loss_limb_gt(predicted, target):
    if predicted.shape[1]<=1:
        return torch.FloatTensor(1).fill_(0.0)[0].cuda()
    predicted_seq = predicted[:,1:,:,:] - predicted[:,:-1,:,:]
    target_seq = target[:,1:,:,:] - target[:,:-1,:,:]
    predicted_seq = torch.mean(torch.sqrt(torch.sum(predicted_seq**2, dim=-1) + 1e-8), dim=-1) # (N, T-1)
    target_seq = torch.mean(torch.sqrt(torch.sum(target_seq**2, dim=-1) + 1e-8), dim=-1) # (N, T-1)
    return torch.mean(torch.abs(predicted_seq - target_seq))

def loss_angle(predicted, target):
    if predicted.shape[1]<=1:
        return torch.FloatTensor(1).fill_(0.0)[0].cuda()
    predicted_seq = predicted[:,:,1:,:] - predicted[:,:,:-1,:]
    target_seq = target[:,:,1:,:] - target[:,:,:-1,:]
    
    dot_product = torch.sum(predicted_seq * target_seq, dim=-1)
    norm_predicted = torch.sqrt(torch.sum(predicted_seq**2, dim=-1) + 1e-8)
    norm_target = torch.sqrt(torch.sum(target_seq**2, dim=-1) + 1e-8)
    
    cos_theta = dot_product / (norm_predicted * norm_target + 1e-8)
    # Prevent acos(1.00001) resulting in NaN
    cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
    
    angle = torch.acos(cos_theta)
    return torch.mean(angle)

def loss_angle_velocity(predicted, target):
    if predicted.shape[1]<=1:
        return torch.FloatTensor(1).fill_(0.0)[0].cuda()
    
    predicted_limb = predicted[:,:,1:,:] - predicted[:,:,:-1,:]
    target_limb = target[:,:,1:,:] - target[:,:,:-1,:]
    
    predicted_vel = predicted_limb[:,1:,:,:] - predicted_limb[:,:-1,:,:]
    target_vel = target_limb[:,1:,:,:] - target_limb[:,:-1,:,:]
    
    dot_product = torch.sum(predicted_vel * target_vel, dim=-1)
    norm_predicted = torch.sqrt(torch.sum(predicted_vel**2, dim=-1) + 1e-8)
    norm_target = torch.sqrt(torch.sum(target_vel**2, dim=-1) + 1e-8)
    
    cos_theta = dot_product / (norm_predicted * norm_target + 1e-8)
    # Prevent acos(1.00001) resulting in NaN
    cos_theta = torch.clamp(cos_theta, -1.0 + 1e-7, 1.0 - 1e-7)
    
    angle = torch.acos(cos_theta)
    return torch.mean(angle)

def loss_mpjpe_occ(predicted, target, occ_mask, lambda_occ=2.0):
    """
    Computes MPJPE loss separately for visible and occluded joints,
    then upweights the occluded joint loss by lambda_occ.

    Args:
        predicted : (N, T, 17, 3) predicted 3D poses
        target    : (N, T, 17, 3) ground truth 3D poses
        occ_mask  : (N, T, 17) binary mask — 1 = occluded, 0 = visible
        lambda_occ: upweight factor for occluded joints (default 2.0)

    Returns:
        loss_total  : scalar — weighted combination
        loss_vis    : scalar — MPJPE on visible joints only
        loss_occ    : scalar — MPJPE on occluded joints only
    """
    assert predicted.shape == target.shape, \
        f"Shape mismatch: predicted {predicted.shape} vs target {target.shape}"
    assert occ_mask.shape == predicted.shape[:3], \
        f"Mask shape {occ_mask.shape} must match (N,T,17)"

    # Per-joint Euclidean distance: (N, T, 17)
    # Replaced torch.norm with epsilon-safe sqrt
    dist = torch.sqrt(torch.sum((predicted - target)**2, dim=-1) + 1e-8)

    vis_mask = (1.0 - occ_mask.float())   # 1 where visible
    occ_mask_f = occ_mask.float()          # 1 where occluded

    # Visible joints loss
    vis_count = vis_mask.sum().clamp(min=1.0)
    loss_vis = (dist * vis_mask).sum() / vis_count

    # Occluded joints loss
    occ_count = occ_mask_f.sum().clamp(min=1.0)
    loss_occ = (dist * occ_mask_f).sum() / occ_count

    # Weighted combination
    loss_total = loss_vis + (lambda_occ * loss_occ)

    return loss_total, loss_vis, loss_occ


# ---------------------------------------------------------------------------
# Bone-length losses — H3.6M 17-joint skeleton.
# Edge list matches the renderer in vis.py:60-61 (I/J arrays).
# All functions are device-agnostic: they create no .cuda() tensors and use
# device=predicted.device for any new tensor.
# ---------------------------------------------------------------------------
H36M_PARENTS  = [0, 0, 1, 4, 2, 5, 0, 7, 8,  8, 14, 15, 11, 12, 8, 9]
H36M_CHILDREN = [1, 4, 2, 5, 3, 6, 7, 8, 14, 11, 15, 16, 12, 13, 9, 10]

# (left_bone_idx, right_bone_idx) pairs into the 16-bone list above.
# Cross-checked against the LR array in vis.py:63 and JOINT_GROUPS in
# lib/data/occlusion_mask.py.
H36M_SYMMETRIC_BONE_PAIRS = [
    (1, 0),    # L_hip-pelvis     vs R_hip-pelvis
    (3, 2),    # L_thigh          vs R_thigh
    (5, 4),    # L_shin           vs R_shin
    (9, 8),    # L_shoulder-clav  vs R_shoulder-clav
    (12, 10),  # L_upper_arm      vs R_upper_arm
    (13, 11),  # L_forearm        vs R_forearm
]


def compute_bone_vectors(x):
    """(..., 17, 3) -> (..., 16, 3). Child - parent for each canonical edge."""
    return x[..., H36M_CHILDREN, :] - x[..., H36M_PARENTS, :]


def compute_bone_lengths(x):
    """(..., 17, 3) -> (..., 16). Eps-safe Euclidean norm of bone vectors."""
    vec = compute_bone_vectors(x)
    return torch.sqrt(torch.sum(vec ** 2, dim=-1) + 1e-8)


def loss_bone_length_gt(predicted, target):
    """Per-frame L1 between predicted and GT bone lengths."""
    assert predicted.shape == target.shape
    return torch.mean(torch.abs(
        compute_bone_lengths(predicted) - compute_bone_lengths(target)))


def loss_bone_direction(predicted, target):
    """Per-frame (1 - cosine) on bone direction vectors. Length-invariant."""
    assert predicted.shape == target.shape
    pred_vec = compute_bone_vectors(predicted)
    gt_vec   = compute_bone_vectors(target)
    cos = F.cosine_similarity(pred_vec, gt_vec, dim=-1, eps=1e-6)
    return torch.mean(1.0 - cos)


def loss_bone_length_temporal(predicted):
    """Variance of each bone's length across the time dimension."""
    if predicted.shape[1] <= 1:
        return torch.tensor(0.0, device=predicted.device, dtype=predicted.dtype)
    lengths = compute_bone_lengths(predicted)         # (B, T, 16)
    return torch.mean(lengths.var(dim=1, unbiased=False))


def loss_bone_symmetry(predicted):
    """L1 between symmetric bone-length pairs (anatomical L/R parity)."""
    lengths = compute_bone_lengths(predicted)         # (..., 16)
    left_idx  = [p[0] for p in H36M_SYMMETRIC_BONE_PAIRS]
    right_idx = [p[1] for p in H36M_SYMMETRIC_BONE_PAIRS]
    return torch.mean(torch.abs(
        lengths[..., left_idx] - lengths[..., right_idx]))


# ---------------------------------------------------------------------------
# Occlusion-supervision losses for the thesis fine-tune (visibility head +
# privileged-information distillation). All device-agnostic and eps-safe.
# ---------------------------------------------------------------------------
def masked_mpjpe(predicted, target, occ_mask):
    """MPJPE computed over OCCLUDED joints only.

    Used for teacher->student distillation: visible joints already get GT
    supervision, so the teacher only adds value where information is missing.

    Args:
        predicted : (N, T, 17, 3)
        target    : (N, T, 17, 3)   (e.g. teacher prediction, detached)
        occ_mask  : (N, T, 17)      1 = occluded, 0 = visible
    Returns scalar; 0 if nothing is occluded in the batch.
    """
    assert predicted.shape == target.shape
    dist = torch.sqrt(torch.sum((predicted - target) ** 2, dim=-1) + 1e-8)  # (N,T,17)
    m = occ_mask.float()
    denom = m.sum().clamp(min=1.0)
    return (dist * m).sum() / denom


def loss_mpjpe_visibility_weighted(predicted, target, weight):
    """Per-joint visibility-weighted MPJPE.

    weight is a per-(N,T,17) tensor, e.g. w = 1 + lambda * (1 - visibility),
    so occluded joints contribute more. Generalises the binary loss_mpjpe_occ
    to a continuous, visibility-driven weighting.

    Args:
        predicted : (N, T, 17, 3)
        target    : (N, T, 17, 3)
        weight    : (N, T, 17)
    """
    assert predicted.shape == target.shape
    dist = torch.sqrt(torch.sum((predicted - target) ** 2, dim=-1) + 1e-8)  # (N,T,17)
    w = weight.float()
    return (w * dist).sum() / w.sum().clamp(min=1.0)


def anatomy_metrics(predicted, target):
    """Anatomical-plausibility metrics for reporting (NumPy, units = input units).

    Accepts arrays shaped (..., 17, 3) (e.g. a per-clip (T,17,3) in mm-space,
    as produced inside evaluate() after denormalisation). Returns a dict:
      - bone_len_err   : mean |pred_bone_len - gt_bone_len|
      - symmetry_err   : mean |L_bone - R_bone| on predicted poses (lower=better parity)
      - temporal_std   : mean per-bone std of predicted bone length over the
                         time axis (axis 0); 0 if fewer than 2 frames / no T axis.
    """
    pred = np.asarray(predicted, dtype=np.float64)
    gt   = np.asarray(target,    dtype=np.float64)

    def bone_lengths(x):  # (...,17,3) -> (...,16)
        vec = x[..., H36M_CHILDREN, :] - x[..., H36M_PARENTS, :]
        return np.sqrt(np.sum(vec ** 2, axis=-1) + 1e-8)

    pl = bone_lengths(pred)
    gl = bone_lengths(gt)
    left_idx  = [p[0] for p in H36M_SYMMETRIC_BONE_PAIRS]
    right_idx = [p[1] for p in H36M_SYMMETRIC_BONE_PAIRS]

    bone_len_err = float(np.mean(np.abs(pl - gl)))
    symmetry_err = float(np.mean(np.abs(pl[..., left_idx] - pl[..., right_idx])))
    if pred.ndim >= 3 and pred.shape[0] > 1:
        temporal_std = float(np.mean(np.std(pl, axis=0)))
    else:
        temporal_std = 0.0
    return {
        'bone_len_err': bone_len_err,
        'symmetry_err': symmetry_err,
        'temporal_std': temporal_std,
    }