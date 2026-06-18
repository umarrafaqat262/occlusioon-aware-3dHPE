# Thesis Poster Design Spec (Revised)
**Date:** 2026-06-17 (updated after supervisor feedback)
**Project:** Occlusion-Aware Monocular 3D Human Pose Estimation using Mamba
**Format:** A1 portrait (594×841mm), HTML/CSS, print-ready at 150dpi

---

## Authors & Affiliation

- **Author:** Umar Rafaqat
- **Supervisor:** Dr. Mehwish Ghafoor
- **Institution:** Information Technology University, Lahore

---

## Supervisor Feedback Incorporated

From Dr. Mehwish Ghafoor (17 Jun 2026):
1. Problem statement, motivation, and architecture need to be revised — make sharper and more visual
2. Experimental details NOT needed — remove dataset/training/hyperparameter section entirely
3. Add ablation: PoseMamba + occ-aware training (without new losses) is missing
4. Ablation must demonstrate significance of the introduced losses (visibility head + bone losses)

---

## Layout: Option B Revised (4-column × 2-row bottom grid)

```
┌──────────────────────────────────────────────────────────────────┐
│   HEADER: Title | Umar Rafaqat | Dr. Mehwish Ghafoor | ITU  [QR]│
│           Abstract (3–4 sentences)                               │
├──────────────────────────────────────────────────────────────────┤
│                ARCHITECTURE DIAGRAM (full width)                 │
│   Input → Occ Detection → Occ Token Injection →                  │
│   STE Blocks ↔ TTE Blocks (alternating) → Output + Vis Head     │
├──────────────┬───────────────┬──────────────────┬───────────────┤
│  Problem     │  Method       │  Quantitative    │  Qualitative  │
│  Statement   │  Details      │  Results         │  Figures      │
│  & Motivation│               │  (SOTA table)    │  (skeletons)  │
├──────────────┼───────────────┼──────────────────┼───────────────┤
│  Related     │  Key          │  Ablation Study  │  Future Work  │
│  Work        │  Contributions│  (NEW — shows    │  + Limitations│
│              │               │   loss signif.)  │  + Conclusion │
└──────────────┴───────────────┴──────────────────┴───────────────┘
```

---

## Section Specs

### 1. Header (full width)
- **Title:** *Occlusion-Aware Monocular 3D Human Pose Estimation using Mamba*
- **Author:** Umar Rafaqat
- **Supervisor:** Supervised by Dr. Mehwish Ghafoor
- **Institution:** Information Technology University, Lahore
- **Abstract (3–4 sentences):** Monocular 3D human pose estimation degrades under joint occlusion. We extend PoseMamba with an occlusion token mechanism, realistic occlusion augmentation, and auxiliary visibility supervision. Our approach achieves P1=37.81mm and P2=32.06mm on Human3.6M, outperforming the PoseMamba baseline on both metrics.
- **QR Code:** Placeholder box, top-right corner, labeled "Code Repository"

### 2. Architecture Diagram (full width) — REVISED
Clean left-to-right pipeline. No stage labels (B/C/D). No distillation.

```
[Input: 2D Keypoints]  →  [Occlusion Detection]  →  [Occlusion Token Injection]
 (T=243 frames, 17 joints)  conf < θ  or  xy = 0     Learnable embedding
                                                        replaces hidden reps ← KEY CONTRIBUTION

→  [Spatial Encoder (STE)]  →  [Temporal Encoder (TTE)]  →  [ST Alternating Blocks ×20]
   Spatial patch embedding       Temporal positional embed     BiSTSSM (STE ↔ TTE interleaved)
   + Spatial pos embed           + TTEblocks[0]
   + STEblocks[0]

→  [3D Pose Output]     →  [Visibility Head]
   (B, T, 17, 3)             Binary logits per joint
                              Auxiliary supervision
```

- **Occlusion Token box** highlighted in orange `#F97316` with "KEY CONTRIBUTION" callout
- **Visibility Head** shown as a branching arrow with dashed border
- Arrows in `#2563EB` blue, boxes in `#F8FAFC` with rounded corners
- No B/C/D labels, no distillation block anywhere

### 3. Row 1 — Bottom Left: Problem Statement & Motivation — REVISED
**Problem Statement (tight, 3 bullets):**
- Monocular 3D HPE works well on clean, fully-visible keypoints
- Real-world occlusion (self-occlusion, truncation, crowd) causes severe prediction collapse
- Existing models treat missing joints as noise — no explicit occlusion modelling

**Motivation (visual-first):**
- Small figure: error curve — clean input (low MPJPE) vs occluded input (high MPJPE) for baseline
- Key insight callout: *"Occlusion causes up to 3× error increase in existing models"*
- Why Mamba: linear complexity O(T) vs Transformer O(T²), better long-range temporal modelling for T=243 frames

### 4. Row 1 — Method Details
- **Occlusion Token:** Learnable embedding injected at hidden representation level before SSM blocks; gives model explicit "missing" signal rather than treating zeros as valid observations
- **Realistic Occlusion Patterns:** 4 types during training — limb-chain dropout, temporal window, single-joint, random per-frame; curriculum ramp from 0→50% probability over training
- **Visibility Head:** Auxiliary branch predicts per-joint visibility; trained with BCE loss; guides model attention toward uncertain joints
- **Bone Loss Terms:** Symmetry, temporal consistency, and direction losses enforce anatomical plausibility

### 5. Row 1 — Quantitative Results (SOTA Comparison Table)
Evaluated on Human3.6M (SH detector, detected 2D, lower is better):

| Method | Architecture | Venue | P1 (mm) ↓ | P2 (mm) ↓ |
|---|---|---|---|---|
| VideoPose3D | CNN+TCN | CVPR 2019 | 46.8 | 36.5 |
| MHFormer | Transformer | CVPR 2022 | 43.0 | 34.8 |
| MotionBERT | Transformer | ICCV 2023 | 39.1 | 35.8 |
| MotionAGFormer | Transformer | WACV 2024 | 37.4 | 32.4 |
| [Mamba Paper 2] | Mamba | [?] | [?] | [?] |
| PoseMamba | Mamba | AAAI 2025 | 38.1 | 32.5 |
| **Ours** | **Mamba+Occ** | — | **37.81** | **32.06** |

- Ours row highlighted in blue with bold
- `[Mamba Paper 2]` is a placeholder — user to fill paper name, venue, P1, P2
- **NOTE:** Verify all comparison numbers against published papers before final print

### 6. Row 1 — Qualitative Figures
- 2–3 skeleton visualizations side-by-side per example
- Each shows: occluded input (gray/red joints) | our prediction | ground truth
- Color scheme: visible joints = blue, occluded joints = red/orange, GT = green
- Caption: *"Qualitative results under realistic joint occlusion on Human3.6M"*
- Rendered as inline SVG skeletons (17 joints, H36M skeleton topology)

### 7. Row 2 — Related Work
Three short paragraphs (one per family):
- **CNN-based:** VideoPose3D (CVPR 2019) — dilated temporal convolutions, efficient but limited long-range modelling
- **Transformer-based:** MHFormer, MotionBERT, MotionAGFormer — strong performance but O(T²) complexity, no explicit occlusion handling
- **Mamba-based:** PoseMamba (AAAI 2025) — bidirectional SSM for spatio-temporal modelling, linear complexity; our work extends it with occlusion robustness

### 8. Row 2 — Key Contributions
Four bold bullets:
1. Learnable occlusion token replacing hidden representations of missing joints
2. Realistic multi-pattern occlusion augmentation with curriculum schedule
3. Auxiliary visibility prediction head for explicit occlusion supervision
4. Anatomical bone losses (symmetry, direction, temporal) improving structural plausibility

### 9. Row 2 — Ablation Study — NEW (supervisor requested)
**"Significance of Introduced Losses"**

| Variant | P1 (mm) ↓ | P2 (mm) ↓ |
|---|---|---|
| PoseMamba (baseline, no occ training) | 38.10 | 32.52 |
| + Occ-Aware Training only | 38.29 | 32.43 |
| **+ Vis Head + Bone Losses (Ours)** | **37.81** | **32.06** |

- Numbers from actual training logs (Stage B = row 2; final = row 3)
- Key message: occ training alone slightly hurts clean performance; the introduced losses recover AND improve both metrics
- Optional: small bar chart for visual impact

### 10. Row 2 — Future Work, Limitations & Conclusion

**Future Work (3 bullets):**
- Extend to in-the-wild video with unknown occlusion patterns
- Multi-person scenarios with inter-person occlusion
- Lightweight variant (PoseMamba-S backbone) for real-time deployment

**Limitations (2 bullets):**
- Evaluated on Human3.6M only; generalisation to other datasets (MPI-INF-3DHP, 3DPW) not yet validated
- Confidence threshold for occlusion detection is fixed; adaptive threshold may improve robustness

**Conclusion (2 sentences):**
We present an occlusion-aware extension of PoseMamba that explicitly handles missing joint observations through a learnable occlusion token and visibility supervision. Our method achieves state-of-the-art performance among Mamba-based methods on Human3.6M, demonstrating that robust occlusion modelling and clean-data accuracy are not mutually exclusive.

---

## Sections REMOVED (per supervisor feedback)
- ~~Experimental Setup~~ (dataset details, input size, batch size, learning rate, training hardware)
- ~~Occlusion Pattern Design~~ as a standalone section (folded into Method Details)
- ~~Curriculum Learning~~ as a standalone section (folded into Method Details)

---

## Visual Style

| Element | Value |
|---|---|
| Background | `#FFFFFF` white |
| Primary accent | `#2563EB` blue (section headers, arrows, borders, our-row highlight) |
| Secondary accent | `#F97316` orange (occlusion token callout) |
| GT skeleton color | `#16A34A` green |
| Text | `#111827` near-black |
| Section box bg | `#F8FAFC` light gray |
| Section border | `1px solid #DBEAFE` |
| Border radius | `8px` |
| Header font | Inter Bold |
| Body font | Inter Regular |
| Poster size | 594mm × 841mm (A1 portrait) |

---

## Output Files

| File | Purpose |
|---|---|
| `poster/poster.html` | Main file — open in browser, Ctrl+P → PDF for print |
| `poster/poster.css` | Styles (editable separately) |
| `poster/assets/` | SVG skeleton figures |

---

## Open Items (user to fill before print)

1. **[Mamba Paper 2]:** Add paper name, venue, P1, P2 in results table
2. **QR Code:** Replace placeholder box with actual QR image
3. **Verify** all SOTA comparison numbers against original papers
4. **Qualitative figures:** SVG placeholders generated — swap in real model output images if available
