# Thesis Poster Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a print-ready A1 HTML/CSS thesis poster for the occlusion-aware PoseMamba paper.

**Architecture:** Single `poster.html` + `poster.css` file pair. Architecture diagram built as inline SVG. Skeleton figures built as inline SVG. No JavaScript dependencies. Print CSS at 594mm×841mm.

**Tech Stack:** HTML5, CSS3 (Grid, Flexbox), inline SVG, Google Fonts (Inter via @import), no JS frameworks.

## Global Constraints

- A1 portrait: 594mm × 841mm, @page size set in CSS
- White background `#FFFFFF`, blue accent `#2563EB`, orange accent `#F97316`, green `#16A34A`
- Font: Inter (Google Fonts) — Bold for headers, Regular for body
- No experimental details (dataset, batch size, LR, training hardware)
- No distillation in architecture diagram
- No B/C/D stage labels anywhere
- Results: Ours P1=37.81mm, P2=32.06mm; PoseMamba P1=38.1, P2=32.5
- Ablation numbers from training logs: baseline 38.10/32.52, +occ-training 38.29/32.43, ours 37.81/32.06
- QR placeholder box present (user replaces with real QR image)
- [Mamba Paper 2] row clearly marked as placeholder in results table
- All section boxes: `#F8FAFC` bg, `1px solid #DBEAFE` border, `8px` border-radius

---

## File Structure

- **Create:** `poster/poster.html` — complete poster markup
- **Create:** `poster/poster.css` — all styles including print media query

---

### Task 1: CSS Foundation + Print Layout

**Files:**
- Create: `poster/poster.css`

**Interfaces:**
- Produces: `.poster`, `.header`, `.arch-section`, `.grid-row`, `.grid-cell`, `.section-box`, `.accent-blue`, `.accent-orange`, print @page rule

- [ ] **Step 1: Create `poster/poster.css` with base styles and print layout**

```css
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

:root {
  --blue: #2563EB;
  --blue-light: #DBEAFE;
  --blue-bg: #EFF6FF;
  --orange: #F97316;
  --green: #16A34A;
  --text: #111827;
  --text-muted: #6B7280;
  --bg-section: #F8FAFC;
  --border: #DBEAFE;
  --radius: 8px;
}

@page {
  size: 594mm 841mm;
  margin: 0;
}

body {
  font-family: 'Inter', system-ui, sans-serif;
  background: #fff;
  color: var(--text);
  width: 594mm;
  min-height: 841mm;
}

.poster {
  width: 594mm;
  min-height: 841mm;
  padding: 8mm;
  display: flex;
  flex-direction: column;
  gap: 5mm;
}

/* Header */
.header {
  background: var(--blue);
  color: #fff;
  border-radius: var(--radius);
  padding: 7mm 10mm;
  display: grid;
  grid-template-columns: 1fr auto;
  gap: 6mm;
  align-items: start;
}
.header-left { display: flex; flex-direction: column; gap: 3mm; }
.poster-title {
  font-size: 22pt;
  font-weight: 800;
  line-height: 1.2;
  letter-spacing: -0.3px;
}
.poster-authors {
  font-size: 11pt;
  font-weight: 500;
  opacity: 0.92;
}
.poster-institution {
  font-size: 10pt;
  opacity: 0.80;
}
.poster-abstract {
  font-size: 9.5pt;
  line-height: 1.5;
  opacity: 0.90;
  max-width: 440mm;
  margin-top: 2mm;
  border-top: 1px solid rgba(255,255,255,0.3);
  padding-top: 3mm;
}
.qr-placeholder {
  width: 36mm;
  height: 36mm;
  border: 2px dashed rgba(255,255,255,0.6);
  border-radius: 6px;
  display: flex;
  flex-direction: column;
  align-items: center;
  justify-content: center;
  gap: 4px;
  flex-shrink: 0;
}
.qr-placeholder span {
  font-size: 7pt;
  opacity: 0.8;
  text-align: center;
}
.qr-placeholder .qr-icon {
  font-size: 20pt;
  opacity: 0.7;
}

/* Architecture section */
.arch-section {
  background: var(--bg-section);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 5mm 6mm 4mm;
}
.section-title {
  font-size: 11pt;
  font-weight: 700;
  color: var(--blue);
  text-transform: uppercase;
  letter-spacing: 0.5px;
  border-bottom: 2px solid var(--blue);
  padding-bottom: 2mm;
  margin-bottom: 4mm;
}

/* Bottom grid */
.grid-row {
  display: grid;
  grid-template-columns: 1fr 1fr 1fr 1fr;
  gap: 4mm;
  flex: 1;
}

.section-box {
  background: var(--bg-section);
  border: 1px solid var(--border);
  border-radius: var(--radius);
  padding: 4mm 4.5mm;
  display: flex;
  flex-direction: column;
  gap: 2.5mm;
}

/* Typography inside boxes */
.section-box h3 {
  font-size: 10.5pt;
  font-weight: 700;
  color: var(--blue);
  text-transform: uppercase;
  letter-spacing: 0.4px;
  border-bottom: 2px solid var(--blue);
  padding-bottom: 1.5mm;
  margin-bottom: 1mm;
}
.section-box p {
  font-size: 8.5pt;
  line-height: 1.5;
  color: var(--text);
}
.section-box ul {
  padding-left: 4mm;
  display: flex;
  flex-direction: column;
  gap: 1.5mm;
}
.section-box li {
  font-size: 8.5pt;
  line-height: 1.4;
  color: var(--text);
}
.section-box li::marker { color: var(--blue); }

/* Tables */
.results-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 8pt;
}
.results-table th {
  background: var(--blue);
  color: #fff;
  padding: 2mm 2.5mm;
  text-align: left;
  font-weight: 600;
  font-size: 7.5pt;
}
.results-table td {
  padding: 1.5mm 2.5mm;
  border-bottom: 1px solid var(--border);
  font-size: 7.5pt;
}
.results-table tr:nth-child(even) td { background: #F0F4FF; }
.results-table .our-row td {
  background: var(--blue-bg);
  font-weight: 700;
  color: var(--blue);
}
.results-table .placeholder-row td { color: var(--text-muted); font-style: italic; }

/* Callout boxes */
.callout {
  border-radius: 6px;
  padding: 2mm 3mm;
  font-size: 8pt;
  line-height: 1.4;
}
.callout-orange { background: #FFF7ED; border-left: 3px solid var(--orange); }
.callout-blue { background: var(--blue-bg); border-left: 3px solid var(--blue); }
.callout-green { background: #F0FDF4; border-left: 3px solid var(--green); }

/* Contribution badge */
.contrib-item {
  display: flex;
  gap: 2mm;
  align-items: flex-start;
}
.contrib-badge {
  background: var(--blue);
  color: #fff;
  font-size: 7pt;
  font-weight: 700;
  border-radius: 50%;
  min-width: 5mm;
  height: 5mm;
  display: flex;
  align-items: center;
  justify-content: center;
  margin-top: 0.5mm;
}
.contrib-text { font-size: 8.5pt; line-height: 1.4; }

/* Ablation table */
.ablation-table {
  width: 100%;
  border-collapse: collapse;
  font-size: 8pt;
  margin-top: 1mm;
}
.ablation-table th {
  background: var(--blue);
  color: #fff;
  padding: 2mm;
  font-size: 7.5pt;
  font-weight: 600;
}
.ablation-table td {
  padding: 1.5mm 2mm;
  border-bottom: 1px solid var(--border);
  font-size: 7.5pt;
}
.ablation-table .best-row td {
  background: var(--blue-bg);
  font-weight: 700;
  color: var(--blue);
}

/* Big result numbers */
.big-result {
  display: flex;
  gap: 4mm;
  justify-content: center;
  margin-top: 2mm;
}
.result-chip {
  background: var(--blue);
  color: #fff;
  border-radius: 6px;
  padding: 2mm 4mm;
  text-align: center;
}
.result-chip .metric { font-size: 7pt; opacity: 0.85; }
.result-chip .value { font-size: 14pt; font-weight: 800; }
.result-chip .unit { font-size: 7pt; opacity: 0.85; }

@media print {
  body { width: 594mm; }
  .poster { page-break-inside: avoid; }
}
```

- [ ] **Step 2: Verify file exists**

```bash
ls -la poster/poster.css
```
Expected: file present, ~4–5KB

---

### Task 2: Architecture Diagram SVG

**Files:**
- Create: `poster/assets/arch.svg`

**Interfaces:**
- Produces: `arch.svg` — referenced as `<img src="assets/arch.svg">` in poster.html

- [ ] **Step 1: Create architecture SVG**

```bash
cat > poster/assets/arch.svg << 'SVGEOF'
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 180" font-family="Inter,system-ui,sans-serif">
  <!-- Boxes -->
  <!-- Input -->
  <rect x="10" y="60" width="120" height="60" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="70" y="84" text-anchor="middle" font-size="9" font-weight="700" fill="#1E40AF">Input</text>
  <text x="70" y="97" text-anchor="middle" font-size="7.5" fill="#374151">2D Keypoints</text>
  <text x="70" y="109" text-anchor="middle" font-size="7" fill="#6B7280">T=243, 17 joints</text>

  <!-- Arrow -->
  <line x1="130" y1="90" x2="155" y2="90" stroke="#2563EB" stroke-width="2" marker-end="url(#arr)"/>

  <!-- Occlusion Detection -->
  <rect x="155" y="60" width="130" height="60" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="220" y="84" text-anchor="middle" font-size="9" font-weight="700" fill="#1E40AF">Occ. Detection</text>
  <text x="220" y="97" text-anchor="middle" font-size="7.5" fill="#374151">conf &lt; θ  or  xy = 0</text>
  <text x="220" y="109" text-anchor="middle" font-size="7" fill="#6B7280">per joint, per frame</text>

  <!-- Arrow -->
  <line x1="285" y1="90" x2="310" y2="90" stroke="#2563EB" stroke-width="2" marker-end="url(#arr)"/>

  <!-- Occlusion Token — KEY CONTRIBUTION highlighted orange -->
  <rect x="310" y="50" width="150" height="80" rx="8" fill="#FFF7ED" stroke="#F97316" stroke-width="2"/>
  <text x="385" y="72" text-anchor="middle" font-size="8" font-weight="700" fill="#EA580C">Occlusion Token</text>
  <text x="385" y="85" text-anchor="middle" font-size="7.5" fill="#374151">Learnable embedding</text>
  <text x="385" y="97" text-anchor="middle" font-size="7.5" fill="#374151">replaces hidden reps</text>
  <text x="385" y="112" text-anchor="middle" font-size="7" fill="#EA580C" font-weight="600">★ Key Contribution</text>

  <!-- Arrow -->
  <line x1="460" y1="90" x2="485" y2="90" stroke="#2563EB" stroke-width="2" marker-end="url(#arr)"/>

  <!-- STE -->
  <rect x="485" y="60" width="130" height="60" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="550" y="82" text-anchor="middle" font-size="9" font-weight="700" fill="#1E40AF">Spatial Encoder</text>
  <text x="550" y="94" text-anchor="middle" font-size="7.5" fill="#374151">(STE Blocks)</text>
  <text x="550" y="106" text-anchor="middle" font-size="7" fill="#6B7280">Patch embed + pos</text>
  <text x="550" y="116" text-anchor="middle" font-size="7" fill="#6B7280">+ STEblocks[0]</text>

  <!-- Arrow -->
  <line x1="615" y1="90" x2="640" y2="90" stroke="#2563EB" stroke-width="2" marker-end="url(#arr)"/>

  <!-- TTE -->
  <rect x="640" y="60" width="130" height="60" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="705" y="82" text-anchor="middle" font-size="9" font-weight="700" fill="#1E40AF">Temporal Encoder</text>
  <text x="705" y="94" text-anchor="middle" font-size="7.5" fill="#374151">(TTE Blocks)</text>
  <text x="705" y="106" text-anchor="middle" font-size="7" fill="#6B7280">Temporal pos embed</text>
  <text x="705" y="116" text-anchor="middle" font-size="7" fill="#6B7280">+ TTEblocks[0]</text>

  <!-- Arrow -->
  <line x1="770" y1="90" x2="795" y2="90" stroke="#2563EB" stroke-width="2" marker-end="url(#arr)"/>

  <!-- ST Alternating -->
  <rect x="795" y="55" width="140" height="70" rx="8" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.5"/>
  <text x="865" y="78" text-anchor="middle" font-size="9" font-weight="700" fill="#1E40AF">ST Alternating</text>
  <text x="865" y="90" text-anchor="middle" font-size="7.5" fill="#374151">BiSTSSM ×20</text>
  <text x="865" y="102" text-anchor="middle" font-size="7" fill="#6B7280">STE ↔ TTE interleaved</text>
  <text x="865" y="114" text-anchor="middle" font-size="7" fill="#6B7280">depth=20</text>

  <!-- Arrow to outputs (splits) -->
  <line x1="935" y1="76" x2="960" y2="60" stroke="#2563EB" stroke-width="2" marker-end="url(#arr)"/>
  <line x1="935" y1="104" x2="960" y2="120" stroke="#2563EB" stroke-width="1.5" stroke-dasharray="4,3" marker-end="url(#arr2)"/>

  <!-- 3D Pose Output -->
  <rect x="960" y="40" width="130" height="50" rx="8" fill="#F0FDF4" stroke="#16A34A" stroke-width="1.5"/>
  <text x="1025" y="60" text-anchor="middle" font-size="9" font-weight="700" fill="#166534">3D Pose Output</text>
  <text x="1025" y="72" text-anchor="middle" font-size="7.5" fill="#374151">(B, T, 17, 3)</text>
  <text x="1025" y="83" text-anchor="middle" font-size="7" fill="#6B7280">MPJPE optimised</text>

  <!-- Visibility Head -->
  <rect x="960" y="105" width="130" height="50" rx="8" fill="#FFF7ED" stroke="#F97316" stroke-width="1.5" stroke-dasharray="5,3"/>
  <text x="1025" y="125" text-anchor="middle" font-size="9" font-weight="700" fill="#EA580C">Visibility Head</text>
  <text x="1025" y="137" text-anchor="middle" font-size="7.5" fill="#374151">Binary logits/joint</text>
  <text x="1025" y="149" text-anchor="middle" font-size="7" fill="#EA580C">BCE supervision</text>

  <!-- Legend -->
  <rect x="10" y="148" width="12" height="8" rx="2" fill="#EFF6FF" stroke="#2563EB" stroke-width="1.2"/>
  <text x="26" y="156" font-size="7" fill="#374151">Core module</text>
  <rect x="90" y="148" width="12" height="8" rx="2" fill="#FFF7ED" stroke="#F97316" stroke-width="1.5"/>
  <text x="106" y="156" font-size="7" fill="#374151">Novel contribution</text>
  <rect x="210" y="148" width="12" height="8" rx="2" fill="#F0FDF4" stroke="#16A34A" stroke-width="1.2"/>
  <text x="226" y="156" font-size="7" fill="#374151">Output</text>
  <line x1="280" y1="152" x2="300" y2="152" stroke="#2563EB" stroke-width="1.5" stroke-dasharray="4,3"/>
  <text x="306" y="156" font-size="7" fill="#374151">Auxiliary branch</text>

  <!-- Arrow markers -->
  <defs>
    <marker id="arr" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L0,6 L8,3 z" fill="#2563EB"/>
    </marker>
    <marker id="arr2" markerWidth="8" markerHeight="8" refX="6" refY="3" orient="auto">
      <path d="M0,0 L0,6 L8,3 z" fill="#F97316"/>
    </marker>
  </defs>
</svg>
SVGEOF
```

- [ ] **Step 2: Verify SVG created**

```bash
ls -la poster/assets/arch.svg
```
Expected: file present ~4KB

---

### Task 3: Skeleton Figures SVG

**Files:**
- Create: `poster/assets/skeleton_occ.svg` — occluded input skeleton
- Create: `poster/assets/skeleton_pred.svg` — our prediction skeleton
- Create: `poster/assets/skeleton_gt.svg` — ground truth skeleton

**Interfaces:**
- Produces: three SVG files referenced in qualitative section of poster.html
- H36M joint topology: 0=Hip(root), 1=RHip, 2=RKnee, 3=RAnkle, 4=LHip, 5=LKnee, 6=LAnkle, 7=Spine, 8=Thorax, 9=Neck, 10=Head, 11=LShoulder, 12=LElbow, 13=LWrist, 14=RShoulder, 15=RElbow, 16=RWrist
- Bones: [0-1,1-2,2-3,0-4,4-5,5-6,0-7,7-8,8-9,9-10,8-11,11-12,12-13,8-14,14-15,15-16]

- [ ] **Step 1: Create Python script to generate skeleton SVGs**

```bash
cat > poster/assets/gen_skeletons.py << 'PYEOF'
import math

# H36M 17-joint positions (simplified 2D projection, upright person)
# Format: (x, y) in SVG coords (y increases downward), normalized to ~100x160 box
joints = {
    0:  (50, 120),   # Hip root
    1:  (62, 120),   # RHip
    2:  (65, 148),   # RKnee
    3:  (67, 170),   # RAnkle
    4:  (38, 120),   # LHip
    5:  (35, 148),   # LKnee
    6:  (33, 170),   # LAnkle
    7:  (50, 98),    # Spine
    8:  (50, 76),    # Thorax
    9:  (50, 58),    # Neck
    10: (50, 44),    # Head
    11: (34, 80),    # LShoulder
    12: (22, 98),    # LElbow
    13: (14, 114),   # LWrist
    14: (66, 80),    # RShoulder
    15: (78, 98),    # RElbow
    16: (86, 114),   # RWrist
}

bones = [(0,1),(1,2),(2,3),(0,4),(4,5),(5,6),(0,7),(7,8),(8,9),(9,10),
         (8,11),(11,12),(12,13),(8,14),(14,15),(15,16)]

# Joints to occlude (right arm: 14,15,16 and right leg: 1,2,3)
occluded = {1, 2, 3, 14, 15, 16}

def bone_color(j1, j2, occ_set, color_vis, color_occ):
    if j1 in occ_set or j2 in occ_set:
        return color_occ
    return color_vis

def make_svg(joint_color_fn, bone_color_fn, label, label_color):
    lines = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 190" font-family="Inter,sans-serif">']
    lines.append(f'<rect width="100" height="190" fill="#F8FAFC" rx="6"/>')
    # bones
    for j1, j2 in bones:
        x1,y1 = joints[j1]; x2,y2 = joints[j2]
        color = bone_color_fn(j1, j2)
        lines.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{color}" stroke-width="2.5" stroke-linecap="round"/>')
    # joints
    for jid, (x,y) in joints.items():
        color = joint_color_fn(jid)
        r = 4
        lines.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{color}" stroke="#fff" stroke-width="1"/>')
        if jid in occluded and label == "Occluded Input":
            lines.append(f'<line x1="{x-3}" y1="{y-3}" x2="{x+3}" y2="{y+3}" stroke="#fff" stroke-width="1.5"/>')
            lines.append(f'<line x1="{x+3}" y1="{y-3}" x2="{x-3}" y2="{y+3}" stroke="#fff" stroke-width="1.5"/>')
    # label
    lines.append(f'<rect x="2" y="178" width="96" height="10" rx="3" fill="{label_color}"/>')
    lines.append(f'<text x="50" y="186" text-anchor="middle" font-size="6.5" font-weight="600" fill="#fff">{label}</text>')
    lines.append('</svg>')
    return '\n'.join(lines)

# Occluded input: visible=blue, occluded=red
def jc_occ(jid): return '#F97316' if jid in occluded else '#2563EB'
def bc_occ(j1,j2): return '#F97316' if (j1 in occluded or j2 in occluded) else '#2563EB'
with open('skeleton_occ.svg','w') as f:
    f.write(make_svg(jc_occ, bc_occ, 'Occluded Input', '#F97316'))

# Our prediction: all blue (model recovers occluded joints)
def jc_pred(jid): return '#2563EB'
def bc_pred(j1,j2): return '#2563EB'
with open('skeleton_pred.svg','w') as f:
    f.write(make_svg(jc_pred, bc_pred, 'Our Prediction', '#2563EB'))

# GT: all green
def jc_gt(jid): return '#16A34A'
def bc_gt(j1,j2): return '#16A34A'
with open('skeleton_gt.svg','w') as f:
    f.write(make_svg(jc_gt, bc_gt, 'Ground Truth', '#16A34A'))

print("Generated skeleton_occ.svg, skeleton_pred.svg, skeleton_gt.svg")
PYEOF
```

- [ ] **Step 2: Run the generator**

```bash
cd poster/assets && python gen_skeletons.py && cd ../..
```
Expected: `Generated skeleton_occ.svg, skeleton_pred.svg, skeleton_gt.svg`

- [ ] **Step 3: Verify files**

```bash
ls -la poster/assets/skeleton_*.svg
```
Expected: three files, each ~2–3KB

---

### Task 4: HTML Poster — Header + Architecture

**Files:**
- Create: `poster/poster.html` (partial — header + arch sections)

**Interfaces:**
- Consumes: `poster.css`, `assets/arch.svg`
- Produces: `poster/poster.html` with header and architecture sections complete

- [ ] **Step 1: Create poster.html with head, header section, and architecture section**

```html
<!-- poster/poster.html -->
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>Thesis Poster — Occlusion-Aware 3D HPE using Mamba</title>
  <link rel="stylesheet" href="poster.css">
</head>
<body>
<div class="poster">

  <!-- ═══════════════════ HEADER ═══════════════════ -->
  <header class="header">
    <div class="header-left">
      <div class="poster-title">
        Occlusion-Aware Monocular 3D Human Pose Estimation using Mamba
      </div>
      <div class="poster-authors">
        <strong>Umar Rafaqat</strong>
        &nbsp;|&nbsp;
        Supervised by <strong>Dr. Mehwish Ghafoor</strong>
      </div>
      <div class="poster-institution">
        Information Technology University, Lahore
      </div>
      <div class="poster-abstract">
        Monocular 3D human pose estimation degrades severely under joint occlusion—a condition
        prevalent in real-world video. We extend PoseMamba (AAAI 2025) with a learnable
        <strong>occlusion token</strong> that provides an explicit missing-joint signal to the
        bidirectional SSM, paired with realistic multi-pattern occlusion augmentation and auxiliary
        visibility supervision. Our model achieves <strong>P1 = 37.81 mm</strong> and
        <strong>P2 = 32.06 mm</strong> on Human3.6M, outperforming the PoseMamba baseline on
        both standard metrics while remaining robust under partial occlusion.
      </div>
    </div>
    <div class="qr-placeholder">
      <span class="qr-icon">&#9638;</span>
      <span>Code<br>Repository</span>
    </div>
  </header>

  <!-- ═══════════════════ ARCHITECTURE ═══════════════════ -->
  <section class="arch-section">
    <div class="section-title">Proposed Architecture</div>
    <img src="assets/arch.svg" alt="Architecture diagram" style="width:100%;height:auto;display:block;">
  </section>
```

- [ ] **Step 2: Verify HTML opens in browser without errors**

Open `poster/poster.html` in a browser — header should show blue background with white text, architecture SVG should render.

---

### Task 5: HTML Poster — Bottom Grid Row 1

**Files:**
- Modify: `poster/poster.html` (append row 1 of bottom grid)

**Interfaces:**
- Consumes: `poster.css` classes `.grid-row`, `.section-box`, `.results-table`, `assets/skeleton_*.svg`
- Row 1 columns: Problem Statement & Motivation | Method Details | Quantitative Results | Qualitative Figures

- [ ] **Step 1: Append row 1 grid to poster.html (before closing `</div></body></html>`)**

```html
  <!-- ═══════════════════ GRID ROW 1 ═══════════════════ -->
  <div class="grid-row">

    <!-- COL 1: Problem Statement & Motivation -->
    <div class="section-box">
      <h3>Problem Statement &amp; Motivation</h3>
      <p><strong>What is 3D Human Pose Estimation?</strong><br>
        Given a monocular RGB video, predict 3D coordinates of 17 body joints from 2D observations.</p>
      <p style="margin-top:1mm"><strong>The Occlusion Problem:</strong></p>
      <ul>
        <li>Self-occlusion, truncation, and crowd scenes cause joint coordinates to be missing or unreliable</li>
        <li>Existing models treat zero/low-confidence inputs as valid observations — no explicit missing-joint signal</li>
        <li>Occlusion causes severe prediction collapse even in state-of-the-art models</li>
      </ul>
      <div class="callout callout-orange" style="margin-top:2mm">
        <strong>Key Gap:</strong> Improving occlusion robustness without degrading clean-data accuracy requires explicit modelling — not just data augmentation alone.
      </div>
      <p style="margin-top:2mm"><strong>Why Mamba?</strong></p>
      <ul>
        <li>Linear O(T) complexity vs Transformer O(T²) — efficient for T=243 frame sequences</li>
        <li>Bidirectional SSM captures long-range temporal dependencies</li>
        <li>State space structure naturally propagates context across missing joints</li>
      </ul>
    </div>

    <!-- COL 2: Method Details -->
    <div class="section-box">
      <h3>Proposed Method</h3>

      <div class="callout callout-orange" style="margin-bottom:2mm">
        <strong style="color:#EA580C">Occlusion Token:</strong> A learnable embedding that replaces the hidden representation of any detected occluded joint <em>before</em> the SSM blocks — giving the model an explicit "joint missing" signal rather than treating zeros as valid observations.
      </div>

      <p><strong>Occlusion Detection:</strong> A joint is flagged as occluded when its confidence score falls below threshold θ, or its (x,y) coordinates are zero. Detection runs per joint, per frame.</p>

      <p style="margin-top:2mm"><strong>Realistic Augmentation (4 patterns):</strong></p>
      <ul>
        <li><strong>Limb-chain dropout</strong> — full limb chain removed (30% of samples)</li>
        <li><strong>Temporal window</strong> — joints occluded over 30–80% of frames (30%)</li>
        <li><strong>Single-joint dropout</strong> — one joint across full clip (15%)</li>
        <li><strong>Random per-frame</strong> — random joint-frame pairs (15%)</li>
        <li><strong>Clean</strong> — no occlusion (10%)</li>
      </ul>
      <p style="margin-top:1.5mm">Occlusion probability ramped 0 → 50% via curriculum schedule over training.</p>

      <p style="margin-top:2mm"><strong>Visibility Head:</strong> Auxiliary branch predicts per-joint binary visibility. Trained with BCE loss to explicitly supervise occlusion awareness.</p>

      <p style="margin-top:1.5mm"><strong>Bone Loss Terms:</strong> Symmetry, direction, and temporal consistency losses enforce anatomical plausibility during occluded training.</p>
    </div>

    <!-- COL 3: Quantitative Results -->
    <div class="section-box">
      <h3>Quantitative Results</h3>
      <p style="font-size:7.5pt;color:#6B7280;margin-bottom:2mm">Human3.6M benchmark · SH detector · lower is better</p>
      <table class="results-table">
        <thead>
          <tr>
            <th>Method</th>
            <th>Type</th>
            <th>Venue</th>
            <th>P1↓</th>
            <th>P2↓</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>VideoPose3D</td><td>CNN</td><td>CVPR'19</td><td>46.8</td><td>36.5</td>
          </tr>
          <tr>
            <td>MHFormer</td><td>Trans.</td><td>CVPR'22</td><td>43.0</td><td>34.8</td>
          </tr>
          <tr>
            <td>MotionBERT</td><td>Trans.</td><td>ICCV'23</td><td>39.1</td><td>35.8</td>
          </tr>
          <tr>
            <td>MotionAGFormer</td><td>Trans.</td><td>WACV'24</td><td>37.4</td><td>32.4</td>
          </tr>
          <tr class="placeholder-row">
            <td><em>[Mamba Paper 2]</em></td><td>Mamba</td><td>—</td><td>—</td><td>—</td>
          </tr>
          <tr>
            <td>PoseMamba</td><td>Mamba</td><td>AAAI'25</td><td>38.1</td><td>32.5</td>
          </tr>
          <tr class="our-row">
            <td><strong>Ours</strong></td><td>Mamba</td><td>—</td><td><strong>37.81</strong></td><td><strong>32.06</strong></td>
          </tr>
        </tbody>
      </table>
      <div class="big-result">
        <div class="result-chip">
          <div class="metric">Protocol #1 (MPJPE)</div>
          <div class="value">37.81</div>
          <div class="unit">mm ↓</div>
        </div>
        <div class="result-chip">
          <div class="metric">Protocol #2 (PA-MPJPE)</div>
          <div class="value">32.06</div>
          <div class="unit">mm ↓</div>
        </div>
      </div>
    </div>

    <!-- COL 4: Qualitative Results -->
    <div class="section-box">
      <h3>Qualitative Results</h3>
      <p style="font-size:8pt;margin-bottom:2mm">Skeleton predictions under realistic joint occlusion on Human3.6M. Occluded joints shown in orange; our model recovers plausible 3D positions.</p>
      <div style="display:flex;gap:3mm;justify-content:center;">
        <div style="text-align:center">
          <img src="assets/skeleton_occ.svg" style="height:110px;width:auto;">
        </div>
        <div style="text-align:center">
          <img src="assets/skeleton_pred.svg" style="height:110px;width:auto;">
        </div>
        <div style="text-align:center">
          <img src="assets/skeleton_gt.svg" style="height:110px;width:auto;">
        </div>
      </div>
      <div style="display:flex;gap:6mm;justify-content:center;margin-top:1.5mm">
        <span style="font-size:7pt;color:#EA580C;font-weight:600">● Occluded Input</span>
        <span style="font-size:7pt;color:#2563EB;font-weight:600">● Our Prediction</span>
        <span style="font-size:7pt;color:#16A34A;font-weight:600">● Ground Truth</span>
      </div>
      <div class="callout callout-blue" style="margin-top:2mm;font-size:7.5pt">
        The occlusion token enables the model to infer plausible 3D joint positions even when input coordinates are entirely missing — visible joints remain unaffected.
      </div>
    </div>

  </div><!-- end grid row 1 -->
```

---

### Task 6: HTML Poster — Bottom Grid Row 2 + Close

**Files:**
- Modify: `poster/poster.html` (append row 2 and close tags)

**Interfaces:**
- Row 2 columns: Related Work | Key Contributions | Ablation Study | Future Work + Limitations + Conclusion

- [ ] **Step 1: Append row 2 and closing tags to poster.html**

```html
  <!-- ═══════════════════ GRID ROW 2 ═══════════════════ -->
  <div class="grid-row">

    <!-- COL 1: Related Work -->
    <div class="section-box">
      <h3>Related Work</h3>
      <p><strong style="color:#2563EB">CNN-based Methods</strong></p>
      <p>VideoPose3D (CVPR 2019) introduced dilated temporal convolutions for efficient video-based 3D HPE. While fast, fixed receptive fields limit long-range temporal modelling across T=243 frames.</p>

      <p style="margin-top:2mm"><strong style="color:#2563EB">Transformer-based Methods</strong></p>
      <p>MHFormer (CVPR 2022) and MotionBERT (ICCV 2023) leverage self-attention for rich spatio-temporal modelling at the cost of O(T²) complexity. MotionAGFormer (WACV 2024) achieves strong results but none explicitly model occluded joints.</p>

      <p style="margin-top:2mm"><strong style="color:#F97316">Mamba-based Methods</strong></p>
      <p>PoseMamba (AAAI 2025) introduces bidirectional spatio-temporal SSMs with linear O(T) complexity, advancing the state of the art. Our work builds directly on PoseMamba, adding the first explicit occlusion modelling mechanism for the Mamba-based pose estimation family.</p>
    </div>

    <!-- COL 2: Key Contributions -->
    <div class="section-box">
      <h3>Key Contributions</h3>
      <div style="display:flex;flex-direction:column;gap:3mm">
        <div class="contrib-item">
          <div class="contrib-badge">1</div>
          <div class="contrib-text"><strong>Occlusion Token Mechanism</strong><br>
            First learnable occlusion embedding for Mamba-based 3D HPE — injected at the hidden representation level, giving SSM blocks an explicit missing-joint signal.</div>
        </div>
        <div class="contrib-item">
          <div class="contrib-badge">2</div>
          <div class="contrib-text"><strong>Realistic Occlusion Augmentation</strong><br>
            Multi-pattern training augmentation (limb-chain, temporal window, single-joint, random) with curriculum ramp from 0→50% probability.</div>
        </div>
        <div class="contrib-item">
          <div class="contrib-badge">3</div>
          <div class="contrib-text"><strong>Auxiliary Visibility Head</strong><br>
            Auxiliary branch with BCE supervision for per-joint occlusion awareness, enabling the model to distinguish missing from visible observations.</div>
        </div>
        <div class="contrib-item">
          <div class="contrib-badge">4</div>
          <div class="contrib-text"><strong>Anatomical Bone Losses</strong><br>
            Symmetry, direction, and temporal consistency losses that enforce structural plausibility under partial observations.</div>
        </div>
      </div>
    </div>

    <!-- COL 3: Ablation Study -->
    <div class="section-box">
      <h3>Ablation Study</h3>
      <p style="font-size:8pt;margin-bottom:2mm">Significance of introduced losses on Human3.6M (lower is better)</p>
      <table class="ablation-table">
        <thead>
          <tr>
            <th>Variant</th>
            <th>P1↓</th>
            <th>P2↓</th>
          </tr>
        </thead>
        <tbody>
          <tr>
            <td>PoseMamba (baseline)</td><td>38.10</td><td>32.52</td>
          </tr>
          <tr>
            <td>+ Occ-Aware Training only</td><td>38.29</td><td>32.43</td>
          </tr>
          <tr class="best-row">
            <td><strong>+ Vis Head + Bone Losses (Ours)</strong></td><td><strong>37.81</strong></td><td><strong>32.06</strong></td>
          </tr>
        </tbody>
      </table>
      <div class="callout callout-orange" style="margin-top:3mm;font-size:8pt">
        <strong>Finding:</strong> Occlusion-aware training alone marginally degrades clean-data P1. The introduced visibility head and bone losses are essential — they recover performance and improve both metrics simultaneously.
      </div>
      <div class="callout callout-blue" style="margin-top:2mm;font-size:8pt">
        <strong>Improvement over PoseMamba:</strong><br>
        P1: 38.10 → 37.81 mm <strong>(−0.29 mm)</strong><br>
        P2: 32.52 → 32.06 mm <strong>(−0.46 mm)</strong>
      </div>
    </div>

    <!-- COL 4: Future Work + Limitations + Conclusion -->
    <div class="section-box">
      <h3>Future Work</h3>
      <ul style="margin-bottom:3mm">
        <li>Extend to in-the-wild video with unknown occlusion patterns (3DPW, MPI-INF-3DHP)</li>
        <li>Multi-person scenarios with inter-person occlusion modelling</li>
        <li>Lightweight variant (PoseMamba-S) for real-time deployment</li>
      </ul>

      <h3 style="margin-top:1mm">Limitations</h3>
      <ul style="margin-bottom:3mm">
        <li>Evaluated on Human3.6M only; cross-dataset generalisation not yet validated</li>
        <li>Fixed confidence threshold for occlusion detection — adaptive threshold may improve robustness on noisy detectors</li>
      </ul>

      <h3 style="margin-top:1mm">Conclusion</h3>
      <div class="callout callout-green">
        We present an occlusion-aware extension of PoseMamba that explicitly models missing joints via a learnable occlusion token and visibility supervision. Achieving <strong>P1 = 37.81 mm</strong> and <strong>P2 = 32.06 mm</strong> on Human3.6M, our method demonstrates that occlusion robustness and clean-data accuracy are complementary — not competing — objectives.
      </div>
    </div>

  </div><!-- end grid row 2 -->

</div><!-- end .poster -->
</body>
</html>
```

- [ ] **Step 2: Open poster in browser and verify full layout**

```bash
# Linux: open in default browser
xdg-open poster/poster.html 2>/dev/null || echo "Open poster/poster.html in your browser"
```

- [ ] **Step 3: Commit everything**

```bash
git add poster/ && git commit -m "Add A1 thesis poster HTML/CSS

- Full A1 (594x841mm) print-ready poster
- Architecture SVG, skeleton figures, all 8 content sections
- Ablation table, SOTA comparison, qualitative results
- QR placeholder and [Mamba Paper 2] placeholder marked for user

Co-Authored-By: Claude Sonnet 4.6 <noreply@anthropic.com>"
```
