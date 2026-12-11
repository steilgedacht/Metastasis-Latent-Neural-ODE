"""
Adds real data examples to node_architecture.svg:
  - left of `lesion_idx`:  how the lesion index is built and which lesion it is
  - left of `coords`:      real (x, y, z, t) samples: positives (lesion) and negatives (border)
  - right of `Output`:     the same points highlighted on the lesion, with target values

Sampling and coordinate conversion mirror the training pipeline
(utils/dataloader.py: load_scan / sample_from_scan, utils/dataloader_ode.py).

Output values are the ground-truth targets, not model predictions.

The base diagram is read from git HEAD (the original file), so the script can be re-run.

Run from the repository root:
    python experiments/11_paper/architectures/node_architecture_examples.py
"""

import base64
import io
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import binary_dilation

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
sys.path.insert(0, REPO_ROOT)

from utils.mri_dataloader import MRI_Dataloader  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
SVG_PATH = os.path.join(HERE, "node_architecture.svg")
PATIENT_TO_IDX = os.path.join(REPO_ROOT, "experiments", "05_data_visualizer", "patient_to_idx.json")

PATIENT_ID = None   # chosen automatically in pick_trajectory
LABEL_ID = None
N_POS, N_NEG = 4, 4
DIALATION_ITERATIONS = 5          # as in utils/dataloader.py
SEED = 0

SHIFT = 340                       # horizontal shift of the original diagram
PANEL_B = dict(x=8, y=380, w=300, h=160)   # centred on the coords box (y 430-490)
PANEL_C = dict(x=1800, y=150, w=280, h=180)
VIEW_W, VIEW_H = 2110, 556

PT_POS, PT_NEG = "#C4557A", "#8A8A8A"


TARGET_CM3 = 1.0   # pick a small-to-medium lesion close to this volume


def max_volume_cm3(trj):
    """Largest lesion volume (cm³) over the trainable scans with t > 0."""
    best = 0.0
    for d in trj.allowed_dates:
        (labels, t), affine = trj.load_labels_for_inr(selected_date=d, absolute_day_number=True, affine=True)
        if float(t) <= 0:
            continue
        voxel_mm3 = float(abs(np.linalg.det(affine[:3, :3])))
        best = max(best, labels.sum() * voxel_mm3 / 1000.0)
    return best


def pick_trajectory(dl):
    """Trainable trajectory (>= 3 allowed dates, as required by FourTimepointLesionDataset)
    whose largest volume is closest to TARGET_CM3."""
    best = None
    for trj in dl.iterate_trajectories(enable_tqdm=False):
        if len(getattr(trj, "allowed_dates", [])) < 3:
            continue
        vol = max_volume_cm3(trj)
        if vol <= 0:
            continue
        score = abs(np.log(vol / TARGET_CM3))
        if best is None or score < best[0]:
            best = (score, vol, trj)
    print(f"Selected lesion with max volume {best[1]:.3f} cm³")
    return best[2]


def load_example():
    dl = MRI_Dataloader()
    trj = pick_trajectory(dl)
    global PATIENT_ID, LABEL_ID
    PATIENT_ID, LABEL_ID = trj.patient_id, int(trj.label_id)
    dates = list(trj.allowed_dates if hasattr(trj, "allowed_dates") else trj.dates)

    # largest lesion among the scans with t > 0 (t counts days from the first scan,
    # so the first scan always has t = 0 and would make every example time 0)
    best = None
    for d in dates:
        (labels, t), affine = trj.load_labels_for_inr(selected_date=d, absolute_day_number=True, affine=True)
        n = int(labels.sum())
        if float(t) <= 0:
            continue
        if best is None or n > best["n"]:
            best = dict(date=d, labels=labels.astype(bool), t=float(t), affine=affine, n=n)

    sample = next(s for s in dl.find_by_patient_id(PATIENT_ID) if s.date == best["date"])
    mri = sample.load_mri(zoomed=True)
    with open(PATIENT_TO_IDX) as f:
        patient_to_idx = json.load(f)
    lesion_idx = int(patient_to_idx[PATIENT_ID] * 100 + LABEL_ID)  # as in dataloader.get_embedding_id
    return trj, best, mri, lesion_idx, patient_to_idx[PATIENT_ID]


def sample_points(best):
    """Same rule as sample_from_scan: lesion voxels (pos) and dilation border (neg)."""
    rng = np.random.default_rng(SEED)
    labels, affine = best["labels"], best["affine"]
    border = binary_dilation(labels, iterations=DIALATION_ITERATIONS) & ~labels

    z = int(np.argmax(labels.sum(axis=(0, 1))))      # slice with the largest cross-section
    pos_ij = np.argwhere(labels[:, :, z])
    neg_ij = np.argwhere(border[:, :, z])
    pos_ij = pos_ij[rng.choice(len(pos_ij), N_POS, replace=False)]
    neg_ij = neg_ij[rng.choice(len(neg_ij), N_NEG, replace=False)]

    center_phys = affine[:3, :3] @ ((np.array(labels.shape) - 1) / 2.0) + affine[:3, 3]

    def to_coords(ij, target):
        out = []
        for i, j in ij:
            phys = (affine @ np.array([i, j, z, 1.0]))[:3]
            xyz = (phys - center_phys) / 100.0           # INR units (1 unit = 10 cm)
            out.append(dict(ij=(int(i), int(j)), xyz=xyz, t=best["t"], target=target))
        return out

    pts = to_coords(pos_ij, 1) + to_coords(neg_ij, 0)
    rng.shuffle(pts)
    return z, pts


def fig_to_data_uri(fig, dpi=300):
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def mri_crop(mri_slice, mask_slice, margin=10):
    ys, xs = np.nonzero(mask_slice)
    y0, y1 = max(ys.min() - margin, 0), min(ys.max() + margin, mri_slice.shape[0])
    x0, x1 = max(xs.min() - margin, 0), min(xs.max() + margin, mri_slice.shape[1])
    return slice(y0, y1), slice(x0, x1)


def draw_slice(ax, mri_slice, mask_slice, crop):
    lo, hi = np.percentile(mri_slice, [1, 99.5])
    img = np.clip((mri_slice - lo) / (hi - lo + 1e-8), 0, 1)
    ax.imshow(img[crop], cmap="gray", origin="upper")
    ax.contour(mask_slice[crop].astype(float), levels=[0.5], colors="#C4557A", linewidths=0.8)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def make_panel_b(z, pts, mri, labels):
    crop = mri_crop(mri[:, :, z], labels[:, :, z])
    fig = plt.figure(figsize=(PANEL_B["w"] / 100, PANEL_B["h"] / 100))
    ax = fig.add_axes([0.02, 0.03, 0.56, 0.86])
    draw_slice(ax, mri[:, :, z], labels[:, :, z], crop)
    oy, ox = crop[0].start, crop[1].start
    for p in pts:
        i, j = p["ij"]
        if p["target"] == 1:
            ax.plot(j - ox, i - oy, marker="+", color=PT_POS, ms=7, mew=1.6)
        else:
            ax.plot(j - ox, i - oy, marker="o", mfc=PT_NEG, mec="white", ms=5, mew=0.6)
    fig.text(0.5, 0.97, "coords (B, N, 4)", ha="center", va="top", fontsize=8, weight="bold")
    fig.text(0.62, 0.80, "+  lesion\n●  border", ha="left", va="top", fontsize=5.6, color="#333")

    return fig_to_data_uri(fig)


def make_panel_c(z, pts, mri, labels):
    crop = mri_crop(mri[:, :, z], labels[:, :, z])
    fig = plt.figure(figsize=(PANEL_C["w"] / 100, PANEL_C["h"] / 100))
    ax = fig.add_axes([0.02, 0.03, 0.58, 0.86])
    draw_slice(ax, mri[:, :, z], labels[:, :, z], crop)
    oy, ox = crop[0].start, crop[1].start
    for p in pts:
        i, j = p["ij"]
        color = PT_POS if p["target"] == 1 else PT_NEG
        ax.scatter(j - ox, i - oy, s=60, facecolors=color, edgecolors="black", linewidths=0.8, zorder=5)
    fig.text(0.5, 0.97, "Output (B, N)", ha="center", va="top", fontsize=8, weight="bold")
    fig.text(0.64, 0.80, "+ red: inside\n● grey: outside", ha="left", va="top", fontsize=5.4, color="#333")
    fig.text(0.64, 0.30, f"{sum(p['target'] for p in pts)} of {len(pts)}\npoints inside", ha="left", va="top",
             fontsize=5.2, color="#333")
    return fig_to_data_uri(fig)


def build_svg(base_svg, images, panels):
    head_end = base_svg.index(">") + 1
    body_start = head_end
    body_end = base_svg.rindex("</svg>")
    body = base_svg[body_start:body_end]
    # the original full-size white background would be shifted; drop it and draw a new one
    body = body.replace('<rect x="-16" y="-16" width="1436" height="556" fill="#FFFFFF"/>', "")

    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-16 -16 {VIEW_W + 16} {VIEW_H + 16}" '
            f'width="{VIEW_W + 16}" height="{VIEW_H + 16}" font-family="Roboto, sans-serif" fill="#111">')

    parts = [head,
             f'<rect x="-16" y="-16" width="{VIEW_W + 16}" height="{VIEW_H + 16}" fill="#FFFFFF"/>',
             f'<g transform="translate({SHIFT},0)">{body}</g>']

    for key, p in panels.items():
        parts.append(f'<rect x="{p["x"]}" y="{p["y"]}" width="{p["w"]}" height="{p["h"]}" rx="6" '
                     f'fill="#FFFFFF" stroke="#3A3A3A" stroke-width="0.8"/>')
        parts.append(f'<image x="{p["x"]}" y="{p["y"]}" width="{p["w"]}" height="{p["h"]}" '
                     f'preserveAspectRatio="none" href="{images[key]}"/>')

    # arrows from the examples into / out of the diagram (ah marker from the original defs)
    arrow = 'fill="none" stroke="#222" stroke-width="1.2" marker-end="url(#ah)"'
    parts.append(f'<line x1="{PANEL_B["x"] + PANEL_B["w"]}" y1="460" x2="{SHIFT + 20}" y2="460" {arrow}/>')
    parts.append(f'<line x1="{SHIFT + 1340 + 70}" y1="230" x2="{PANEL_C["x"]}" y2="230" {arrow}/>')
    parts.append("</svg>")
    return "\n".join(parts)


def main():
    base_svg = subprocess.run(
        ["git", "show", f"HEAD:experiments/11_paper/architectures/node_architecture.svg"],
        cwd=REPO_ROOT, capture_output=True, text=True, check=True).stdout

    trj, best, mri, lesion_idx, patient_idx = load_example()
    z, pts = sample_points(best)
    labels = best["labels"]

    images = {
        "b": make_panel_b(z, pts, mri, labels),
        "c": make_panel_c(z, pts, mri, labels),
    }
    panels = {"b": PANEL_B, "c": PANEL_C}
    svg = build_svg(base_svg, images, panels)

    with open(SVG_PATH, "w") as f:
        f.write(svg)
    print(f"Wrote {SVG_PATH}")
    print(f"lesion_idx={lesion_idx} patient={PATIENT_ID} label={LABEL_ID} date={best['date']} "
          f"slice z={z} volume_voxels={best['n']}")
    for p in pts:
        print(p["target"], p["ij"], np.round(p["xyz"], 3).tolist(), p["t"])


if __name__ == "__main__":
    main()
