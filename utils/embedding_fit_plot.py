"""Prediction-vs-label figure of a fitted new-lesion embedding.

Predicts every scan of the lesion (also the scans outside the growth phase,
which are not fitted) on the scan's own voxel grid in a crop around all label
masks, and draws

    top     label and prediction volume over time (fitted scans shaded)
    rows    one per scan: maximum projection along each voxel axis,
            grey = predicted and labelled, blue = label only (missed),
            orange = prediction only; dashed = region-prior box, if any

Used by node_embedding_convergence.py (one figure per case) and by
experiments/13_further_dataset/plot_embedding_fit.py (a single lesion).
Call it while the case's region-prior box is set on the model.
"""

import os
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch, Rectangle
import nibabel as nib
import numpy as np
import torch

from .new_lesion_fit import lesion_dates

# white = nothing, grey = both, blue = label only, orange = prediction only
OVERLAY = ListedColormap(["#ffffff", "#5f5f5f", "#2a78d6", "#eb6834"])
LABEL_COLOR, PREDICTION_COLOR, BOTH_COLOR = "#2a78d6", "#eb6834", "#5f5f5f"


def _embedding_override(model, embedding):
    from validation_arena import _embedding_override as override
    return override(model, embedding)


def load_scan(trajectory, date):
    """Label mask, affine and model time (days since the first growth scan) of any scan."""
    path = os.path.join(*trajectory.path.split(os.path.sep)[:-1] + [date, "trajectory.nii.gz"])
    image = nib.load(path)
    mask = np.asarray(image.get_fdata()) == trajectory.label_id
    first = datetime.strptime(lesion_dates(trajectory)[0], "%Y-%m-%d")
    days = (datetime.strptime(date, "%Y-%m-%d") - first).days
    return mask, np.asarray(image.affine, dtype=np.float64), float(days)


def _volume_center(affine, shape):
    return affine[:3, :3] @ ((np.asarray(shape, dtype=np.float64) - 1) / 2) + affine[:3, 3]


@torch.no_grad()
def predict_crop(model, idx, embedding, affine, shape, crop, time, chunk_size, device):
    """Probability on the voxel grid inside ``crop`` (slices), same coordinates as the dataloader."""
    ranges = [np.arange(s.start, s.stop) for s in crop]
    ijk = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float64)
    xyz = ((ijk @ affine[:3, :3].T + affine[:3, 3]) - _volume_center(affine, shape)) / 100.0
    coords = np.concatenate([xyz, np.full((len(xyz), 1), time)], axis=1).astype(np.float32)
    patient = torch.tensor([idx], dtype=torch.long, device=device)
    out = np.empty(len(coords), dtype=np.float32)
    hook = _embedding_override(model, embedding.detach())
    try:
        for start in range(0, len(coords), chunk_size):
            chunk = torch.from_numpy(coords[start:start + chunk_size]).unsqueeze(0).to(device)
            out[start:start + chunk_size] = torch.sigmoid(model(chunk, patient)).reshape(-1).cpu().numpy()
    finally:
        hook.remove()
    return out.reshape([len(r) for r in ranges])


def box_in_voxels(box, affine, shape):
    """Region-prior box (model coordinates) -> (lo, hi) voxel indices."""
    inverse = np.linalg.inv(affine)
    corners = np.array([[x, y, z] for x in (box[0], box[3]) for y in (box[1], box[4]) for z in (box[2], box[5])])
    voxels = (corners * 100.0 + _volume_center(affine, shape)) @ inverse[:3, :3].T + inverse[:3, 3]
    return voxels.min(axis=0), voxels.max(axis=0)


def predict_scans(model, idx, embedding, trajectory, box, chunk_size, device, margin_mm=12,
                  threshold=0.5):
    """Predict all scans of ``trajectory``; returns (rows, crop, shape)."""
    dates = [str(d) for d in trajectory.dates]
    scans = {d: load_scan(trajectory, d) for d in dates}
    shape = next(iter(scans.values()))[0].shape
    positive = np.argwhere(np.any([m for m, _, _ in scans.values()], axis=0))
    if len(positive):
        lo, hi = positive.min(axis=0), positive.max(axis=0) + 1
    else:
        lo, hi = np.zeros(3, int), np.asarray(shape)
    if box is not None:
        b_lo, b_hi = box_in_voxels(box, scans[dates[0]][1], shape)
        lo = np.minimum(lo, np.floor(b_lo).astype(int))
        hi = np.maximum(hi, np.ceil(b_hi).astype(int) + 1)
    spacing = np.linalg.norm(scans[dates[0]][1][:3, :3], axis=0)
    margin = np.ceil(margin_mm / spacing).astype(int)
    crop = tuple(slice(max(0, int(l) - m), min(s, int(h) + m))
                 for l, h, m, s in zip(lo, hi, margin, shape))

    was_training = model.training
    model.eval()
    rows = []
    try:
        for date in dates:
            mask, affine, time = scans[date]
            probability = predict_crop(model, idx, embedding, affine, shape, crop, time,
                                       chunk_size, device)
            label, pred = mask[crop], probability >= threshold
            voxel_ml = abs(np.linalg.det(affine[:3, :3])) / 1000.0
            rows.append(dict(
                date=date, time=time, label=label, pred=pred, affine=affine,
                label_ml=float(label.sum() * voxel_ml), pred_ml=float(pred.sum() * voxel_ml),
                dice=float(2 * (label & pred).sum() / max(label.sum() + pred.sum(), 1)),
                max_prob=float(probability.max()),
            ))
    finally:
        model.train(was_training)
    return rows, crop, shape


def _status(date, fitted_dates, scored_dates):
    if date in fitted_dates:
        return "fitted" + (", scored" if date in scored_dates else "")
    return "held out, scored" if date in scored_dates else "not fitted"


def plot_rows(path, title, rows, fitted_dates, crop, box, shape, scored_dates=()):
    fitted_dates, scored_dates = set(fitted_dates), set(scored_dates)
    n = len(rows)
    height = 2.4 * n + 3.0
    fig = plt.figure(figsize=(9, height))
    # fixed space in inches for the title and the legend, whatever the number of scans
    grid = fig.add_gridspec(n + 1, 3, height_ratios=[1.3] + [1] * n, hspace=0.45, wspace=0.15,
                            top=1 - 1.1 / height, bottom=0.7 / height)
    spacing = np.linalg.norm(rows[0]["affine"][:3, :3], axis=0)  # mm per voxel along i, j, k

    ax = fig.add_subplot(grid[0, :])
    t = [r["time"] for r in rows]
    ax.plot(t, [r["label_ml"] for r in rows], "-o", color=LABEL_COLOR, lw=2, ms=8, label="label")
    ax.plot(t, [r["pred_ml"] for r in rows], "-s", color=PREDICTION_COLOR, lw=2, ms=8, label="prediction")
    for r in rows:
        if r["date"] in fitted_dates:
            ax.axvspan(r["time"] - 4, r["time"] + 4, color="#dddddd", zorder=0)
        elif r["date"] in scored_dates:
            ax.axvline(r["time"], color="#333333", ls=":", lw=1.2, zorder=0)
    ax.set_xlabel("days since first growth scan (grey band = fitted, dotted = held out and scored)")
    ax.set_ylabel("volume in crop [ml]")
    ax.legend(loc="upper left", frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#eeeeee")

    box_vox = box_in_voxels(box, rows[0]["affine"], shape) if box is not None else None
    offset = np.array([s.start for s in crop])
    for row_number, r in enumerate(rows, start=1):
        for axis in range(3):
            a = fig.add_subplot(grid[row_number, axis])
            label, pred = r["label"].any(axis=axis), r["pred"].any(axis=axis)
            code = np.where(label & pred, 1, np.where(label, 2, np.where(pred, 3, 0)))
            keep = [d for d in range(3) if d != axis]
            # physical aspect: anisotropic scans (e.g. 5 mm slices) are not squashed
            a.imshow(code.T, cmap=OVERLAY, vmin=0, vmax=3, origin="lower", interpolation="nearest",
                     aspect=spacing[keep[1]] / spacing[keep[0]])
            if box_vox is not None:
                lo, hi = box_vox[0][keep] - offset[keep], box_vox[1][keep] - offset[keep]
                a.add_patch(Rectangle(lo - 0.5, *(hi - lo), fill=False, ls="--", lw=1, ec="#333333"))
            a.set_xticks([]), a.set_yticks([])
            for spine in a.spines.values():
                spine.set_color("#bbbbbb")
            if row_number == 1:
                a.set_title(f"max projection along {'ijk'[axis]}", fontsize=9)
            if axis == 0:
                status = _status(r["date"], fitted_dates, scored_dates)
                a.set_ylabel(f"{r['date']}\nt={r['time']:+.0f} d, {status}\n"
                             f"label {r['label_ml']:.3f} / pred {r['pred_ml']:.3f} ml\n"
                             f"Dice {r['dice']:.2f}", fontsize=8)

    handles = [Patch(color=BOTH_COLOR, label="both"), Patch(color=LABEL_COLOR, label="label only (missed)"),
               Patch(color=PREDICTION_COLOR, label="prediction only")]
    if box_vox is not None:
        handles.append(Patch(fill=False, ls="--", ec="#333333", label="region-prior box"))
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9,
               bbox_to_anchor=(0.5, 0.1 / height))
    fig.suptitle(title, fontsize=11, y=1 - 0.15 / height)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_prediction_vs_label(path, title, model, idx, embedding, trajectory, fitted_dates, box,
                             chunk_size, device, margin_mm=12, scored_dates=(), threshold=0.5):
    """Predict all scans and write the figure; returns the per-scan rows (without masks)."""
    rows, crop, shape = predict_scans(model, idx, embedding, trajectory, box, chunk_size, device,
                                      margin_mm, threshold)
    plot_rows(path, title, rows, fitted_dates, crop, box, shape, scored_dates)
    return [{k: v for k, v in r.items() if k not in ("label", "pred", "affine")} for r in rows]
