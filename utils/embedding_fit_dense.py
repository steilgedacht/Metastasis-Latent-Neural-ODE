"""Dense fit target and threshold calibration of the new-lesion embedding fit.

Learned in node_embedding_convergence_improvement.py (see its docstring):
the arena's sampled fit target (3000 points per scan, 50 % lesion, BCE with
pos_weight) makes the fit over-predict, most of all for small lesions. The
dense target uses every voxel of a crop around the support masks (+ margin),
with plain BCE + soft Dice; the probability threshold is then calibrated on
the same crops. Only support scans are used, never a held-out scan.

Used by validation_arena.py (INR / NODE embedding fits).
"""

from pathlib import Path

import nibabel as nib
import numpy as np
import torch

# Candidate thresholds of the calibration
THRESHOLDS = np.round(np.concatenate([np.arange(0.05, 0.951, 0.05), [0.97, 0.99, 0.995, 0.999]]), 3)


def _embedding_override(model, embedding):
    from validation_arena import _embedding_override as override  # lazy: no import cycle
    return override(model, embedding)


class DenseSupport:
    """Every voxel of the support scans in one crop: union of the support masks
    + margin_mm, on the scans' own voxel grid, in model coordinates exactly as
    utils/dataloader.py builds them (volume centre, 1 unit = 10 cm, time =
    load_labels_for_inr's day number). Kept on the device."""

    def __init__(self, trajectory, dates, margin_mm, device, time_origin=None):
        """``time_origin`` (a datetime.date): patient-wise model
        (train_ode_patientwise.py). Time is then days since that date (the
        patient's first scan), each scan uses its own affine, and voxels of the
        patient's other labelled lesions are left out of the crop: the model
        predicts them too, so they are neither lesion nor background here."""
        loaded = []
        for date in dates:
            if time_origin is None:
                (labels, time_point), affine = trajectory.load_labels_for_inr(
                    selected_date=str(date), absolute_day_number=True, affine=True
                )
                mask, other = np.asarray(labels) > 0.5, None
            else:
                from datetime import date as _date
                image = nib.load(str(Path(trajectory.path).parent / str(date) / "trajectory.nii.gz"))
                volume, affine = np.asarray(image.dataobj), image.affine
                mask = volume == trajectory.label_id
                other = (volume != 0) & ~mask
                time_point = (_date.fromisoformat(str(date)) - time_origin).days
            loaded.append((str(date), mask, float(time_point),
                           np.asarray(affine, dtype=np.float64), other))
        shape = np.asarray(loaded[0][1].shape)
        positive = np.argwhere(np.any([mask for _, mask, _, _, _ in loaded], axis=0))
        if len(positive) == 0:
            raise ValueError("Support scans contain no lesion voxel.")
        spacing = np.linalg.norm(loaded[0][3][:3, :3], axis=0)
        margin = np.ceil(margin_mm / spacing).astype(int)  # mm -> voxels per axis (Yale: 5 mm slices)
        lo = np.maximum(positive.min(axis=0) - margin, 0)
        hi = np.minimum(positive.max(axis=0) + 1 + margin, shape)
        ranges = [np.arange(l, h) for l, h in zip(lo, hi)]
        ijk = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float64)
        self.scans = []
        for date, mask, time_point, affine, other in loaded:
            center = affine[:3, :3] @ ((shape.astype(np.float64) - 1.0) / 2.0) + affine[:3, 3]
            xyz = (ijk @ affine[:3, :3].T + affine[:3, 3] - center) / 100.0
            coords = np.concatenate([xyz, np.full((len(xyz), 1), time_point)], axis=1)
            labels = mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].reshape(-1)
            if other is not None:
                keep = ~other[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]].reshape(-1)
                coords, labels = coords[keep], labels[keep]
            labels_t = torch.from_numpy(labels.astype(np.float32)).to(device)
            self.scans.append({
                "date": date,
                "coords": torch.from_numpy(coords.astype(np.float32)).to(device),
                "labels": labels_t,
                "positive": torch.nonzero(labels_t > 0.5).reshape(-1),
                "negative": torch.nonzero(labels_t <= 0.5).reshape(-1),
            })
        self.voxels_per_scan = len(ijk)

    @staticmethod
    def step_batch(scan, negatives):
        """All lesion voxels + ``negatives`` random background voxels of one scan,
        weights so that weighted sums estimate sums over the whole crop.
        Returns coords [1, N, 4], labels [1, N], weights [1, N]."""
        negative = scan["negative"]
        if len(negative) > negatives:
            drawn = negative[torch.randperm(len(negative), device=negative.device)[:negatives]]
            negative_weight = len(negative) / negatives
        else:
            drawn, negative_weight = negative, 1.0
        index = torch.cat([scan["positive"], drawn])
        weights = torch.cat([
            torch.ones(len(scan["positive"]), device=index.device),
            torch.full((len(drawn),), float(negative_weight), device=index.device),
        ])
        return (scan["coords"][index].unsqueeze(0), scan["labels"][index].unsqueeze(0),
                weights.unsqueeze(0))


def weighted_bce_dice(logits, labels, weights):
    """Plain BCE (no pos_weight) and soft Dice loss with per-point weights; returns (bce, dice)."""
    logits, labels, weights = logits.reshape(-1), labels.reshape(-1), weights.reshape(-1)
    bce = (weights * torch.nn.functional.binary_cross_entropy_with_logits(
        logits, labels, reduction="none")).sum() / weights.sum()
    probabilities = torch.sigmoid(logits)
    intersection = (weights * probabilities * labels).sum()
    dice = 1.0 - (2.0 * intersection + 1e-6) / (
        (weights * probabilities).sum() + (weights * labels).sum() + 1e-6)
    return bce, dice


@torch.no_grad()
def calibrate_threshold(model, idx, embedding, dense, chunk_size, device):
    """Threshold from THRESHOLDS with the best mean Dice over the dense support
    crops (ties: closest to 0.5), model in eval mode.
    Returns (threshold, its Dice, Dice at 0.5)."""
    was_training = model.training
    model.eval()
    patient = torch.tensor([idx], dtype=torch.long, device=device)
    thresholds = torch.tensor(THRESHOLDS, dtype=torch.float32, device=device)[:, None]
    dice = np.zeros(len(THRESHOLDS))
    hook = _embedding_override(model, embedding.detach())
    try:
        for scan in dense.scans:
            probabilities = torch.cat([
                torch.sigmoid(model(scan["coords"][s:s + chunk_size].unsqueeze(0), patient).reshape(-1))
                for s in range(0, len(scan["coords"]), chunk_size)
            ])
            target = scan["labels"] > 0.5
            predicted = probabilities[None, :] >= thresholds  # [K, N]
            intersection = (predicted & target[None, :]).sum(dim=1).double()
            dice += (2.0 * intersection / (predicted.sum(dim=1) + target.sum()).clamp(min=1)).cpu().numpy()
    finally:
        hook.remove()
        model.train(was_training)
    dice /= len(dense.scans)
    best = np.flatnonzero(dice >= dice.max() - 1e-12)
    best = best[np.argmin(np.abs(THRESHOLDS[best] - 0.5))]
    at_half = dice[int(np.argmin(np.abs(THRESHOLDS - 0.5)))]
    return float(THRESHOLDS[best]), float(dice[best]), float(at_half)
