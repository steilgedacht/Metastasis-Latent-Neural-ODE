"""Copy-last-scan baseline as a model with the usual model(coords, patient_idx) interface.

At time t (days since the lesion's first scan, as in all datasets) the
prediction is the mask of the most recent TRAINING scan at or before t; before
the first scan it is the first scan. Validation scans (extrapolation dates and
the interpolation scan, utils/dataloader_point_lstm.training_dates) are never
copied, so

    extrapolation target -> mask of the last training scan
    interpolation target -> mask of the training scan just before it

which is the "last_scan" baseline of validation_arena.py (dilation with growth
rate 0). Because it is a regular model, train_dilation.py can validate and plot
it like the dilation models.

Continuous_Dilation_Model grows that copied scan continuously in millimetres:
every point within rate_mm_per_day * (t - day of the copied scan) of the lesion
is predicted positive (Euclidean distance in physical units). The voxel-step
dilation (binary_dilation with round(days * voxel_rate) iterations) of the
older models rounds most targets to 0 steps and grows 5 mm along z per step
on 0.45 x 0.45 x 5 mm scans; this version has neither problem.
"""
import functools
import json
from datetime import datetime

import numpy as np
import torch
import torch.nn as nn
from scipy.ndimage import distance_transform_edt
from tqdm import tqdm

from .dataloader_point_lstm import load_validation_samples, training_dates
from .paths import DatasetPaths


def _day_numbers(trj, dates):
    """Days since the trajectory's first allowed date (load_labels_for_inr's time)."""
    allowed = trj.allowed_dates if hasattr(trj, "allowed_dates") else trj.dates
    first = datetime.strptime(str(allowed[0]), "%Y-%m-%d")
    return [(datetime.strptime(str(d), "%Y-%m-%d") - first).days for d in dates]


class Last_Scan_Model(nn.Module):
    def __init__(self, trajectories, **_unused):
        super().__init__()
        self.dummy_param = nn.Parameter(torch.zeros(1))  # train scripts expect parameters
        with open(DatasetPaths().patient_to_idx(), "r") as f:
            self.patient_to_idx = json.load(f)
        validation_samples = load_validation_samples()

        self.trajectories_map = {}
        self.training_scans = {}  # lesion id -> [(day, date)] sorted by day
        print("Collecting the training scans per lesion trajectory...")
        unique = {(t.patient_id, t.label_id): t for t in trajectories}.values()
        for trj in tqdm(list(unique)):
            key = int(self.patient_to_idx[trj.patient_id]) * 100 + int(trj.label_id)
            dates = [str(d) for d in training_dates(trj, validation_samples)]
            if not dates:
                continue
            self.trajectories_map[key] = trj
            self.training_scans[key] = sorted(zip(_day_numbers(trj, dates), dates))

    def scan_for_time(self, key, day):
        """Date of the training scan copied at ``day``."""
        scans = self.training_scans[key]
        earlier = [date for scan_day, date in scans if scan_day <= day + 0.5]
        return earlier[-1] if earlier else scans[0][1]

    @functools.lru_cache(maxsize=32)
    def _load_scan(self, key, date):
        trj = self.trajectories_map[key]
        packed, affine = trj.load_labels_for_inr(selected_date=date, absolute_day_number=True, affine=True)
        labels = packed[0] if isinstance(packed, tuple) else packed
        return torch.from_numpy((np.asarray(labels) > 0.5).astype(np.uint8)), np.asarray(affine, dtype=np.float64)

    def _voxel_indices(self, coords_xyz, shape, affine):
        """Model coordinates ((physical - volume centre) / 100) -> voxel indices [N, 3]."""
        device, dtype = coords_xyz.device, coords_xyz.dtype
        center_voxel = (np.asarray(shape) - 1) / 2.0
        center_phys = affine[:3, :3] @ center_voxel + affine[:3, 3]
        physical = coords_xyz * 100.0 + torch.tensor(center_phys, device=device, dtype=dtype)
        ones = torch.ones((len(coords_xyz), 1), device=device, dtype=dtype)
        inverse = torch.tensor(np.linalg.inv(affine), device=device, dtype=dtype)
        return torch.round(torch.cat([physical, ones], dim=-1) @ inverse.T)[:, :3].long()

    def _predict_voxels(self, key, date, scan_day, day, voxels, inside):
        """Boolean prediction at ``voxels[inside]``: the copied mask."""
        mask, _ = self._load_scan(key, date)
        mask = mask.to(voxels.device)
        return mask[voxels[inside, 0], voxels[inside, 1], voxels[inside, 2]].bool()

    def forward(self, x, patient_idx):
        """x: [B, N, 4] (x, y, z, t), patient_idx: [B] -> logits [B, N, 1] (+-15)."""
        device = x.device
        batch_size, num_samples, _ = x.shape
        out = torch.zeros(batch_size, num_samples, 1, device=device)

        for b in range(batch_size):
            key = int(patient_idx[b].item())
            day = float(x[b, 0, 3].item())
            date = self.scan_for_time(key, day)
            scan_day = dict((d, sd) for sd, d in self.training_scans[key])[date]
            mask, affine = self._load_scan(key, date)
            voxels = self._voxel_indices(x[b, :, :3], mask.shape, affine)
            shape = torch.tensor(mask.shape, device=device)
            inside = ((voxels >= 0) & (voxels < shape)).all(dim=-1)
            values = torch.zeros(num_samples, dtype=torch.bool, device=device)
            values[inside] = self._predict_voxels(key, date, scan_day, day, voxels, inside)
            out[b, :, 0] = torch.where(values, 15.0, -15.0)
        return out


def equivalent_radius_mm(mask, affine):
    """Radius of the sphere with the lesion's physical volume (mm)."""
    mask = mask.numpy() if isinstance(mask, torch.Tensor) else np.asarray(mask)
    voxel_mm3 = float(abs(np.linalg.det(np.asarray(affine)[:3, :3])))
    volume_mm3 = float(np.count_nonzero(mask)) * voxel_mm3
    return (3.0 * volume_mm3 / (4.0 * np.pi)) ** (1.0 / 3.0)


def calculate_lesion_growth_rate_mm(trj, dates):
    """Equivalent-sphere radius growth (mm/day) between the first and last of
    ``dates``; shrinking -> 0. Shared by Continuous_Dilation_Model and the
    dilation baselines of validation_arena.py."""
    dates = [str(d) for d in dates]
    if len(dates) < 2:
        return 0.0
    (mask0, day0), affine0 = trj.load_labels_for_inr(selected_date=dates[0], absolute_day_number=True, affine=True)
    (mask1, day1), affine1 = trj.load_labels_for_inr(selected_date=dates[-1], absolute_day_number=True, affine=True)
    r0 = equivalent_radius_mm(np.asarray(mask0) > 0.5, affine0)
    r1 = equivalent_radius_mm(np.asarray(mask1) > 0.5, affine1)
    return max(0.0, (r1 - r0) / max(1.0, float(day1) - float(day0)))


def dilate_mm(mask, affine, growth_mm):
    """All voxels within ``growth_mm`` (physical Euclidean distance) of ``mask``."""
    mask = np.asarray(mask, dtype=bool)
    if growth_mm <= 0 or not mask.any():
        return mask
    spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
    return distance_transform_edt(~mask, sampling=spacing) <= growth_mm


class Continuous_Dilation_Model(Last_Scan_Model):
    """Copied training scan grown continuously by rate_mm_per_day * elapsed days.

    rate="lesion": each lesion's own rate, from its first and last training
    scan (equivalent-sphere radius in mm per day, negative growth -> 0).
    rate="global": the mean of those lesion rates (as validation_arena.py).
    """

    def __init__(self, trajectories, rate="lesion", **_unused):
        super().__init__(trajectories)
        if rate not in ("lesion", "global"):
            raise ValueError("rate must be 'lesion' or 'global'")
        self.rate_mode = rate
        self.lesion_rates_mm_per_day = {}
        print("Estimating growth rates (mm/day) from the training scans...")
        for key, scans in tqdm(self.training_scans.items()):
            self.lesion_rates_mm_per_day[key] = calculate_lesion_growth_rate_mm(
                self.trajectories_map[key], [date for _, date in scans]
            )
        self.global_rate_mm_per_day = float(np.mean(list(self.lesion_rates_mm_per_day.values())))
        print(f"Global rate {self.global_rate_mm_per_day:.4f} mm/day, lesion rates: median "
              f"{np.median(list(self.lesion_rates_mm_per_day.values())):.4f} mm/day")

    def rate_for(self, key):
        return self.global_rate_mm_per_day if self.rate_mode == "global" else self.lesion_rates_mm_per_day[key]

    @functools.lru_cache(maxsize=8)
    def _distance_mm(self, key, date):
        """Distance (mm) of every voxel to the copied lesion (0 inside)."""
        mask, affine = self._load_scan(key, date)
        spacing = np.linalg.norm(np.asarray(affine)[:3, :3], axis=0)
        distance = distance_transform_edt(~mask.numpy().astype(bool), sampling=spacing)
        return torch.from_numpy(distance.astype(np.float32))

    def _predict_voxels(self, key, date, scan_day, day, voxels, inside):
        growth_mm = self.rate_for(key) * max(0.0, day - scan_day)
        if growth_mm <= 0:
            return super()._predict_voxels(key, date, scan_day, day, voxels, inside)
        distance = self._distance_mm(key, date).to(voxels.device)
        return distance[voxels[inside, 0], voxels[inside, 1], voxels[inside, 2]] <= growth_mm
