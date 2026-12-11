"""
Lesion volume statistics (cm³) for the Yale brain-metastases dataset.

Volumes are computed directly from the lesion trajectory segmentations:
    volume [cm³] = (number of voxels with the lesion label) * voxel volume [mm³] / 1000
The voxel volume comes from the registered space the trajectories live in
(header zooms of trajectory.nii.gz). This avoids relying on the stored log-sizes,
whose unit is not known.

Two analyses are computed:
  1. "all_lesions":      every lesion trajectory in the dataset, all scans.
  2. "growing_6_scans":  the subset used for training,
                         cache_lesion_trajectories_from_n_scans(n_scans=6, only_growing=True),
                         restricted to the growth-phase scans of each trajectory.

Scans where the lesion is absent (0 voxels) are excluded.

Outputs (next to this script):
  - lesion_size_statistics.json   statistics for both analyses
  - lesion_size_table.tex         LaTeX table (booktabs) for the paper
  - hist_all_lesions.png          histogram, all lesions
  - hist_growing_6_scans.png      histogram, growth-phase subset
  - hist_overlay.png              both histograms overlaid (density)

Run from the repository root:
    python experiments/17_lesion_size_statistics/lesion_size_statistics.py
"""

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO_ROOT)

from utils.mri_dataloader import MRI_Dataloader  # noqa: E402

OUT_DIR = os.path.dirname(os.path.abspath(__file__))
N_BINS = 80


class VolumeCache:
    """Reads each scan's trajectory segmentation once and returns per-label volumes in cm³."""

    def __init__(self, dataloader):
        self.dataloader = dataloader
        self._samples_by_patient = {}
        self._label_counts = {}     # (patient_id, date) -> (bincount of labels, voxel volume mm³)
        self.voxel_volumes_seen = set()  # distinct voxel volumes encountered (for logging)

    def _sample(self, patient_id, date):
        if patient_id not in self._samples_by_patient:
            samples = self.dataloader.find_by_patient_id(patient_id)
            self._samples_by_patient[patient_id] = {s.date: s for s in samples}
        return self._samples_by_patient[patient_id][date]

    def _counts(self, patient_id, date):
        """(label bincount, voxel volume in mm³) for one scan, read once and cached."""
        key = (patient_id, date)
        if key not in self._label_counts:
            sample = self._sample(patient_id, date)
            img = nib.load(sample.lesion_trajectory_path)
            # voxel volume from the affine (per scan; spacing can differ between scans)
            voxel_mm3 = float(np.abs(np.linalg.det(img.affine[:3, :3])))
            self.voxel_volumes_seen.add(round(voxel_mm3, 4))
            seg = np.asarray(img.dataobj).astype(np.int64)
            self._label_counts[key] = (np.bincount(seg.ravel()), voxel_mm3)
        return self._label_counts[key]

    def volumes_cm3(self, trj, indices=None):
        """Volumes (cm³) of trj's label for each scan (optionally only the given indices)."""
        # trj.sizes is indexed by trj.dates (same length); allowed_dates may be a subset.
        dates = trj.dates
        idxs = range(len(trj.sizes)) if indices is None else indices
        out = []
        for i in idxs:
            counts, voxel_mm3 = self._counts(trj.patient_id, dates[i])
            n_vox = int(counts[trj.label_id]) if trj.label_id < len(counts) else 0
            out.append(n_vox * voxel_mm3 / 1000.0)
        return np.asarray(out, dtype=float)


def collect_all_volumes(dataloader, cache):
    per_lesion = []
    for trj in dataloader.iterate_trajectories(enable_tqdm=True):
        v = cache.volumes_cm3(trj)
        v = v[v > 0]
        if v.size:
            per_lesion.append(v)
    return per_lesion


def collect_growing_volumes(dataloader, cache, n_scans=6, only_growing=True):
    """Same selection as train_ode.py; growth-phase scans only."""
    dataloader.cache_lesion_trajectories_from_n_scans(n_scans=n_scans, only_growing=only_growing)
    per_lesion = []
    for trj in dataloader.cache_lesion_trajectories:
        _, _, sample_ids = trj.extract_growth_phase(trj.sizes)
        v = cache.volumes_cm3(trj, indices=list(sample_ids))
        v = v[v > 0]
        if v.size:
            per_lesion.append(v)
    return per_lesion


def summarize(per_lesion):
    values = np.concatenate(per_lesion)
    q1, med, q3 = np.percentile(values, [25, 50, 75])
    return {
        "n_lesions": len(per_lesion),
        "n_scans": int(values.size),
        "min": float(values.min()),
        "q1": float(q1),
        "median": float(med),
        "q3": float(q3),
        "iqr": float(q3 - q1),
        "max": float(values.max()),
        "mean": float(values.mean()),
        "std": float(values.std(ddof=1)) if values.size > 1 else 0.0,
        "unit": "cm3",
    }, values


def log_bins(*arrays):
    lo = min(a.min() for a in arrays)
    hi = max(a.max() for a in arrays)
    return np.logspace(np.log10(lo), np.log10(hi), N_BINS + 1)


def plot_histogram(values, title, path):
    fig, ax = plt.subplots(figsize=(8, 5))
    bins = log_bins(values)
    ax.hist(values, bins=bins, color="#4C72B0", edgecolor="white")
    ax.set_xscale("log")
    ax.set_xlabel("Lesion volume [cm³]")
    ax.set_ylabel("Number of scans")
    ax.set_title(f"{title}  (n = {values.size} scans)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_overlay(values_all, values_grow, path):
    fig, ax = plt.subplots(figsize=(9, 5.5))
    bins = log_bins(values_all, values_grow)
    ax.hist(values_all, bins=bins, density=True, alpha=0.5, color="#4C72B0",
            label=f"All lesions (n = {values_all.size} scans)")
    ax.hist(values_grow, bins=bins, density=True, alpha=0.5, color="#DD8452",
            label=f"Growing, ≥ 6 scans (n = {values_grow.size} scans)")
    ax.set_xscale("log")
    ax.set_xlabel("Lesion volume [cm³]")
    ax.set_ylabel("Density")
    ax.set_title("Lesion volume distribution")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def latex_table(results):
    labels = {
        "all_lesions": "All lesions",
        "growing_6_scans": "Growing, $\\geq 6$ scans",
    }
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        "\\caption{Lesion volume statistics (cm$^3$) for the Yale dataset, computed from the lesion segmentations.}",
        "\\label{tab:lesion_size_statistics}",
        "\\begin{tabular}{lrrrrrr}",
        "\\toprule",
        "Setting & Lesions & Scans & Min & Q1 & Median & Q3 & Max \\\\",
        "\\midrule",
    ]
    for key in ("all_lesions", "growing_6_scans"):
        r = results[key]
        lines.append(
            f"{labels[key]} & {r['n_lesions']} & {r['n_scans']} & "
            f"{r['min']:.3g} & {r['q1']:.3g} & {r['median']:.3g} & {r['q3']:.3g} & {r['max']:.3g} \\\\"
        )
    lines += ["\\bottomrule", "\\end{tabular}", "\\end{table}", ""]
    return "\n".join(lines)


def main():
    dataloader = MRI_Dataloader()
    cache = VolumeCache(dataloader)

    print("Analysis 1: all lesions")
    stats_all, values_all = summarize(collect_all_volumes(dataloader, cache))

    print("Analysis 2: growing lesions, n_scans=6")
    stats_grow, values_grow = summarize(collect_growing_volumes(dataloader, cache, 6, True))

    voxel_volumes = sorted(cache.voxel_volumes_seen)
    print(f"Distinct voxel volumes (mm³): {voxel_volumes[:10]}{' ...' if len(voxel_volumes) > 10 else ''}")
    results = {
        "all_lesions": stats_all,
        "growing_6_scans": stats_grow,
        "voxel_volumes_mm3_seen": voxel_volumes,
    }

    with open(os.path.join(OUT_DIR, "lesion_size_statistics.json"), "w") as f:
        json.dump(results, f, indent=2)
    with open(os.path.join(OUT_DIR, "lesion_size_table.tex"), "w") as f:
        f.write(latex_table(results))

    plot_histogram(values_all, "All lesions", os.path.join(OUT_DIR, "hist_all_lesions.png"))
    plot_histogram(values_grow, "Growing lesions (n_scans ≥ 6)",
                   os.path.join(OUT_DIR, "hist_growing_6_scans.png"))
    plot_overlay(values_all, values_grow, os.path.join(OUT_DIR, "hist_overlay.png"))

    for key in ("all_lesions", "growing_6_scans"):
        print(key, json.dumps(results[key], indent=2))


if __name__ == "__main__":
    main()
