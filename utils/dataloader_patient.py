"""Patient-wise datasets built on the prepared files of
experiments/12_patient-specific/prepare_yale_patient_wise.py
(data/further_datasets/yale_patient_wise, format described there).

Time is always "days since the patient's first scan" (index.json), in training,
validation and plotting (see patient_first_date).
"""
from datetime import datetime
from functools import lru_cache
import json
from pathlib import Path

import nibabel as nib
import numpy as np
from torch.utils.data import Dataset

from .dataloader import (
    Validation_Extrapolation_LesionDataset,
    Validation_Interpolation_LesionDataset,
    Plotting_LesionDataset,
)
from .paths import DatasetPaths

PATIENT_WISE_ROOT = Path("data/further_datasets/yale_patient_wise")

# Validation protocol -> prepared data (see prepare_yale_patient_wise.py --protocol)
#   lesion:          only the evaluation lesion is hidden on its evaluation scans
#   patient_cutoff:  the patient's scans from the first extrapolation date on and
#                    the interpolation scans are dropped for all lesions
#   lesion_copy_cutoff: the patient as in "lesion", plus one copy (own embedding) per
#                    evaluation lesion, cut at that lesion's evaluation dates; the
#                    lesion is evaluated with the copy's embedding
PATIENT_WISE_ROOTS = {
    "lesion": PATIENT_WISE_ROOT,
    "patient_cutoff": Path("data/further_datasets/yale_patient_wise_cutoff"),
    "lesion_copy_cutoff": Path("data/further_datasets/yale_patient_wise_copy"),
}


def patient_wise_root(validation_protocol="lesion"):
    if validation_protocol not in PATIENT_WISE_ROOTS:
        raise ValueError(
            f"Unknown validation_protocol {validation_protocol!r}, use one of {sorted(PATIENT_WISE_ROOTS)}"
        )
    return str(PATIENT_WISE_ROOTS[validation_protocol])


@lru_cache(maxsize=4)
def load_patient_index(root=str(PATIENT_WISE_ROOT)):
    path = Path(root) / "index.json"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found: run experiments/12_patient-specific/prepare_yale_patient_wise.py"
            " (with --protocol patient_cutoff for the cutoff data)"
        )
    return json.loads(path.read_text())


def _patient_to_idx():
    with open(DatasetPaths().patient_to_idx(), "r") as file:
        return json.load(file)


def training_embedding_id(file_id, root=str(PATIENT_WISE_ROOT), patient_to_idx=None):
    """Embedding id of a training file (patient or evaluation copy)."""
    entry = load_patient_index(root).get(file_id, {})
    if "embedding_id" in entry:
        return int(entry["embedding_id"])
    patient_to_idx = patient_to_idx or _patient_to_idx()
    return int(patient_to_idx[entry.get("source_patient_id", file_id)])


def evaluation_embedding_id(patient_id, label_id, root=str(PATIENT_WISE_ROOT), patient_to_idx=None):
    """Embedding a lesion is evaluated with: its evaluation copy if the data has
    one (lesion_copy_cutoff), otherwise the patient's embedding."""
    for entry in load_patient_index(root).values():
        if entry.get("source_patient_id") == patient_id and entry.get("copy_of_lesion") == int(label_id):
            return int(entry["embedding_id"])
    patient_to_idx = patient_to_idx or _patient_to_idx()
    return int(patient_to_idx[patient_id])


def patient_first_date(patient_id, root=str(PATIENT_WISE_ROOT)):
    """Time origin of a patient: its first scan (same as in the training files)."""
    entry = load_patient_index(root)[patient_id]
    return datetime.strptime(entry.get("first_date", entry["dates"][0]), "%Y-%m-%d")


def _segment(f, name, n):
    off = f[name + "_off"]
    return f[name + "_idx"][off[n]:off[n + 1]]


def _segment_dist(f, name, n):
    off = f[name + "_off"]
    return f[name + "_dist"][off[n]:off[n + 1]]


class PatientDataset(Dataset):
    """One item = one patient at one time point, all of its lesions at once.

    With probability ``1 - interval_sample_fraction`` a scan is drawn: positives
    are the labelled lesion voxels, negatives come from the dilated border
    (distance <= dialation_iterations) and from the remaining background.
    Otherwise a random time strictly inside an interval between two scans is
    drawn and only background is sampled, outside the regions where a lesion
    may be (see the prepare script).
    Validation lesions and untracked segmentations are never sampled.

    Items: ``coords (N, 4) float32 [x, y, z in 10 cm, t in days]``,
    ``labels (N,) float32``, ``patient embedding id``; N = 2 * (background_samples // 2).
    """

    def __init__(
        self,
        trajectories=None,
        device="cuda",
        dialation_iterations=5,
        background_samples=3000,
        oversample_positive_samples=True,
        patients=None,
        patient_selection="lesionwise",
        samples_per_patient=1,
        interval_sample_fraction=0.3,
        border_fraction=0.5,
        cache_patients=True,
        root=str(PATIENT_WISE_ROOT),
    ):
        """
        patients:           explicit patient ids. Otherwise the patients of
                            ``trajectories`` if given, else ``patient_selection``:
                            "lesionwise" (patients of the lesion-wise training) or "all".
        samples_per_patient: items per patient per epoch.
        """
        self.device = device
        self.root = Path(root)
        self.index = load_patient_index(str(root))
        self.dialation_iterations = int(dialation_iterations)
        self.n_samples = 2 * (int(background_samples) // 2)
        self.oversample_positive_samples = oversample_positive_samples
        self.interval_sample_fraction = float(interval_sample_fraction)
        self.border_fraction = float(border_fraction)
        self.samples_per_patient = int(samples_per_patient)
        self.cache_patients = cache_patients
        self._cache = {}

        with open(DatasetPaths().patient_to_idx(), "r") as file:
            self.patient_to_idx = json.load(file)

        if patients is None and trajectories is not None:
            patients = {trj.patient_id for trj in trajectories}
        if patients is None:
            if patient_selection == "all":
                patients = self.index.keys()
            elif patient_selection == "lesionwise":
                patients = [p for p, e in self.index.items() if e["in_lesionwise_training"]]
            else:
                raise ValueError(f"Unknown patient_selection: {patient_selection}")
        # evaluation copies (lesion_copy_cutoff) belong to their source patient
        patients = set(patients) | {
            p for p, e in self.index.items()
            if e.get("copy_of_lesion") is not None and e.get("source_patient_id") in set(patients)
        }
        missing = sorted(set(patients) - set(self.index))
        if missing:
            raise ValueError(f"Patients without prepared file: {missing[:5]} ({len(missing)})")
        self.patient_ids = sorted(patients)
        if not self.patient_ids:
            raise ValueError("No patients selected.")

    # ------------------------------------------------------------------
    def __len__(self):
        return len(self.patient_ids) * self.samples_per_patient

    def get_embedding_id(self, patient):
        """Embedding id of a training file id (patient or evaluation copy) or a trajectory."""
        patient_id = patient if isinstance(patient, str) else patient.patient_id
        return np.int64(training_embedding_id(patient_id, str(self.root), self.patient_to_idx))

    def max_embedding_id(self):
        return max(int(self.get_embedding_id(p)) for p in self.patient_ids)

    def _load(self, patient_id):
        if patient_id in self._cache:
            return self._cache[patient_id]
        with np.load(self.root / "patients" / f"{patient_id}.npz") as f:
            data = {k: f[k] for k in f.files}
        shape = tuple(int(s) for s in data["shape"])
        affine = data["affine"]
        center_voxel = (np.asarray(shape) - 1) / 2.0
        data["_shape"] = shape
        data["_n_voxels"] = int(np.prod(shape))
        data["_center"] = affine[:3, :3] @ center_voxel + affine[:3, 3]
        if self.cache_patients:
            self._cache[patient_id] = data
        return data

    # ------------------------------------------------------------------
    @staticmethod
    def _in_sorted(values, sorted_set):
        if len(sorted_set) == 0:
            return np.zeros(len(values), bool)
        pos = np.searchsorted(sorted_set, values)
        pos[pos == len(sorted_set)] = 0
        return sorted_set[pos] == values

    def _random_background(self, n, n_voxels, forbidden):
        """n linear indices drawn uniformly outside the (sorted) forbidden sets."""
        out, have = [], 0
        while have < n:
            draw = np.random.randint(0, n_voxels, size=int((n - have) * 1.2) + 16)
            keep = np.ones(len(draw), bool)
            for f in forbidden:
                keep &= ~self._in_sorted(draw, f)
            draw = draw[keep][: n - have]
            out.append(draw)
            have += len(draw)
        return np.concatenate(out) if out else np.empty(0, np.int64)

    def _negatives(self, n, border_idx, border_dist, n_voxels, forbidden):
        border = border_idx[border_dist <= self.dialation_iterations]
        n_border = min(int(round(n * self.border_fraction)), len(border))
        chosen = border[np.random.choice(len(border), n_border, replace=False)] if n_border else np.empty(0, np.int64)
        return np.concatenate([chosen.astype(np.int64), self._random_background(n - n_border, n_voxels, forbidden)])

    def _scan_sample(self, f, s):
        pos = _segment(f, "scan_pos", s)
        target_pos = self.n_samples // 2
        if len(pos) == 0:
            n_pos = 0
        elif self.oversample_positive_samples:
            n_pos = target_pos
        else:
            n_pos = min(len(pos), target_pos)
        pos_idx = pos[np.random.choice(len(pos), n_pos, replace=n_pos > len(pos))] if n_pos else np.empty(0, np.int64)
        neg_idx = self._negatives(
            self.n_samples - n_pos,
            _segment(f, "scan_border", s), _segment_dist(f, "scan_border", s),
            f["_n_voxels"], (pos, _segment(f, "scan_ignore", s)),
        )
        idx = np.concatenate([pos_idx.astype(np.int64), neg_idx])
        labels = np.concatenate([np.ones(n_pos, np.float32), np.zeros(len(neg_idx), np.float32)])
        return idx, labels, float(f["days"][s])

    def _interval_sample(self, f, k):
        d0, d1 = float(f["days"][k]), float(f["days"][k + 1])
        t = np.random.uniform(d0, d1)
        while (t <= d0 or t >= d1) and d1 - d0 > 1e-6:  # strictly inside the interval
            t = np.random.uniform(d0, d1)
        idx = self._negatives(
            self.n_samples,
            _segment(f, "interval_border", k), _segment_dist(f, "interval_border", k),
            f["_n_voxels"], (_segment(f, "interval_forbid", k),),
        )
        return idx, np.zeros(len(idx), np.float32), t

    def _to_coords(self, f, idx, t):
        voxels = np.stack(np.unravel_index(idx, f["_shape"]), axis=1).astype(np.float64)
        physical = voxels @ f["affine"][:3, :3].T + f["affine"][:3, 3]
        spatial = (physical - f["_center"]) / 100.0
        return np.column_stack([spatial, np.full(len(idx), t)]).astype(np.float32)

    def sample(self, patient_id, scan=None, interval=None):
        """Draw one sample; `scan` / `interval` force a scan or an interval index."""
        f = self._load(patient_id)
        n_scans = len(f["days"])
        if scan is None and interval is None:
            if n_scans > 1 and np.random.rand() < self.interval_sample_fraction:
                interval = np.random.randint(n_scans - 1)
            else:
                scan = np.random.randint(n_scans)
        if scan is not None:
            idx, labels, t = self._scan_sample(f, scan)
        else:
            idx, labels, t = self._interval_sample(f, interval)
        perm = np.random.permutation(len(idx))
        return self._to_coords(f, idx[perm], t), labels[perm]

    def __getitem__(self, item):
        patient_id = self.patient_ids[item % len(self.patient_ids)]
        coords, labels = self.sample(patient_id)
        return coords, labels, self.get_embedding_id(patient_id)


# ---------------------------------------------------------------------------
# Validation / plotting
# ---------------------------------------------------------------------------
class PatientValidationExtrapolationDataset(Validation_Extrapolation_LesionDataset):
    """Sampled lesion-wise validation with patient embedding ids (legacy)."""

    def get_embedding_id(self, trj):
        return np.int64(self.patient_to_idx[trj.patient_id])


class PatientValidationInterpolationDataset(Validation_Interpolation_LesionDataset):
    """Sampled lesion-wise validation with patient embedding ids (legacy)."""

    def get_embedding_id(self, trj):
        return np.int64(self.patient_to_idx[trj.patient_id])


class PatientPlottingDataset(Plotting_LesionDataset):
    def get_embedding_id(self, trj):
        return np.int64(self.patient_to_idx[trj.patient_id])


class PatientLesionCropValidationDataset(Dataset):
    """Evaluate densely in a crop around a validation lesion, at its held-out
    scans. Voxels of other labelled lesions in the crop are left out.
    Time = days since the patient's first scan, as in PatientDataset."""

    def __init__(self, trajectories, validation_mode, device="cuda", crop_margin_mm=10.0,
                 root=str(PATIENT_WISE_ROOT)):
        if validation_mode not in {"interpolation", "extrapolation"}:
            raise ValueError(f"Unknown validation mode: {validation_mode}")
        if not np.isfinite(crop_margin_mm) or crop_margin_mm < 0:
            raise ValueError("crop_margin_mm must be a finite non-negative value.")
        self.device = device
        self.root = root
        self.validation_mode = validation_mode
        self.crop_margin_mm = float(crop_margin_mm)
        with open(DatasetPaths().patient_to_idx(), "r") as file:
            self.patient_to_idx = json.load(file)
        with open(DatasetPaths().validation_samples(), "r") as file:
            validation_samples = {f"{s['Patient']}_{s['Lesion']}": s for s in json.load(file)}

        self.trajectories = []
        seen = set()
        for trj in trajectories:
            lesion_id = f"{trj.patient_id}_{trj.label_id}"
            if lesion_id not in validation_samples or lesion_id in seen:
                continue
            seen.add(lesion_id)
            validation = validation_samples[lesion_id]
            if validation_mode == "interpolation":
                dates = list(trj.allowed_dates if hasattr(trj, "allowed_dates") else trj.dates)
                i = int(validation["interpolation"])
                if i < 0:
                    continue  # -1 = no interpolation scan
                if i >= len(dates):
                    raise ValueError(f"Invalid interpolation index for lesion {lesion_id}.")
                self.trajectories.append((-1, str(dates[i]), trj))
            else:
                days, dates = validation["extrapolation_T_minus"], validation["extrapolation_dates"]
                if len(days) != len(dates):
                    raise ValueError(f"Extrapolation day/date counts differ for lesion {lesion_id}.")
                self.trajectories.extend((int(d), str(date), trj) for d, date in zip(days, dates))

    def __len__(self):
        return len(self.trajectories)

    def get_embedding_id(self, trj):
        # lesion_copy_cutoff: the evaluation copy's embedding, else the patient's
        return np.int64(evaluation_embedding_id(trj.patient_id, trj.label_id, str(self.root), self.patient_to_idx))

    def __getitem__(self, idx):
        days_from_extrapolation, date, trj = self.trajectories[idx]
        image = nib.load(str(Path(trj.path).parent / date / "trajectory.nii.gz"))
        affine = image.affine
        volume = np.asarray(image.dataobj)
        target = volume == trj.label_id
        roi = np.argwhere(target)
        if len(roi) == 0:  # lesion absent on that scan: crop around its union over time
            union = np.zeros(volume.shape, bool)
            for d in trj.dates:
                union |= np.asarray(nib.load(str(Path(trj.path).parent / str(d) / "trajectory.nii.gz")).dataobj) == trj.label_id
            roi = np.argwhere(union)
        if len(roi) == 0:
            raise ValueError(f"Lesion {trj.patient_id}_{trj.label_id} is absent from all scans.")

        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        pad = np.ceil(self.crop_margin_mm / spacing).astype(np.int64)
        start = np.maximum(roi.min(0) - pad, 0)
        stop = np.minimum(roi.max(0) + pad + 1, volume.shape)
        crop = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
        crop_target = target[crop]
        evaluate = (volume[crop] == 0) | crop_target

        voxels = np.argwhere(evaluate) + start
        physical = voxels @ affine[:3, :3].T + affine[:3, 3]
        center = affine[:3, :3] @ ((np.asarray(volume.shape) - 1) / 2.0) + affine[:3, 3]
        t = (datetime.strptime(date, "%Y-%m-%d") - patient_first_date(trj.patient_id, self.root)).days
        coords = np.column_stack([(physical - center) / 100.0, np.full(len(voxels), t)]).astype(np.float32)
        labels = crop_target[evaluate].astype(np.float32)
        voxel_volume_cm3 = abs(np.linalg.det(affine[:3, :3])) / 1000.0
        return coords, labels, self.get_embedding_id(trj), days_from_extrapolation, voxel_volume_cm3


class PatientLesionCropInterpolationDataset(PatientLesionCropValidationDataset):
    def __init__(self, trajectories, **kwargs):
        super().__init__(trajectories, validation_mode="interpolation", **kwargs)


class PatientLesionCropExtrapolationDataset(PatientLesionCropValidationDataset):
    def __init__(self, trajectories, **kwargs):
        super().__init__(trajectories, validation_mode="extrapolation", **kwargs)
