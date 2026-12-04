"""Prepare the Yale dataset for patient-wise training (all lesions of a patient at once).

Input (read only):  data/entire_yale_dataset/predictions/<patient>/<date>/
                        trajectory.nii.gz         tracked lesion ids (lesion-wise setting)
                        registered_proc_seg.nii.gz all segmented lesions (also untracked ones)
                    data/entire_yale_dataset/predictions/<patient>/lesion_trajectories_<id>.npz
                    experiments/05_data_visualizer/validation_lesions_2.json
Output:             data/further_datasets/yale_patient_wise/
                        patients/<patient>.npz    one training file per patient (format below)
                        index.json                per patient / per lesion statistics
                        summary.json
                        plots/<patient>.png       sanity plots (--plot N patients)

Sampling regions
----------------
Scans of a patient are indexed s = 0..S-1, interval k lies between scan k and k+1.

Evaluation lesions (validation_lesions_2.json) are held out only on their
evaluation scans H_L: the interpolation scan (index into the growth-phase dates,
Lesion_Trajectory.allowed_dates) and every scan from the first extrapolation
date on. On all other scans they are normal labels. Where a lesion is held out,
its union over all of its scans (U_L) is hidden, so neither its position nor its
shape on those dates enters the training. Lesions in EXTRA_HELD_OUT are held out
on all scans.

At a scan s (label known):
  positive    voxels of every tracked lesion at scan s, unless s is held out for it
  ignore      never sampled (neither positive nor background):
                - U_L of every lesion L held out at scan s
                - voxels segmented in registered_proc_seg but not tracked (≤ 2 scans)
  background  everything else

Inside interval k (no label, only background samples are drawn), background is
forbidden on:
  - for every tracked lesion L, with prev = last scan <= k where L exists and
    next = first scan >= k+1 where L exists:
        prev and next exist -> mask_L[prev] ∪ mask_L[next]
                               (also bridges gaps: L at scan 1, missing at 2, back at 3)
        only next == k+1    -> mask_L[k+1]  (new lesion: forbidden in the interval before it)
        only prev == k      -> mask_L[k]    (vanished lesion: forbidden in the interval after it)
    (mask_L[s] of a held-out scan s is replaced by U_L)
  - U_L of every lesion L held out at scan k or k+1
  - untracked segmentations at scan k or k+1

Border (hard negative) voxels are stored with their dilation distance d
(1..MAX_BORDER_ITERATIONS, scipy binary_dilation steps), so the dataloader can
choose its own dilation width (use voxels with d <= dialation_iterations):
  scan s:      around the positives,              outside positive ∪ ignore
  interval k:  around the forbidden lesion region, outside the forbidden region

File format (patients/<patient>.npz)
------------------------------------
All voxel sets are sorted, unique linear indices (C order) into `shape`
(np.unravel_index(idx, shape) gives i, j, k). Ragged lists are stored as one
concatenated array plus offsets: the entries of item n are
array[off[n]:off[n+1]].
    patient_id, first_date, dates (S,), days (S,) days since first scan
    shape (3,), affine (4, 4)
    lesion_ids                labelled on at least one scan
    validation_lesion_ids     evaluation lesions (labelled on their training scans)
    hidden_lesion_ids         held out on all scans
    held_out_lesion, held_out_scan   pairs (lesion id, scan index) that are held out
    scan_pos_idx, scan_pos_lesion, scan_pos_off            (S+1 offsets)
    scan_ignore_idx, scan_ignore_off
    scan_border_idx, scan_border_dist, scan_border_off
    interval_forbid_idx, interval_forbid_off               (S offsets, S-1 intervals)
    interval_border_idx, interval_border_dist, interval_border_off
Background at scan s     = complement of scan_pos[s] ∪ scan_ignore[s]
Background in interval k = complement of interval_forbid[k]

Validation protocols (--protocol)
---------------------------------
lesion (default, output yale_patient_wise/)
    As above: only the evaluation lesion is held out on its evaluation scans;
    the other lesions of the patient stay labelled on those dates.
patient_cutoff (output yale_patient_wise_cutoff/)
    No information from the evaluation dates, from any lesion of the patient:
      - every scan from the patient's cutoff on is dropped (cutoff = earliest
        first extrapolation date of the patient's evaluation lesions),
      - every interpolation scan is dropped as a whole visit; the intervals
        before and after it become one interval.
    On the remaining scans the evaluation lesions are normal labels.
    days stay relative to the patient's original first scan, so time is the
    same as in the lesion protocol and in validation.
lesion_copy_cutoff (output yale_patient_wise_copy/)
    The patient itself as in the lesion protocol, plus one copy per evaluation
    lesion L (file / patient id "<patient>__eval<L>", its own embedding id,
    see index.json "embedding_id"). The copy holds all lesions of the patient,
    but only the scans before L's first extrapolation date and without L's
    interpolation scan; other evaluation lesions of the patient stay hidden on
    their evaluation scans. L is evaluated with the copy's embedding, so no
    information from its evaluation dates (of any lesion) reaches it except
    through the shared network weights.

Usage:
    python experiments/12_patient-specific/prepare_yale_patient_wise.py [--protocol lesion|patient_cutoff] [--workers 6] [--plot 20] [--redo]
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
os.chdir(PROJECT_ROOT)
sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import nibabel as nib
import numpy as np
from scipy.ndimage import binary_dilation

PREDICTIONS = Path("data/entire_yale_dataset/predictions")
VALIDATION_JSON = Path("experiments/05_data_visualizer/validation_lesions_2.json")
OUT_DIRS = {
    "lesion": Path("data/further_datasets/yale_patient_wise"),
    "patient_cutoff": Path("data/further_datasets/yale_patient_wise_cutoff"),
    "lesion_copy_cutoff": Path("data/further_datasets/yale_patient_wise_copy"),
}
OUT = OUT_DIRS["lesion"]          # set in main() from --protocol
PATIENTS_OUT = OUT / "patients"
PLOTS = OUT / "plots"

# Lesions that are held out like validation lesions (left out of the
# lesion-wise training as well, see MRI_Dataloader.cache_lesion_trajectories_from_n_scans).
EXTRA_HELD_OUT = {("YG_69FMUN9PHHKE", 2)}
VALIDATION_MARGIN_ITERATIONS = 0   # >0: also hide a dilated rim around validation lesions
MAX_BORDER_ITERATIONS = 5          # border voxels stored up to this dilation distance
LESIONWISE_MIN_GROWTH_SCANS = 6    # flag patients used in the lesion-wise training


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
def _linear(mask):
    return np.flatnonzero(mask.ravel()).astype(np.int32)  # already sorted & unique


def _border_with_distance(seed, exclude, max_iter):
    """Voxels reached by dilating `seed` (1..max_iter steps), outside `exclude`.
    Works on the padded bounding box of `seed` to stay fast on big volumes."""
    if not seed.any() or max_iter <= 0:
        return np.empty(0, np.int32), np.empty(0, np.uint8)
    coords = np.argwhere(seed)
    lo = np.maximum(coords.min(0) - max_iter, 0)
    hi = np.minimum(coords.max(0) + max_iter + 1, seed.shape)
    box = tuple(slice(a, b) for a, b in zip(lo, hi))
    current = seed[box].copy()
    dist = np.zeros(current.shape, np.uint8)
    for step in range(1, max_iter + 1):
        grown = binary_dilation(current)
        dist[grown & ~current] = step
        current = grown
    dist[exclude[box]] = 0
    local = np.argwhere(dist > 0)
    idx = np.ravel_multi_index(tuple((local + lo).T), seed.shape).astype(np.int32)
    order = np.argsort(idx)
    return idx[order], dist[tuple(local.T)][order]


def _pack(arrays, dtype):
    off = np.zeros(len(arrays) + 1, np.int64)
    off[1:] = np.cumsum([len(a) for a in arrays])
    data = np.concatenate(arrays).astype(dtype) if arrays else np.empty(0, dtype)
    return data, off


def _load_validation():
    """{patient: {lesion: validation sample, or None = held out on all scans}}"""
    per_patient = {}
    for sample in json.loads(VALIDATION_JSON.read_text()):
        per_patient.setdefault(sample["Patient"], {})[int(sample["Lesion"])] = sample
    for patient, lesion in EXTRA_HELD_OUT:
        per_patient.setdefault(patient, {})[lesion] = None
    return per_patient


def _check_evaluation_dates(patient_id, validation, all_dates, lesion_info):
    for l, sample in validation.items():
        if sample is None or l not in lesion_info:
            continue
        dates = [str(d) for d in sample["extrapolation_dates"]]
        interpolation = int(sample["interpolation"])
        if interpolation >= 0:
            dates.append(lesion_info[l]["allowed_dates"][interpolation])
        missing = [d for d in dates if d not in all_dates]
        if missing:
            raise ValueError(f"{patient_id}_{l}: evaluation dates {missing} are no scans")


def _held_out_scans(lesion, sample, dates, lesion_info):
    """Indices (into `dates`, which may be a subset of the patient's scans) of
    the scans on which `lesion` is held out."""
    if sample is None:
        return set(range(len(dates)))
    held = set()
    interpolation = int(sample["interpolation"])
    if interpolation >= 0:
        date = lesion_info[lesion]["allowed_dates"][interpolation]
        if date in dates:
            held.add(dates.index(date))
    extrapolation = [str(d) for d in sample["extrapolation_dates"]]
    if extrapolation:
        first = min(extrapolation)
        held |= {s for s, d in enumerate(dates) if d >= first}
    return held


def _lesion_dropped_dates(lesion, sample, all_dates, lesion_info):
    """lesion_copy_cutoff protocol: dates removed in the copy of one evaluation lesion."""
    dropped = set()
    interpolation = int(sample["interpolation"])
    if interpolation >= 0:
        dropped.add(lesion_info[lesion]["allowed_dates"][interpolation])
    if sample["extrapolation_dates"]:
        first = min(str(d) for d in sample["extrapolation_dates"])
        dropped |= {d for d in all_dates if d >= first}
    return dropped


def _cutoff_dropped_dates(patient_id, validation, dates, lesion_info):
    """patient_cutoff protocol: dates removed for all lesions of the patient."""
    samples = {l: x for l, x in validation.items() if x is not None}
    if not samples:
        return set()
    dropped = set()
    for l, x in samples.items():
        interpolation = int(x["interpolation"])
        if interpolation >= 0:
            dropped.add(lesion_info[l]["allowed_dates"][interpolation])
    cutoff = min(min(str(d) for d in x["extrapolation_dates"]) for x in samples.values() if x["extrapolation_dates"])
    dropped |= {d for d in dates if d >= cutoff}
    missing = dropped - set(dates)
    if missing:
        raise ValueError(f"{patient_id}: evaluation dates {sorted(missing)} are no scans")
    return dropped


def _growth_scans(patient_id):
    """n_scans / n_growth_scans of every tracked lesion (growth phase as in lesion-wise training)."""
    from utils.lesion_trajectory import Lesion_Trajectory
    info = {}
    for npz in sorted((PREDICTIONS / patient_id).glob("lesion_trajectories_*.npz")):
        trj = Lesion_Trajectory(load_from_trajectory_path=str(npz))
        info[int(trj.label_id)] = {"n_scans": len(trj.dates), "n_growth_scans": len(trj.allowed_dates),
                                   "allowed_dates": [str(d) for d in trj.allowed_dates]}
    return info


# ---------------------------------------------------------------------------
# per patient
# ---------------------------------------------------------------------------
def copy_id(patient_id, lesion):
    return f"{patient_id}__eval{lesion}"


def _load_volumes(patient_id, all_dates):
    patient_dir = PREDICTIONS / patient_id
    traj, untracked, affine, shape = [], [], None, None
    for d in all_dates:
        image = nib.load(patient_dir / d / "trajectory.nii.gz")
        t = np.asarray(image.dataobj).astype(np.uint8)
        seg = np.asarray(nib.load(patient_dir / d / "registered_proc_seg.nii.gz").dataobj) > 0
        if affine is None:
            affine, shape = image.affine, t.shape
        if t.shape != shape or not np.allclose(image.affine, affine, atol=1e-3):
            raise ValueError(f"{patient_id} {d}: shape/affine differs from first scan")
        if seg.shape != shape:
            raise ValueError(f"{patient_id} {d}: registered_proc_seg shape {seg.shape} != {shape}")
        traj.append(t)
        untracked.append(seg & (t == 0))
    return traj, untracked, affine, shape


def _jobs(patient_id, validation, all_dates, lesion_info, protocol):
    """Files to write for one patient: (file id, dropped dates, evaluation lesion of a copy)."""
    if protocol == "lesion":
        return [(patient_id, set(), None)]
    if protocol == "patient_cutoff":
        return [(patient_id, _cutoff_dropped_dates(patient_id, validation, all_dates, lesion_info), None)]
    if protocol == "lesion_copy_cutoff":
        jobs = [(patient_id, set(), None)]
        for l, sample in sorted(validation.items()):
            if sample is not None and l in lesion_info:
                jobs.append((copy_id(patient_id, l), _lesion_dropped_dates(l, sample, all_dates, lesion_info), l))
        return jobs
    raise ValueError(f"Unknown protocol: {protocol}")


def prepare_patient(patient_id, validation, redo=False, protocol="lesion", patients_out=None):
    """Write the training file(s) of one patient; returns {file id: index entry}."""
    patients_out = Path(patients_out) if patients_out is not None else PATIENTS_OUT
    patient_dir = PREDICTIONS / patient_id
    all_dates = sorted(d.name for d in patient_dir.iterdir() if d.is_dir() and d.name.startswith("20"))
    lesion_info = _growth_scans(patient_id)
    _check_evaluation_dates(patient_id, validation, all_dates, lesion_info)

    entries, volumes = {}, None
    for out_id, dropped, copy_of in _jobs(patient_id, validation, all_dates, lesion_info, protocol):
        out_path = patients_out / f"{out_id}.npz"
        if out_path.exists() and not redo:
            with np.load(out_path) as f:
                entries[out_id] = _index_entry(out_id, f, lesion_info, validation, patients_out, patient_id, copy_of)
            continue
        if volumes is None:
            volumes = _load_volumes(patient_id, all_dates)
        data = _build(patient_id, out_id, all_dates, dropped, volumes, validation, lesion_info, protocol)
        tmp = out_path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp, **data)
        tmp.replace(out_path)
        entries[out_id] = _index_entry(out_id, data, lesion_info, validation, patients_out, patient_id, copy_of)
    return entries


def _build(patient_id, out_id, all_dates, dropped, volumes, validation, lesion_info, protocol):
    all_traj, all_untracked, affine, shape = volumes
    keep = [i for i, d in enumerate(all_dates) if d not in dropped]
    if not keep:
        raise ValueError(f"{out_id}: no scans left")
    dates = [all_dates[i] for i in keep]
    traj = [all_traj[i] for i in keep]
    untracked = [all_untracked[i] for i in keep]
    S = len(dates)

    lesion_ids = sorted({int(v) for t in traj for v in np.unique(t) if v > 0})
    # lesion / lesion_copy_cutoff: evaluation lesions are held out on those of
    # their evaluation scans that are left (none for the lesion of a copy).
    # patient_cutoff: those scans are gone, only fully hidden lesions remain held out.
    held = {l: h for l, sample in validation.items()
            if l in lesion_ids and (protocol != "patient_cutoff" or sample is None)
            for h in [_held_out_scans(l, sample, dates, lesion_info)] if h}
    hidden_ids = sorted(l for l, h in held.items() if len(h) == S)
    val_ids = sorted(l for l, sample in validation.items()
                     if sample is not None and l in lesion_ids and l not in hidden_ids)
    label_ids = [l for l in lesion_ids if l not in hidden_ids]
    # U_L: union of a held-out lesion over all of its scans
    union = {}
    for l in held:
        u = np.zeros(shape, bool)
        for t in traj:
            u |= t == l
        if VALIDATION_MARGIN_ITERATIONS:
            u = binary_dilation(u, iterations=VALIDATION_MARGIN_ITERATIONS)
        union[l] = u

    def hidden_at(s):
        m = np.zeros(shape, bool)
        for l, h in held.items():
            if s in h:
                m |= union[l]
        return m

    # --- scans -------------------------------------------------------------
    scan_pos, scan_pos_lesion, scan_ignore, scan_border, scan_border_dist = [], [], [], [], []
    for s in range(S):
        hidden = hidden_at(s)
        labelled = [l for l in label_ids if s not in held.get(l, ())]
        pos = np.isin(traj[s], labelled) & ~hidden
        ignore = (hidden | untracked[s]) & ~pos
        idx = _linear(pos)
        scan_pos.append(idx)
        scan_pos_lesion.append(traj[s].ravel()[idx])
        scan_ignore.append(_linear(ignore))
        b, bd = _border_with_distance(pos, pos | ignore, MAX_BORDER_ITERATIONS)
        scan_border.append(b)
        scan_border_dist.append(bd)

    # --- intervals ---------------------------------------------------------
    present = {l: [s for s in range(S) if (traj[s] == l).any()] for l in label_ids}
    interval_forbid, interval_border, interval_border_dist = [], [], []
    for k in range(S - 1):
        lesion_region = np.zeros(shape, bool)    # known lesion masks (border is drawn around them)
        hidden_region = hidden_at(k) | hidden_at(k + 1)

        def add(l, s):
            nonlocal hidden_region
            if s in held.get(l, ()):
                hidden_region = hidden_region | union[l]
            else:
                lesion_region[traj[s] == l] = True

        for l, scans in present.items():
            before = [s for s in scans if s <= k]
            after = [s for s in scans if s >= k + 1]
            prev = before[-1] if before else None
            nxt = after[0] if after else None
            if prev is not None and nxt is not None:
                add(l, prev)
                add(l, nxt)
            elif nxt == k + 1:
                add(l, nxt)
            elif prev == k:
                add(l, prev)
        forbid = lesion_region | hidden_region | untracked[k] | untracked[k + 1]
        interval_forbid.append(_linear(forbid))
        b, bd = _border_with_distance(lesion_region, forbid, MAX_BORDER_ITERATIONS)
        interval_border.append(b)
        interval_border_dist.append(bd)

    first = datetime.strptime(all_dates[0], "%Y-%m-%d")  # original first scan, also if dropped
    days = np.array([(datetime.strptime(d, "%Y-%m-%d") - first).days for d in dates], np.int32)

    data = dict(
        patient_id=out_id, source_patient_id=patient_id,
        first_date=all_dates[0], dates=np.array(dates), days=days,
        protocol=protocol, dropped_dates=np.array(sorted(dropped), dtype="<U10"),
        shape=np.array(shape, np.int32), affine=np.asarray(affine, np.float64),
        lesion_ids=np.array(label_ids, np.int32), validation_lesion_ids=np.array(val_ids, np.int32),
        hidden_lesion_ids=np.array(hidden_ids, np.int32),
        held_out_lesion=np.array([l for l in sorted(held) for _ in sorted(held[l])], np.int32),
        held_out_scan=np.array([s for l in sorted(held) for s in sorted(held[l])], np.int32),
    )
    for name, arrays, dtype in [
        ("scan_pos_idx", scan_pos, np.int32), ("scan_pos_lesion", scan_pos_lesion, np.uint8),
        ("scan_ignore_idx", scan_ignore, np.int32),
        ("scan_border_idx", scan_border, np.int32), ("scan_border_dist", scan_border_dist, np.uint8),
        ("interval_forbid_idx", interval_forbid, np.int32),
        ("interval_border_idx", interval_border, np.int32), ("interval_border_dist", interval_border_dist, np.uint8),
    ]:
        data[name], off = _pack(arrays, dtype)
        data[name.rsplit("_", 1)[0] + "_off"] = off
    return data


def _index_entry(patient_id, f, lesion_info, validation, patients_out, source_patient_id=None, copy_of=None):
    source_patient_id = source_patient_id or patient_id
    pos_off = np.asarray(f["scan_pos_off"])
    ign_off = np.asarray(f["scan_ignore_off"])
    label_ids = [int(x) for x in f["lesion_ids"]]
    val_ids = [int(x) for x in f["validation_lesion_ids"]]
    hidden_ids = [int(x) for x in f["hidden_lesion_ids"]]
    held = {}
    for l, s in zip(f["held_out_lesion"], f["held_out_scan"]):
        held.setdefault(str(int(l)), []).append(int(s))
    lesionwise = any(
        info["n_growth_scans"] >= LESIONWISE_MIN_GROWTH_SCANS
        for l, info in lesion_info.items() if (source_patient_id, l) not in EXTRA_HELD_OUT
    )
    return {
        "patient_id": patient_id,
        "source_patient_id": source_patient_id,   # differs from patient_id for evaluation copies
        "copy_of_lesion": copy_of,                # evaluation lesion of a copy, else None
        "file": str(patients_out / f"{patient_id}.npz"),
        "protocol": str(f["protocol"]) if "protocol" in f else "lesion",  # files built before the option
        "first_date": str(f["first_date"]),
        "dropped_dates": [str(d) for d in f["dropped_dates"]] if "dropped_dates" in f else [],
        "n_scans": int(len(f["dates"])),
        "dates": [str(d) for d in f["dates"]],
        "days": [int(d) for d in f["days"]],
        "shape": [int(x) for x in f["shape"]],
        "lesion_ids": label_ids,
        "validation_lesion_ids": val_ids,
        "hidden_lesion_ids": hidden_ids,
        "held_out_scans": held,
        "validation_lesions_missing_in_masks": sorted(set(validation) - set(val_ids) - set(hidden_ids)),
        "validation_lesions_without_training_scans": sorted(
            l for l in val_ids if not np.isin(l, np.asarray(f["scan_pos_lesion"])).any()),
        "positive_voxels_per_scan": np.diff(pos_off).tolist(),
        "ignored_voxels_per_scan": np.diff(ign_off).tolist(),
        "empty_scans": int((np.diff(pos_off) == 0).sum()),
        "lesions": {str(l): {k: v for k, v in lesion_info.get(l, {}).items() if k != "allowed_dates"}
                    for l in sorted(set(label_ids) | set(hidden_ids))},
        "in_lesionwise_training": lesionwise,
    }


# ---------------------------------------------------------------------------
# sanity plot (in the style of the sketch: scans and the intervals between them)
# ---------------------------------------------------------------------------
def _slice_mask(idx, shape, z):
    m = np.zeros(int(np.prod(shape)), bool)
    m[idx] = True
    return m.reshape(shape)[:, :, z]


def plot_patient(npz_path, max_scans=6, border_show=2):
    f = np.load(npz_path)
    shape = tuple(f["shape"])
    get = lambda name, n: f[name + "_idx"][f[name + "_off"][n]:f[name + "_off"][n + 1]]
    getd = lambda name, n: f[name + "_dist"][f[name + "_off"][n]:f[name + "_off"][n + 1]]

    # window of max_scans consecutive scans with the most labelled voxels
    n_pos = np.diff(f["scan_pos_off"])
    S_all = len(n_pos)
    width = min(S_all, max_scans)
    s0 = int(np.argmax([n_pos[a:a + width].sum() for a in range(S_all - width + 1)]))
    scans = range(s0, s0 + width)

    all_pos = np.concatenate([get("scan_pos", s) for s in scans])
    if len(all_pos) == 0:
        all_pos = np.concatenate([get("scan_ignore", s) for s in scans])
    if len(all_pos) == 0:
        return
    z = int(np.bincount(np.unravel_index(all_pos, shape)[2]).argmax())
    ij = np.array(np.unravel_index(all_pos, shape)[:2]).T
    ij = ij[np.unravel_index(all_pos, shape)[2] == z]
    lo = np.maximum(ij.min(0) - 15, 0)
    hi = np.minimum(ij.max(0) + 15, shape[:2])
    crop = (slice(lo[0], hi[0]), slice(lo[1], hi[1]))

    # colours: background sampleable, border, positive, ignored/forbidden
    colours = np.array([[0.42, 0.42, 0.42], [0.25, 0.25, 0.25], [0.85, 0.1, 0.1], [1, 1, 1], [0.3, 0.45, 0.9]])
    panels = []
    for s in scans:
        img = np.zeros(shape[:2], int)
        b, bd = get("scan_border", s), getd("scan_border", s)
        img[_slice_mask(b[bd <= border_show], shape, z)] = 1
        img[_slice_mask(get("scan_pos", s), shape, z)] = 2
        img[_slice_mask(get("scan_ignore", s), shape, z)] = 4
        panels.append((f"scan {s}\nday {f['days'][s]}", img))
        if s < scans[-1]:
            img = np.zeros(shape[:2], int)
            b, bd = get("interval_border", s), getd("interval_border", s)
            img[_slice_mask(b[bd <= border_show], shape, z)] = 1
            img[_slice_mask(get("interval_forbid", s), shape, z)] = 3
            panels.append((f"interval {s}→{s + 1}", img))

    fig, axes = plt.subplots(1, len(panels), figsize=(1.9 * len(panels), 2.6))
    for ax, (title, img) in zip(np.atleast_1d(axes), panels):
        ax.imshow(np.rot90(colours[img[crop]]), interpolation="nearest")
        ax.set_title(title, fontsize=8)
        ax.axis("off")
    fig.suptitle(f"{f['patient_id']}  z={z}  red: label, blue: ignored (validation / untracked), "
                 f"white: no background in interval, dark: border (d≤{border_show})", fontsize=8)
    fig.tight_layout()
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / f"{f['patient_id']}.png", dpi=120)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--protocol", choices=sorted(OUT_DIRS), default="lesion",
                        help="validation protocol, see the module docstring")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--redo", action="store_true", help="rebuild existing patient files")
    parser.add_argument("--plot", type=int, default=20, help="sanity plots for this many patients (validation patients first)")
    parser.add_argument("--patients", nargs="*", help="only these patient ids")
    args = parser.parse_args()
    global OUT, PATIENTS_OUT, PLOTS
    OUT = OUT_DIRS[args.protocol]
    PATIENTS_OUT, PLOTS = OUT / "patients", OUT / "plots"
    PATIENTS_OUT.mkdir(parents=True, exist_ok=True)

    validation = _load_validation()
    patients = sorted(
        p.name for p in PREDICTIONS.iterdir()
        if p.is_dir() and any(p.glob("20*/trajectory.nii.gz"))
    )
    if args.patients:
        patients = [p for p in patients if p in set(args.patients)]
    incomplete = [p for p in patients if any(
        not (d / "trajectory.nii.gz").exists() for d in (PREDICTIONS / p).glob("20*") if d.is_dir())]
    if incomplete:
        print(f"skip {len(incomplete)} patients with scans lacking trajectory.nii.gz: {incomplete}")
        patients = [p for p in patients if p not in incomplete]
    print(f"{len(patients)} patients")

    index, failed = {}, {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(prepare_patient, p, validation.get(p, {}), args.redo, args.protocol, PATIENTS_OUT): p for p in patients}
        for i, fut in enumerate(as_completed(futures), 1):
            p = futures[fut]
            try:
                index.update(fut.result())
            except Exception as e:  # keep going, report at the end
                failed[p] = repr(e)
            if i % 25 == 0 or i == len(patients):
                print(f"  {i}/{len(patients)} done ({len(failed)} failed)")

    index = dict(sorted(index.items()))
    # embedding ids: patients as in patient_to_idx.json, evaluation copies get new ids after them
    with open("experiments/05_data_visualizer/patient_to_idx.json") as file:
        patient_to_idx = json.load(file)
    next_id = max(patient_to_idx.values()) + 1
    for pid, e in index.items():
        if e["copy_of_lesion"] is None:
            e["embedding_id"] = int(patient_to_idx[e["source_patient_id"]])
        else:
            e["embedding_id"] = next_id
            next_id += 1
    (OUT / "index.json").write_text(json.dumps(index, indent=1))

    val_found = {(e["source_patient_id"], l) for e in index.values() for l in e["validation_lesion_ids"] + e["hidden_lesion_ids"]}
    val_expected = {(p, l) for p, ls in validation.items() for l in ls}
    copies = [e for e in index.values() if e["copy_of_lesion"] is not None]
    summary = {
        "patients": len(index) - len(copies),
        "evaluation_copies": len(copies),
        "evaluation_copies_in_lesionwise_training": sum(e["in_lesionwise_training"] for e in copies),
        "failed": failed,
        "patients_in_lesionwise_training": sum(e["in_lesionwise_training"] for e in index.values()
                                               if e["copy_of_lesion"] is None),
        "scans": sum(e["n_scans"] for e in index.values()),
        "scans_without_positive_voxels": sum(e["empty_scans"] for e in index.values()),
        "training_lesions": sum(len(e["lesion_ids"]) for e in index.values()),
        "held_out_lesions_found": len(val_found),
        "held_out_lesions_not_found": sorted(f"{p}_{l}" for p, l in val_expected - val_found),
        "protocol": args.protocol,
        "scans_dropped": sum(len(e["dropped_dates"]) for e in index.values()),
        # an evaluation lesion counts as trained if it is labelled in the file its
        # embedding comes from (its copy for lesion_copy_cutoff, else the patient)
        "validation_lesions_without_training_scans": sorted(
            f"{e['source_patient_id']}_{l}" for e in index.values()
            for l in e["validation_lesions_without_training_scans"]
            if not copies or e["copy_of_lesion"] == l),
        "max_border_iterations": MAX_BORDER_ITERATIONS,
        "validation_margin_iterations": VALIDATION_MARGIN_ITERATIONS,
    }
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

    to_plot = [p for p in index if index[p]["validation_lesion_ids"]] + \
              [p for p in index if not index[p]["validation_lesion_ids"]]
    for p in to_plot[:args.plot]:
        plot_patient(PATIENTS_OUT / f"{p}.npz")
    print(f"Outputs in {OUT}")


if __name__ == "__main__":
    main()
