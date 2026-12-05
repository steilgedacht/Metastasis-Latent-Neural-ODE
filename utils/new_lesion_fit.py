"""Shared protocol for fitting a trained model to NEW lesions (embedding only).

Used by new_patient_fit.py and validation_arena.py so both run the same tests:

    * Lesions: NEW_LESION (YG_69FMUN9PHHKE_2; MRI_Dataloader skips it when
      caching training lesions and its patient has no other trained lesion)
      plus the PROTEAS lesions prepared by
      experiments/13_further_dataset/prepare_proteas.py whose growth phase has
      at least MIN_GROWTH_SCANS (4) scans, as listed in its
      embedding_lesions.json (14 lesions). Only the growth phase of each lesion
      is used (Lesion_Trajectory.allowed_dates).
    * Tasks (EMBEDDING_TASKS, keyed by the split name used in the results):
        "trajectory"    -> metric eval "embedding_trajectory": fit quality. The
                           embedding is fitted on ALL scans of the lesion and
                           scored on those same scans (nothing held out).
        "extrapolation" -> metric eval "embedding_extrapolation": all scans but
                           the last are fitted, the last one is predicted.
      A lesion takes part in a task if it has >= 2 fitted (support) scans.
    * Split: the embedding is fitted on the support scans only and scored on
      the evaluation scans (held-out scans, or the support scans themselves
      for "trajectory").
    * Basis: the convex-combination phase mixes only embedding rows that were
      trained (the NODE table has ~133k rows, 238 of them trained), never the
      lesion's own row, starting from their mean.
    * Region prior: the box comes from the support scans only.
    * Early stop: each fit phase ends once ReduceLROnPlateau has lowered its
      learning rate below EMBEDDING_MIN_LR (checked after every epoch). The
      fits had settled long before (Dice constant from lr ~1e-5 on, the last
      ~40 of 100 epochs changed nothing).
    * Mode: fitted in train mode (as the model was trained, e.g. no region prior
      if region_prior_in_training=False), evaluated in eval mode.
"""

import json
from pathlib import Path

import torch

from .mri_dataloader import MRI_Dataloader
from .paths import DatasetPaths
from .region_prior import mask_box

NEW_LESION = ("YG_69FMUN9PHHKE", 2)
HELDOUT_SCANS = 2
PROTOCOL = ("new-lesion-v3: trajectory = fit on all scans and score them, extrapolation = "
            "last scan held out; trained-row basis, support box, YG_69FMUN9PHHKE_2 + PROTEAS")
# split name in the results -> number of held-out (last) scans; 0 = fit quality
# (fit on every scan, score the same scans)
EMBEDDING_TASKS = {"trajectory": 0, "extrapolation": 1}
# A fit phase stops once its learning rate is below this (0 = run all epochs).
EMBEDDING_MIN_LR = 1e-5


def learning_rate_exhausted(optimizer, min_lr=EMBEDDING_MIN_LR):
    """True once the scheduler has lowered the learning rate below min_lr."""
    return min_lr > 0 and optimizer.param_groups[0]["lr"] < min_lr
# PROTEAS lesions with >= MIN_GROWTH_SCANS growth-phase scans (written by prepare_proteas.py)
PROTEAS_EMBEDDING_LESIONS = Path("data/further_datasets/PROTEAS_processed/embedding_lesions.json")
MIN_GROWTH_SCANS = 4
PROTEAS_PREDICTIONS = Path("data/further_datasets/PROTEAS_processed/predictions")
# Embedding row / region-prior box used for lesions outside the Yale id space.
# Id 0 (patient 0, label 0) is never a real lesion; the fitted embedding
# replaces the row's output anyway and the box is restored after each lesion.
EXTERNAL_LESION_INDEX = 0


def lesion_dates(trajectory):
    return [str(d) for d in (
        trajectory.allowed_dates if hasattr(trajectory, "allowed_dates") else trajectory.dates
    )]


def split_support_heldout(dates, heldout_scans=HELDOUT_SCANS):
    """(support dates, held-out dates); at least two support scans."""
    if not 1 <= heldout_scans <= len(dates) - 2:
        raise ValueError(
            f"{len(dates)} scans cannot be split into >= 2 support and "
            f"{heldout_scans} held-out scan(s)."
        )
    return list(dates[:-heldout_scans]), list(dates[-heldout_scans:])


def _patient_to_idx():
    with open(DatasetPaths().patient_to_idx(), "r") as f:
        return json.load(f)


def global_lesion_id(trajectory, patient_to_idx=None):
    """Embedding id used by the datasets: patient_idx * 100 + label_id."""
    patient_to_idx = patient_to_idx or _patient_to_idx()
    return int(patient_to_idx[trajectory.patient_id]) * 100 + int(trajectory.label_id)


def lesion_index(trajectory, patient_to_idx=None):
    """Model index for a new lesion: the Yale id, or EXTERNAL_LESION_INDEX for
    lesions of other datasets (not in patient_to_idx)."""
    patient_to_idx = patient_to_idx or _patient_to_idx()
    if trajectory.patient_id in patient_to_idx:
        return global_lesion_id(trajectory, patient_to_idx)
    return EXTERNAL_LESION_INDEX


def lesion_name(trajectory):
    return f"{trajectory.patient_id}_{trajectory.label_id}"


def new_lesions(include_proteas=True):
    """[(lesion_id, trajectory)] of the new-lesion test set (growth phase in allowed_dates)."""
    from .lesion_trajectory import Lesion_Trajectory
    from .mri_dataloader import MRI_Dataloader

    lesions = []
    yale = MRI_Dataloader().find_lesion_trajectory(*NEW_LESION)
    if yale is None:
        raise FileNotFoundError(f"Could not load {NEW_LESION[0]}_{NEW_LESION[1]}.")
    lesions.append((lesion_name(yale), yale))
    if include_proteas:
        if not PROTEAS_EMBEDDING_LESIONS.is_file():
            raise FileNotFoundError(
                f"{PROTEAS_EMBEDDING_LESIONS} missing; run experiments/13_further_dataset/prepare_proteas.py"
            )
        rows = json.loads(PROTEAS_EMBEDDING_LESIONS.read_text(encoding="utf-8"))
        for row in sorted(rows, key=lambda r: (r["patient_id"], int(r["label_id"]))):
            trajectory = Lesion_Trajectory(load_from_trajectory_path=str(
                PROTEAS_PREDICTIONS / row["patient_id"] / f"lesion_trajectories_{row['label_id']}.npz"
            ))
            dates = lesion_dates(trajectory)
            if dates != [str(d) for d in row["growth_dates"]] or len(dates) < MIN_GROWTH_SCANS:
                raise ValueError(
                    f"{lesion_name(trajectory)}: growth phase {dates} does not match "
                    f"{PROTEAS_EMBEDDING_LESIONS} ({row['growth_dates']}); rerun prepare_proteas.py"
                )
            lesions.append((lesion_name(trajectory), trajectory))
    return lesions


def task_cases(lesions, tasks=None):
    """[(split, heldout_scans, lesion_id, trajectory, support_dates, evaluation_dates)]
    for every task and every lesion with >= 2 support scans. With 0 held-out
    scans (fit quality) the evaluation dates are the support dates."""
    cases = []
    for split, heldout in (tasks or EMBEDDING_TASKS).items():
        for lesion_id, trajectory in lesions:
            dates = lesion_dates(trajectory)
            if len(dates) < heldout + 2:
                continue
            if heldout == 0:
                support, evaluation = list(dates), list(dates)
            else:
                support, evaluation = split_support_heldout(dates, heldout)
            cases.append((split, heldout, lesion_id, trajectory, support, evaluation))
    return cases


_TRAINING_IDS = {}


def training_lesion_ids(n_scans=6, only_growing=True):
    """Global ids of the lesions a model trained with these settings has seen."""
    key = (int(n_scans), bool(only_growing))
    if key not in _TRAINING_IDS:
        dataloader = MRI_Dataloader()
        dataloader.cache_lesion_trajectories_from_n_scans(n_scans=key[0], only_growing=key[1])
        patient_to_idx = _patient_to_idx()
        _TRAINING_IDS[key] = sorted(
            {global_lesion_id(t, patient_to_idx) for t in dataloader.cache_lesion_trajectories}
        )
    return list(_TRAINING_IDS[key])


def basis_rows(model, embedding_module, training_ids, exclude_id=None):
    """Rows of ``embedding_module`` that hold trained lesion embeddings.

    INR: ids are mapped through ``model.embedding_rows`` (compact table).
    NODE: the table is indexed by the global id directly.
    Other layouts (table smaller than the id space): all rows.
    """
    ids = [i for i in training_ids if i != exclude_id]
    if not ids:
        raise ValueError("No trained embedding rows left for the basis.")
    rows_buffer = getattr(model, "embedding_rows", None)
    if rows_buffer is not None:
        rows = torch.unique(rows_buffer[torch.tensor(ids, device=rows_buffer.device)])
        if exclude_id is not None and exclude_id < len(rows_buffer) and exclude_id in training_ids:
            rows = rows[rows != rows_buffer[exclude_id]]
        return rows.cpu()
    if max(ids) < embedding_module.num_embeddings:
        return torch.tensor(ids, dtype=torch.long)
    return torch.arange(embedding_module.num_embeddings)


def uniform_coefficients(count, device):
    """Start of the convex-combination phase: the mean of the basis."""
    return torch.full((count,), 1.0 / count, device=device)


def support_box(trajectory, support_dates):
    """Region-prior box around the support scans only."""
    return mask_box(trajectory, support_dates)
