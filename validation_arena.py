"""Compare saved MLflow INR, Neural ODE, LSTM, Point-LSTM and Point-Mamba models with dilation baselines.

The evaluator uses 500 points per axis by default (125 million points per
held-out scan). Run it from the repository root, for example:

    python validation_arena.py \
        --inr-run-id <RUN_ID> \
        --node-run-id <RUN_ID> \
        --lstm-run-id <RUN_ID> \
        --plstm-run-id <RUN_ID> \
        --pmamba-run-id <RUN_ID>

The uniform query cube is [-1, 1]^3 in the INR/Neural-ODE coordinate system,
centred on the image volume, with 1 unit = 100 mm. Ground-truth masks are
sampled at the corresponding physical locations (via the scan affine), and
LSTM probabilities are interpolated from the model's native grid to those
same locations. Results are written per held-out scan to CSV.

Patient-wise Neural ODE (train_ode_patientwise.py), --node-patientwise-run-id:
one embedding per patient predicts all of its lesions, with time in days since
the patient's first scan. Its validation is scored as in its training script
(utils.dataloader_patient.PatientLesionCropValidationDataset), but on the same
uniform grid: only the grid points in the box around the target lesion (+ the
run's validation_crop_margin_mm) count, and points on other labelled lesions
are left out. The embedding is the patient's, or the lesion's evaluation copy
for the lesion_copy_cutoff protocol (the run's validation_protocol). The other
models are scored on the whole cube, so its Dice is not exactly comparable.
No contact sheets for it. New-lesion embedding tests: a new PATIENT embedding
is fitted with the same fit as the NODE (combination of the trained patient
rows, then the improved dense fit), on the lesion's support scans only, with
time in days since the patient's first scan; the patient's other labelled
lesions are neither lesion nor background in the fit and are not scored.
Lesions of the run's training patients are skipped for it (every tracked
lesion of a training patient was a training positive); the skipped lesions are
logged as node_patientwise_embedding_skipped_lesions.

Only the embedding tests, on a saved lesion list, with the Point-Mamba:

    python validation_arena.py --node-run-id <RUN_ID> --pmamba-run-id <RUN_ID> \
        --embedding-only \
        --embedding-lesion-list experiments/03_new_patient_fit/yale_15_big_growing_lesions.json

Unless --skip-embedding-test is set, every model is also tested on NEW lesions
(protocol in utils/new_lesion_fit.py): YG_69FMUN9PHHKE_2 plus the 14 PROTEAS
lesions whose growth phase has at least 4 scans (embedding_lesions.json of
experiments/13_further_dataset/prepare_proteas.py; --embedding-yale-only drops
them). Only the growth phase of each lesion is used. Two tasks (--embedding-tasks):

    trajectory     fit quality: INR / NODE / LSTM fit an embedding on all
                   growth scans and are scored on the same scans; the
                   Point-LSTM / Point-Mamba and the baselines (nothing to
                   fit) predict every growth scan but the first from the
                   scans before it (metrics embedding_trajectory_*)
    extrapolation  all growth scans but the last are fitted, the last one is
                   predicted (metrics embedding_extrapolation_*). With
                   --long-horizon-prediction the second-to-last scan is left
                   out as well: all scans but the last two are fitted and only
                   the last one is predicted (e.g. 5 scans: fit 3, skip the
                   4th, score the 5th); cached separately.

--embedding-lesion-list replaces these lesions by a saved list (e.g.
experiments/03_new_patient_fit/yale_15_big_growing_lesions.json), and
--embedding-only skips the validation scans.

INR / NODE embedding fit (--embedding-fit improved, the default; found with
node_embedding_convergence_improvement.py): the convex-combination phase on
the sampled support points, then the direct phase on EVERY voxel of a crop
around the support masks (+ 20 mm; BCE + soft Dice without pos_weight, lr
scheduler per epoch), ending on its epoch with the best support Dice. The
sampled target alone makes the fit over-predict, most of all for small
lesions. Then the decision threshold is calibrated on the support crops, and
of the candidates main fit / its first phase / the arena fit the one with the
best support Dice is scored (embedding_fits.csv: choice, thresholds, support
Dice). Held-out scans are never used. --embedding-fit arena = the original
fit at threshold 0.5; the LSTM always uses it.

The Point-LSTM and the Point-Mamba (utils/model_point_mamba.py: the Point-LSTM
with a Mamba core, same interface) fit nothing: they predict each scored scan
from the observed scans before it (extrapolation: the held-out scan from all
support scans; trajectory: scans 2..n, each from its predecessors). Both go
through the same code path (POINT_FAMILIES).

Baselines: "last_scan" copies the last observed mask, and the global-rate and
lesion-specific-rate dilation baselines dilate it; rates are computed only from
non-validation scans. All baselines are also evaluated on both
new-lesion tasks, with the same histories as the Point-LSTM: copy the last
observed scan, or dilate it with the global rate or with the lesion's rate
from its first and last observed scan (0 with only one observed scan).

Use --plot-contact-sheets to save contact sheets for up to five validation
lesions and each model's new-lesion predictions.
"""
import argparse
import ast
import atexit
import copy
import queue
import csv
import hashlib
import json
import os
import random
import shutil
import sys
import tempfile
import threading
import zlib
import dataclasses
import datetime
from collections import Counter, OrderedDict
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mlflow
import mlflow.artifacts
import mlflow.pytorch
from tqdm import tqdm
import nibabel as nib
import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from mlflow.tracking import MlflowClient
from scipy.ndimage import binary_dilation, map_coordinates

from utils.dataloader import LesionDataset
from utils.dataloader_patient import (
    evaluation_embedding_id,
    load_patient_index,
    patient_first_date,
    patient_wise_root,
    training_embedding_id,
)
from utils.dataloader_lstm import LesionSequenceDataset
from utils.loss_bce_dice import Loss_BCE_Dice
from utils.model_inr import LesionINR
from utils.model_lstm import LesionLSTM, LesionLatentLSTM
from utils.model_last_scan import calculate_lesion_growth_rate_mm, dilate_mm
from utils import model_neural_ode
from utils import model_neural_ode_translation
from utils.model_point_lstm import PointLSTM
from utils.model_point_mamba import PointMamba
from utils.dataloader_point_lstm import (
    ScanCache,
    batch_to_device,
    collate_history,
    history_arrays,
)
from utils.mri_dataloader import MRI_Dataloader
from utils.paths import DatasetPaths
from utils.embedding_fit_dense import DenseSupport, calibrate_threshold, weighted_bce_dice
from utils.new_lesion_fit import (
    EMBEDDING_MIN_LR,
    EMBEDDING_TASKS,
    EXTERNAL_LESION_INDEX,
    global_lesion_id,
    load_lesion_list,
    NEW_LESION,
    PROTOCOL as NEW_LESION_PROTOCOL,
    basis_rows,
    lesion_index,
    new_lesions,
    support_box,
    task_cases,
    training_lesion_ids,
    learning_rate_exhausted,
    uniform_coefficients,
)


MODEL_CLASSES = {
    "inr": (LesionINR,),
    "node": (
        model_neural_ode.NeuralODE_INR,
        model_neural_ode_translation.NeuralODETranslationINR,
    ),
    "lstm": (LesionLSTM, LesionLatentLSTM),
    "plstm": (PointLSTM,),
    "pmamba": (PointMamba,),
    # Patient-wise Neural ODE (train_ode_patientwise.py): the same model classes
    # as "node", so it is told apart only by its command-line flag.
    "node_patientwise": (
        model_neural_ode.NeuralODE_INR,
        model_neural_ode_translation.NeuralODETranslationINR,
    ),
}
# One embedding per patient (all its lesions at once), time in days since the
# patient's first scan; scored in a crop around the target lesion, see
# _load_patient_wise_target_volume.
PATIENT_WISE_FAMILY = "node_patientwise"


def _flag(family: str) -> str:
    """Command-line spelling of a family name (node_patientwise -> node-patientwise)."""
    return family.replace("_", "-")
# Observation-conditioned point models (Point-LSTM and its Mamba variant):
# same interface, so the same inference, embedding-test and plotting code.
POINT_FAMILIES = ("plstm", "pmamba")
EMBEDDING_SUPPORTED_FAMILIES = {"inr", "node", "lstm", *POINT_FAMILIES, PATIENT_WISE_FAMILY}
# "last_scan" = dilation with rate 0, i.e. the last observed mask unchanged.
BASELINE_NAMES = (
    "last_scan",
    "dilation_global",
    "dilation_lesion_specific",
)
# New-lesion embedding tests, same protocol as new_patient_fit.py
# (utils/new_lesion_fit.py): YG_69FMUN9PHHKE_2 + PROTEAS lesions.
#   "trajectory"    -> embedding_trajectory_*: fit quality, the embedding is
#                      fitted on all scans and scored on the same scans
#                      (INR / NODE / LSTM); the Point-LSTM / Point-Mamba
#                      and the baselines predict scans 2..n, each from the
#                      scans before it
#   "extrapolation" -> embedding_extrapolation_*: fitted on all scans but the
#                      last, the last one is predicted (all models + baselines)
EMBEDDING_TRAJECTORY = NEW_LESION
# Families fitted with --embedding-fit improved (dense crop target, threshold
# calibration, candidate selection; see utils/embedding_fit_dense.py). The LSTM
# keeps the arena fit (it fits whole grids, not points).
IMPROVED_FIT_FAMILIES = ("inr", "node", PATIENT_WISE_FAMILY)
VALIDATION_CACHE_DIR = (
    Path(__file__).resolve().parent / "cache" / "validation_arena"
)
CACHE_VERSION = 2
# Baselines: continuous mm dilation (cache entries of the old voxel steps are not reused)
DILATION_CACHE_KEY = "dilation-mm-v1"


# Inner loops (grid chunks, fit epochs) get bars that vanish when done; the
# outer loops (targets, cases, fits) keep theirs as a record in the log.
_TRANSIENT_UNITS = ("chunks", "epochs")


def _print_progress(iterable, description, unit, **_unused):
    """tqdm bar over ``iterable``; nested bars stack below their parent."""
    return tqdm(
        iterable,
        desc=description,
        unit=f" {unit}",
        leave=unit not in _TRANSIENT_UNITS,
        dynamic_ncols=True,
        mininterval=1.0,
        file=sys.stderr,
    )


def print(*args, sep=" ", end="\n", file=None, flush=False):  # noqa: A001
    """Module-wide print that does not break the tqdm bars."""
    tqdm.write(sep.join(str(arg) for arg in args), file=file, end=end)


@dataclass(frozen=True)
class EvaluationCase:
    lesion_id: str
    trajectory: Any
    split: str
    target_date: str
    days_from_endpoint: int | float | None
    history_dates: tuple[str, ...]
    extrapolation_timepoints: int | None = None


@dataclass(frozen=True)
class TargetVolume:
    labels: np.ndarray
    time_point: float
    center_phys: np.ndarray
    inverse_affine: np.ndarray
    # Voxels that are scored (None = all); used by the patient-wise model.
    evaluate: np.ndarray | None = None


@dataclass
class LoadedModel:
    family: str
    run_id: str
    model: torch.nn.Module
    params: dict[str, str]


def _literal_param(params: dict[str, str], key: str, default: Any) -> Any:
    value = params.get(key)
    if value is None:
        return default
    try:
        return ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return value


def _find_model_artifacts(client: MlflowClient, run_id: str) -> list[str]:
    found = []
    pending = [("", 0)]
    while pending:
        path, depth = pending.pop()
        if depth > 5:
            continue
        for artifact in client.list_artifacts(run_id, path):
            if artifact.is_dir:
                pending.append((artifact.path, depth + 1))
            elif Path(artifact.path).name == "MLmodel":
                found.append(str(Path(artifact.path).parent))
    return sorted(set(found))


def _load_validation_model(model_uri: str, device: torch.device) -> torch.nn.Module:
    validation_modules = {
        "utils.model_neural_ode": model_neural_ode,
        "utils.model_neural_ode_translation": model_neural_ode_translation,
    }
    original_modules = {
        name: sys.modules.get(name) for name in validation_modules
    }
    sys.modules.update(validation_modules)
    try:
        return mlflow.pytorch.load_model(model_uri, map_location=device)
    finally:
        for name, module in original_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _load_model(
    client: MlflowClient,
    family: str,
    run_id: str,
    artifact: str | None,
    device: torch.device,
) -> LoadedModel:
    run = client.get_run(run_id)
    params = dict(run.data.params)
    model_path = artifact or params.get("model_save_name")
    if model_path is None:
        candidates = _find_model_artifacts(client, run_id)
        if len(candidates) != 1:
            raise ValueError(
                f"Run {run_id} has {len(candidates)} MLflow model artifacts. "
                f"Specify --{_flag(family)}-artifact explicitly. Found: {candidates}"
            )
        model_path = candidates[0]

    model_uri = f"runs:/{run_id}/{model_path}" if model_path else f"runs:/{run_id}"
    # Loading a runs:/ URI directly leaves a full copy of the model in the temp
    # folder on every call (~280 MB for a NODE); download into a folder that is
    # removed after loading.
    with tempfile.TemporaryDirectory() as download_dir:
        local_path = mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri, dst_path=download_dir
        )
        model = _load_validation_model(local_path, device)
    if family == "plstm" and isinstance(model, PointMamba):
        raise TypeError(
            f"Run {run_id} is a Point-Mamba (a PointLSTM subclass); pass it as --pmamba-run-id."
        )
    if not isinstance(model, MODEL_CLASSES[family]):
        expected = ", ".join(cls.__name__ for cls in MODEL_CLASSES[family])
        raise TypeError(
            f"Run {run_id} artifact {model_path!r} loaded as "
            f"{type(model).__name__}; expected {family} model ({expected})."
        )
    model.to(device).eval()
    return LoadedModel(family, run_id, model, params)


def _selected_trajectories(
    dataloader: MRI_Dataloader, params: dict[str, str]
) -> dict[str, Any]:
    min_scans = int(
        _literal_param(params, "lesion_trajectories_with_more_than_n_scans", 6)
    )
    only_growing = bool(_literal_param(params, "use_only_growing_lesions", True))
    dataloader.cache_lesion_trajectories_from_n_scans(
        n_scans=min_scans, only_growing=only_growing
    )
    assert dataloader.cache_lesion_trajectories is not None
    return {
        f"{trajectory.patient_id}_{trajectory.label_id}": trajectory
        for trajectory in dataloader.cache_lesion_trajectories
    }


def _validation_samples() -> dict[str, dict[str, Any]]:
    with open(DatasetPaths().validation_samples(), encoding="utf-8") as file:
        samples = json.load(file)
    return {
        f"{sample['Patient']}_{sample['Lesion']}": sample for sample in samples
    }


def _load_target_volume(case: EvaluationCase) -> TargetVolume:
    (labels, time_point), affine = case.trajectory.load_labels_for_inr(
        selected_date=case.target_date,
        absolute_day_number=True,
        affine=True,
    )
    labels = np.asarray(labels, dtype=np.float32)
    voxel_center = (np.asarray(labels.shape, dtype=np.float64) - 1.0) / 2.0
    center_phys = affine[:3, :3] @ voxel_center + affine[:3, 3]
    return TargetVolume(
        labels=labels,
        time_point=float(time_point),
        center_phys=center_phys,
        inverse_affine=np.linalg.inv(affine),
    )


def _make_cases(
    shared_trajectories: dict[str, Any],
    validation_samples: dict[str, dict[str, Any]],
    split: str,
) -> list[EvaluationCase]:
    cases = []
    for lesion_id, trajectory in sorted(shared_trajectories.items()):
        if lesion_id not in validation_samples:
            continue
        dates = list(
            trajectory.allowed_dates
            if hasattr(trajectory, "allowed_dates")
            else trajectory.dates
        )
        sample = validation_samples[lesion_id]
        if split in ("both", "interpolation"):
            target_index = int(sample["interpolation"])
            if target_index != -1:
                if not 0 <= target_index < len(dates):
                    raise ValueError(
                        f"Invalid interpolation index for lesion {lesion_id}."
                    )
                target_date = str(dates[target_index])
                history = tuple(str(date) for date in dates[:target_index])
                if not history:
                    history = (target_date,)
                cases.append(
                    EvaluationCase(
                        lesion_id,
                        trajectory,
                        "interpolation",
                        target_date,
                        None,
                        history,
                    )
                )
        if split in ("both", "extrapolation"):
            held_out_list = [str(date) for date in sample["extrapolation_dates"]]
            held_out_dates = set(held_out_list)
            held_out_steps = sample["extrapolation_T_minus"]
            interpolation_index = int(sample["interpolation"])
            # -1 means the lesion has no interpolation scan.
            interpolation_date = (
                str(dates[interpolation_index]) if interpolation_index != -1 else None
            )
            if interpolation_date is not None and interpolation_date in held_out_dates:
                raise ValueError(
                    f"{lesion_id}: interpolation date {interpolation_date} is also "
                    "an extrapolation date."
                )
            history = tuple(
                str(date)
                for date in dates
                if str(date) not in held_out_dates
                and str(date) != interpolation_date
            )
            for step, date in zip(held_out_steps, held_out_list):
                cases.append(
                    EvaluationCase(
                        lesion_id,
                        trajectory,
                        "extrapolation",
                        str(date),
                        float(step),
                        history,
                        len(held_out_dates),
                    )
                )
    return cases


def _horizon_days(case: EvaluationCase) -> int:
    """Days from the lesion's last training scan to the target scan."""
    return (
        datetime.date.fromisoformat(case.target_date)
        - datetime.date.fromisoformat(case.history_dates[-1])
    ).days


def _drop_long_horizons(cases: list[EvaluationCase], max_days: float) -> list[EvaluationCase]:
    """Cases without extrapolation targets more than ``max_days`` after their
    lesion's last training scan.

    A lesion's extrapolation weight is its number of targets, so every kept
    extrapolation case gets the count its lesion has left, as if the skipped
    targets were not part of the validation set. Interpolation cases are kept.
    """
    kept = []
    for case in cases:
        if case.split == "extrapolation" and _horizon_days(case) > max_days:
            print(
                f"Excluded {case.lesion_id} {case.target_date}: "
                f"{_horizon_days(case)} days after the last training scan."
            )
        else:
            kept.append(case)
    remaining = Counter(case.lesion_id for case in kept if case.split == "extrapolation")
    return [
        dataclasses.replace(case, extrapolation_timepoints=remaining[case.lesion_id])
        if case.split == "extrapolation" else case
        for case in kept
    ]


def _dilation_growth_rates(
    trajectories: dict[str, Any],
    validation_samples: dict[str, dict[str, Any]],
) -> tuple[float, dict[str, float]]:
    """Estimate rates from training dates only, excluding validation targets."""
    lesion_rates = {}
    for lesion_id, trajectory in trajectories.items():
        training_dates = _training_dates_for_rate(trajectory, validation_samples)
        lesion_rates[lesion_id] = float(
            calculate_lesion_growth_rate_mm(trajectory, training_dates)
        )
    if not lesion_rates:
        raise ValueError("Cannot calculate dilation growth rates without trajectories.")
    return float(np.mean(list(lesion_rates.values()))), lesion_rates


def _training_dates_for_rate(
    trajectory: Any,
    validation_samples: dict[str, dict[str, Any]],
) -> list[str]:
    dates = [
        str(date)
        for date in (
            trajectory.allowed_dates
            if hasattr(trajectory, "allowed_dates")
            else trajectory.dates
        )
    ]
    lesion_id = f"{trajectory.patient_id}_{trajectory.label_id}"
    sample = validation_samples.get(lesion_id)
    if sample is None:
        training_dates = dates
    else:
        held_out_dates = set(str(date) for date in sample["extrapolation_dates"])
        interpolation_index = int(sample["interpolation"])
        if interpolation_index != -1:
            if not 0 <= interpolation_index < len(dates):
                raise ValueError(f"Invalid interpolation index for lesion {lesion_id}.")
            held_out_dates.add(str(dates[interpolation_index]))
        training_dates = [date for date in dates if date not in held_out_dates]
    if len(training_dates) < 2:
        raise ValueError(
            f"Cannot estimate a dilation growth rate for {lesion_id}: "
            f"only {len(training_dates)} training scan(s) remain after "
            "excluding validation timepoints."
        )
    return training_dates


def _baseline_growth_rate(
    model_name: str, global_rate: float, lesion_rate: float
) -> float:
    if model_name == "last_scan":
        return 0.0
    if model_name == "dilation_global":
        return global_rate
    return lesion_rate


def _seed_embedding_fit(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _patient_wise_settings(loaded: LoadedModel) -> tuple[str, str, float]:
    """(validation protocol, prepared data root, crop margin in mm) of a
    patient-wise run, as train_ode_patientwise.py used them. Runs from before
    the protocols existed trained on the "lesion" data."""
    protocol = loaded.params.get("validation_protocol", "lesion")
    margin_mm = float(loaded.params.get("validation_crop_margin_mm", 10.0))
    return protocol, patient_wise_root(protocol), margin_mm


def _patient_time_origin(trajectory: Any, root: str) -> datetime.date:
    """Time origin of the patient-wise model: the patient's first scan. From
    the prepared index if the patient is in it (as in training), else (new
    patients, e.g. PROTEAS) the first scan folder of the patient; the two agree
    for every prepared patient."""
    if trajectory.patient_id in load_patient_index(root):
        return patient_first_date(trajectory.patient_id, root).date()
    folder = Path(trajectory.path).parent
    scans = sorted(
        path.name for path in folder.iterdir() if (path / "trajectory.nii.gz").is_file()
    )
    if not scans:
        raise FileNotFoundError(f"No scans of {trajectory.patient_id} in {folder}.")
    return datetime.date.fromisoformat(scans[0])


def _patient_wise_training_patients(loaded: LoadedModel) -> set[str]:
    """Patients whose prepared files the run trained on: the patients of its
    selected lesions (train_ode_patientwise.py). Every tracked lesion of them
    was a training positive, so none of them is a new lesion for this model."""
    return {
        trajectory.patient_id
        for trajectory in _selected_trajectories(MRI_Dataloader(), loaded.params).values()
    }


def _patient_wise_basis(loaded: LoadedModel) -> torch.Tensor:
    """Trained embedding rows of a patient-wise run: its training patients and,
    for lesion_copy_cutoff, their evaluation copies (as PatientDataset)."""
    _, root, _ = _patient_wise_settings(loaded)
    patients = _patient_wise_training_patients(loaded)
    index = load_patient_index(root)
    files = patients | {
        file_id for file_id, entry in index.items()
        if entry.get("copy_of_lesion") is not None and entry.get("source_patient_id") in patients
    }
    return torch.tensor(sorted({training_embedding_id(f, root) for f in files}), dtype=torch.long)


def _load_patient_wise_target_volume(
    case: EvaluationCase, root: str, crop_margin_mm: float
) -> TargetVolume:
    """Target of the patient-wise model, scored like
    utils.dataloader_patient.PatientLesionCropValidationDataset (the
    validation of train_ode_patientwise.py), on the arena grid:

    - time = days since the patient's first scan (not the lesion's);
    - only grid points in the box around the target lesion (+ crop_margin_mm)
      are scored; if the lesion is absent on the target scan, the box around
      its union over all scans;
    - points on voxels of other labelled lesions are not scored, as the model
      predicts all of the patient's lesions at once.
    """
    trajectory = case.trajectory
    folder = Path(trajectory.path).parent
    image = nib.load(str(folder / case.target_date / "trajectory.nii.gz"))
    affine = image.affine
    volume = np.asarray(image.dataobj)
    target = volume == trajectory.label_id
    roi = np.argwhere(target)
    if len(roi) == 0:
        union = np.zeros(volume.shape, bool)
        for date in trajectory.dates:
            union |= np.asarray(
                nib.load(str(folder / str(date) / "trajectory.nii.gz")).dataobj
            ) == trajectory.label_id
        roi = np.argwhere(union)
    if len(roi) == 0:
        raise ValueError(f"Lesion {case.lesion_id} is absent from all scans.")

    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    pad = np.ceil(crop_margin_mm / spacing).astype(np.int64)
    start = np.maximum(roi.min(0) - pad, 0)
    stop = np.minimum(roi.max(0) + pad + 1, volume.shape)
    crop = tuple(slice(int(a), int(b)) for a, b in zip(start, stop))
    evaluate = np.zeros(volume.shape, dtype=np.uint8)
    evaluate[crop] = (volume[crop] == 0) | target[crop]

    voxel_center = (np.asarray(volume.shape, dtype=np.float64) - 1.0) / 2.0
    days = (
        datetime.date.fromisoformat(case.target_date) - _patient_time_origin(trajectory, root)
    ).days
    return TargetVolume(
        labels=target.astype(np.float32),
        time_point=float(days),
        center_phys=affine[:3, :3] @ voxel_center + affine[:3, 3],
        inverse_affine=np.linalg.inv(affine),
        evaluate=evaluate,
    )


def _grid_points(
    target_volume: TargetVolume,
    start: int,
    end: int,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    """One chunk of the uniform cube: model xyz and the voxel coordinates of
    the same physical points in the target volume."""
    flat_indices = np.arange(start, end, dtype=np.int64)
    plane_size = resolution * resolution
    index_0 = flat_indices // plane_size
    index_1 = (flat_indices // resolution) % resolution
    index_2 = flat_indices % resolution
    scale = 2.0 / (resolution - 1)
    xyz = np.stack(
        (
            -1.0 + index_0 * scale,
            -1.0 + index_1 * scale,
            -1.0 + index_2 * scale,
        ),
        axis=1,
    ).astype(np.float32)

    physical_coords = target_volume.center_phys + xyz.astype(np.float64) * 100.0
    voxel_coords = (
        target_volume.inverse_affine[:3, :3] @ physical_coords.T
        + target_volume.inverse_affine[:3, 3:4]
    )
    return xyz, voxel_coords


def _coordinates_and_labels(
    target_volume: TargetVolume,
    start: int,
    end: int,
    resolution: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Create one uniform-cube coordinate chunk and sample its binary target."""
    xyz, voxel_coords = _grid_points(target_volume, start, end, resolution)
    target = map_coordinates(
        target_volume.labels,
        voxel_coords,
        order=0,
        mode="constant",
        cval=0.0,
    ) > 0.5

    model_coords = np.concatenate(
        (
            xyz,
            np.full(
                (len(xyz), 1), target_volume.time_point, dtype=np.float32
            ),
        ),
        axis=1,
    )
    return model_coords, target


def _dice_sums(
    sums: dict[str, float],
    probabilities: np.ndarray,
    targets: np.ndarray,
) -> None:
    probabilities = np.clip(probabilities.astype(np.float64, copy=False), 0.0, 1.0)
    targets = targets.astype(bool, copy=False)
    sums["target"] += float(targets.sum())
    predicted = probabilities >= 0.5
    sums["hard_prediction"] += int(predicted.sum())
    sums["hard_intersection"] += int(np.logical_and(predicted, targets).sum())


def _dice_results(sums: dict[str, float]) -> float:
    return (
        2.0 * sums["hard_intersection"] + 1e-6
    ) / (sums["hard_prediction"] + sums["target"] + 1e-6)


def _cache_run_component(run_id: str) -> str:
    component = "".join(
        character if character.isalnum() or character in "._-" else "_"
        for character in run_id
    )
    return component or "unknown-run"


def _prediction_cache_path(
    run_id: str,
    model_name: str,
    case: EvaluationCase,
    resolution: int,
    chunk_size: int,
    device: torch.device,
    growth_rate: float | None = None,
    inference_key: str | None = None,
    long_horizon: bool = False,
) -> Path:
    cache_key = json.dumps(
        {
            "version": CACHE_VERSION,
            # only in the key when set, so the regular caches stay valid
            **({"long_horizon_prediction": True} if long_horizon else {}),
            "run_id": run_id,
            "model": model_name,
            "lesion_id": case.lesion_id,
            "split": case.split,
            "target_date": case.target_date,
            "days_from_endpoint": case.days_from_endpoint,
            "history_dates": case.history_dates,
            "resolution": resolution,
            "chunk_size": chunk_size,
            "device": str(device),
            "growth_rate": growth_rate,
            "inference_key": inference_key,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    run_dir = VALIDATION_CACHE_DIR / _cache_run_component(run_id)
    return run_dir / f"{digest}.npz"


def _load_cached_masks(
    path: Path, point_count: int
) -> tuple[np.ndarray, np.ndarray] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as cache:
        cached_point_count = int(cache["point_count"])
        if cached_point_count != point_count:
            raise ValueError(
                f"Cached evaluation at {path} has {cached_point_count} points; "
                f"expected {point_count}."
            )
        expected_bytes = (point_count + 7) // 8
        predictions = np.asarray(cache["predictions"], dtype=np.uint8)
        targets = np.asarray(cache["targets"], dtype=np.uint8)
        if predictions.size != expected_bytes or targets.size != expected_bytes:
            raise ValueError(f"Cached evaluation at {path} has invalid mask data.")
        return (
            np.unpackbits(predictions, count=point_count).astype(bool, copy=False),
            np.unpackbits(targets, count=point_count).astype(bool, copy=False),
        )


def _save_cached_masks(
    path: Path,
    point_count: int,
    predictions: np.ndarray,
    targets: np.ndarray,
) -> None:
    predictions = np.asarray(predictions, dtype=bool).reshape(-1)
    targets = np.asarray(targets, dtype=bool).reshape(-1)
    if predictions.size != point_count or targets.size != point_count:
        raise ValueError(
            "Evaluation masks do not match the requested number of query points."
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, suffix=".npz", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.savez_compressed(
                temporary_file,
                point_count=np.int64(point_count),
                predictions=np.packbits(predictions),
                targets=np.packbits(targets),
            )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _cached_case_sums(
    path: Path,
    case: EvaluationCase,
    point_count: int,
    infer: Callable[
        [TargetVolume], tuple[np.ndarray, np.ndarray]
    ],
    load_target: Callable[[EvaluationCase], TargetVolume] = _load_target_volume,
) -> dict[str, float]:
    masks = _load_cached_masks(path, point_count)
    if masks is None:
        target_volume = load_target(case)
        masks = infer(target_volume)
        _save_cached_masks(path, point_count, *masks)

    sums: dict[str, float] = {
        "target": 0.0,
        "hard_prediction": 0.0,
        "hard_intersection": 0.0,
    }
    _dice_sums(sums, *masks)
    return sums


def _embedding_fit_loss_key() -> dict[str, Any]:
    """The fitting loss of _fit_embedding, for the embedding cache keys.

    "v2" is Loss_BCE_Dice matching utils/loss_node.py (Dice weighted by the
    pos_weight). Embeddings cached before the loss was in the key were fitted
    with the per-batch pos_weight and an unweighted Dice, and are not reused.
    """
    criterion = Loss_BCE_Dice()
    return {
        "name": "Loss_BCE_Dice-v2",
        "dynamic_pos_weight": criterion.use_dynamic_pos_weight,
        "pos_weight": criterion.pos_weight,
        "max_pos_weight": criterion.max_pos_weight,
    }


def _embedding_cache_path(
    loaded: LoadedModel,
    args: argparse.Namespace,
    lesion_id: str,
    trajectory_dates: list[str],
    device: torch.device,
    long_horizon: bool = False,
) -> Path:
    cache_key = json.dumps(
        {
            "version": CACHE_VERSION,
            # only in the key when set, so the regular caches stay valid
            **({"long_horizon_prediction": True} if long_horizon else {}),
            "run_id": loaded.run_id,
            "model": loaded.family,
            "epochs": args.embedding_epochs,
            "combination_epochs": args.embedding_combination_epochs,
            "learning_rate": args.embedding_lr,
            "batch_size": args.embedding_batch_size,
            "samples_per_epoch": args.embedding_samples_per_epoch,
            "seed": args.embedding_seed,
            # only in the key when set, so --embedding-min-lr 0 reuses the
            # embeddings cached before the early stop existed
            **({"min_lr": args.embedding_min_lr} if args.embedding_min_lr > 0 else {}),
            "trajectory": lesion_id,
            "trajectory_dates": trajectory_dates,
            "protocol": NEW_LESION_PROTOCOL,
            # support without the other lesions, time since the patient's first scan
            **({"patient_wise_fit": "v1"} if loaded.family == PATIENT_WISE_FAMILY else {}),
            "device": str(device),
            "loss": _embedding_fit_loss_key(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    run_dir = VALIDATION_CACHE_DIR / _cache_run_component(loaded.run_id)
    return run_dir / f"embedding-{digest}.npy"


def _load_or_fit_embedding(
    path: Path,
    device: torch.device,
    fit: Callable[[], torch.Tensor],
) -> torch.Tensor:
    if path.is_file():
        embedding = np.load(path, allow_pickle=False)
        if embedding.ndim != 1 or not np.isfinite(embedding).all():
            raise ValueError(f"Cached embedding at {path} is invalid.")
        return torch.from_numpy(embedding).to(device)

    fitted_embedding = fit()
    embedding_array = (
        fitted_embedding.detach().to(device="cpu", dtype=torch.float32).numpy()
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", dir=path.parent, suffix=".npy", delete=False
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            np.save(temporary_file, embedding_array, allow_pickle=False)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()
    return fitted_embedding


def _improved_embedding_cache_path(
    loaded: LoadedModel,
    args: argparse.Namespace,
    lesion_id: str,
    trajectory_dates: list[str],
    device: torch.device,
    long_horizon: bool = False,
) -> Path:
    """Cache of the --embedding-fit improved result (chosen embedding + threshold)."""
    cache_key = json.dumps(
        {
            "version": CACHE_VERSION,
            "fit": "improved-v1",
            "arena_fit": _embedding_cache_path(
                loaded, args, lesion_id, trajectory_dates, device, long_horizon
            ).stem,
            "improved_epochs": args.embedding_improved_epochs,
            "dense_margin_mm": args.embedding_dense_margin_mm,
            "dense_bce_weight": args.embedding_dense_bce_weight,
            "dense_negatives": args.embedding_dense_negatives,
            "scheduler_patience": args.embedding_scheduler_patience,
            "threshold_calibration": not args.no_embedding_threshold_calibration,
            "safety_net": not args.no_embedding_safety_net,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    digest = hashlib.sha256(cache_key.encode("utf-8")).hexdigest()
    return VALIDATION_CACHE_DIR / _cache_run_component(loaded.run_id) / f"embedding-improved-{digest}.npz"


def _load_improved_embedding(
    path: Path, device: torch.device
) -> tuple[torch.Tensor, float, dict[str, Any]] | None:
    if not path.is_file():
        return None
    with np.load(path, allow_pickle=False) as data:
        embedding = data["embedding"]
        details = json.loads(str(data["details"]))
    if embedding.ndim != 1 or not np.isfinite(embedding).all():
        raise ValueError(f"Cached embedding at {path} is invalid.")
    return torch.from_numpy(embedding).to(device), float(details["threshold"]), details


def _save_improved_embedding(path: Path, embedding: torch.Tensor, details: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(mode="wb", dir=path.parent, suffix=".npz", delete=False) as file:
            temporary_path = Path(file.name)
            np.savez(
                file,
                embedding=embedding.detach().to(device="cpu", dtype=torch.float32).numpy(),
                details=np.asarray(json.dumps(details)),
            )
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()


def _embedding_fingerprint(embedding: torch.Tensor) -> str:
    embedding_array = (
        embedding.detach().to(device="cpu", dtype=torch.float32).contiguous().numpy()
    )
    return hashlib.sha256(embedding_array.tobytes()).hexdigest()


def _embedding_case(info: dict[str, Any], target_date: str) -> EvaluationCase:
    """Held-out scan of a new-lesion task; history = the support scans."""
    return EvaluationCase(
        info["lesion_id"],
        info["trajectory"],
        info["split"],
        target_date,
        None,
        tuple(info["support"]),
        # the extrapolation average weights lesions by their held-out count
        len(info["heldout_dates"]) if info["split"] == "extrapolation" else None,
    )


def _embedding_target_cases(info: dict[str, Any]) -> list[EvaluationCase]:
    """Scored scans of a new-lesion task for the models that fit NOTHING
    (Point-LSTM / Point-Mamba, baselines): each scan is predicted from the
    observed scans before it. Extrapolation: the held-out scans from all
    support scans (as _embedding_case). Trajectory: every growth scan but the
    first, each from the scans before it (the first has no history)."""
    if info["heldout_scans"] > 0:
        return [_embedding_case(info, date) for date in info["heldout_dates"]]
    support = list(info["support"])
    return [
        EvaluationCase(info["lesion_id"], info["trajectory"], info["split"], date, None,
                       tuple(support[:position]), None)
        for position, date in enumerate(support) if position > 0
    ]


def _summary_metrics(rows: list[dict[str, Any]], model_name: str) -> dict[str, float]:
    metrics = {}
    for split in ("interpolation", "extrapolation", "trajectory"):
        split_rows = [
            row
            for row in rows
            if row["model"] == model_name and row["split"] == split
        ]
        if not split_rows:
            continue
        prefix = f"{model_name}_{split}"
        dice_score = _average_metric(split_rows, "dice_score")
        volume_errors = [
            row["wrongly_predicted_volume_cm3"] for row in split_rows
        ]
        metrics.update(
            {
                f"{prefix}_dice_loss": 1.0 - dice_score,
                f"{prefix}_dice_score": dice_score,
                f"{prefix}_median_wrongly_predicted_volume_cm3": float(
                    np.median(volume_errors)
                ),
                f"{prefix}_average_wrongly_predicted_volume_cm3": float(
                    _average_metric(split_rows, "wrongly_predicted_volume_cm3")
                ),
                f"{prefix}_wrongly_predicted_volume_cm3": float(
                    np.sum(volume_errors)
                ),
            }
        )
    return metrics


def _extrapolation_weights(rows: list[dict[str, Any]]) -> dict[str, float]:
    timepoints_by_lesion: dict[str, int] = {}
    for row in rows:
        lesion_id = row["lesion_id"]
        timepoint_count = row["extrapolation_timepoints"]
        if timepoint_count is None or timepoint_count < 1:
            raise ValueError(
                f"Invalid extrapolation timepoint count for lesion {lesion_id}."
            )
        previous_count = timepoints_by_lesion.setdefault(
            lesion_id, int(timepoint_count)
        )
        if previous_count != timepoint_count:
            raise ValueError(
                f"Inconsistent extrapolation timepoint count for lesion {lesion_id}."
            )
    max_timepoints = max(timepoints_by_lesion.values())
    return {
        lesion_id: timepoint_count / max_timepoints
        for lesion_id, timepoint_count in timepoints_by_lesion.items()
    }


def _average_metric(rows: list[dict[str, Any]], metric: str) -> float:
    if rows[0]["split"] != "extrapolation":
        return float(np.mean([row[metric] for row in rows]))

    values_by_lesion: dict[str, list[float]] = {}
    for row in rows:
        values_by_lesion.setdefault(row["lesion_id"], []).append(row[metric])
    weights = _extrapolation_weights(rows)
    lesion_averages = [
        float(np.mean(values)) for values in values_by_lesion.values()
    ]
    lesion_weights = [weights[lesion_id] for lesion_id in values_by_lesion]
    return float(np.average(lesion_averages, weights=lesion_weights))


def _project_onto_simplex(values: torch.Tensor) -> torch.Tensor:
    sorted_values, _ = torch.sort(values, descending=True)
    cumulative = torch.cumsum(sorted_values, dim=0)
    indices = torch.arange(
        1, values.numel() + 1, device=values.device, dtype=values.dtype
    )
    active = sorted_values - (cumulative - 1) / indices > 0
    last_active = torch.nonzero(active, as_tuple=False)[-1, 0]
    threshold = (cumulative[last_active] - 1) / (last_active + 1)
    return torch.clamp(values - threshold, min=0)


def _infer_continuous_model(
    loaded: LoadedModel,
    target_volume: TargetVolume,
    patient_idx: int,
    resolution: int,
    chunk_size: int,
    device: torch.device,
    embedding_override: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    count = resolution**3
    predictions = np.empty(count, dtype=bool)
    target_mask = np.empty(count, dtype=bool)
    patient_tensor = torch.tensor([patient_idx], dtype=torch.long, device=device)

    hook = (
        _embedding_override(loaded.model, embedding_override)
        if embedding_override is not None
        else None
    )
    try:
        with torch.inference_mode():
            for start in _print_progress(
                range(0, count, chunk_size),
                f"{loaded.family} {target_volume.time_point:g}d grid",
                "chunks",
            ):
                end = min(start + chunk_size, count)
                coords, chunk_targets = _coordinates_and_labels(
                    target_volume, start, end, resolution
                )
                coords_tensor = torch.from_numpy(coords).unsqueeze(0).to(device)
                logits = loaded.model(coords_tensor, patient_tensor).reshape(-1)
                probabilities = torch.sigmoid(logits).cpu().numpy()
                predictions[start:end] = probabilities >= threshold
                target_mask[start:end] = chunk_targets
    finally:
        if hook is not None:
            hook.remove()
    return predictions, target_mask


def _infer_patient_wise(
    loaded: LoadedModel,
    target_volume: TargetVolume,
    embedding_id: int,
    resolution: int,
    chunk_size: int,
    device: torch.device,
    embedding_override: torch.Tensor | None = None,
    threshold: float = 0.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Patient-wise model on the uniform grid. Points outside the scored region
    (target_volume.evaluate) are False in both masks, so they add nothing to
    the Dice or the volumes; the model runs only on the scored points.
    ``embedding_override``: a fitted embedding (new-lesion tests)."""
    if target_volume.evaluate is None:
        raise ValueError("The patient-wise model needs a target with a scored region.")
    count = resolution**3
    predictions = np.zeros(count, dtype=bool)
    target_mask = np.zeros(count, dtype=bool)
    embedding_tensor = torch.tensor([embedding_id], dtype=torch.long, device=device)
    hook = (
        _embedding_override(loaded.model, embedding_override)
        if embedding_override is not None
        else None
    )
    try:
        with torch.inference_mode():
            for start in _print_progress(
                range(0, count, chunk_size),
                f"{loaded.family} {target_volume.time_point:g}d grid",
                "chunks",
            ):
                end = min(start + chunk_size, count)
                xyz, voxel_coords = _grid_points(target_volume, start, end, resolution)
                scored = map_coordinates(
                    target_volume.evaluate, voxel_coords, order=0, mode="constant", cval=0
                ) > 0
                if not scored.any():
                    continue
                chunk_targets = map_coordinates(
                    target_volume.labels, voxel_coords, order=0, mode="constant", cval=0.0
                ) > 0.5
                coords = np.concatenate(
                    (
                        xyz[scored],
                        np.full((int(scored.sum()), 1), target_volume.time_point, dtype=np.float32),
                    ),
                    axis=1,
                )
                coords_tensor = torch.from_numpy(coords).unsqueeze(0).to(device)
                logits = loaded.model(coords_tensor, embedding_tensor).reshape(-1)
                chunk_predictions = np.zeros(end - start, dtype=bool)
                chunk_predictions[scored] = torch.sigmoid(logits).cpu().numpy() >= threshold
                predictions[start:end] = chunk_predictions
                target_mask[start:end] = chunk_targets & scored
    finally:
        if hook is not None:
            hook.remove()
    return predictions, target_mask


def _infer_dilation_baseline(
    case: EvaluationCase,
    target_volume: TargetVolume,
    growth_rate: float,
    resolution: int,
    chunk_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Last observed mask of ``case``, dilated by growth_rate * elapsed days."""
    trajectory = case.trajectory
    dates = list(
        trajectory.allowed_dates
        if hasattr(trajectory, "allowed_dates")
        else trajectory.dates
    )
    history_dates = case.history_dates or tuple(str(date) for date in dates)
    base_date = history_dates[-1]
    (base_labels, base_time), affine = trajectory.load_labels_for_inr(
        selected_date=str(base_date),
        absolute_day_number=True,
        affine=True,
    )
    base_mask = np.asarray(base_labels) > 0.5
    elapsed_days = max(0.0, target_volume.time_point - float(base_time))
    # Continuous growth in mm (equivalent-sphere radius rate, physical distance):
    # the old round(days * voxel_rate) binary_dilation rounded most targets to
    # 0 steps and grew 5 mm along z per step on 0.45 x 0.45 x 5 mm scans.
    predicted_mask = dilate_mm(base_mask, affine, elapsed_days * growth_rate)

    volume_center_voxel = (np.asarray(base_mask.shape, dtype=np.float64) - 1) / 2
    volume_center_phys = affine[:3, :3] @ volume_center_voxel + affine[:3, 3]
    inverse_affine = np.linalg.inv(affine)
    count = resolution**3
    predictions = np.empty(count, dtype=bool)
    targets_array = np.empty(count, dtype=bool)

    for start in range(0, count, chunk_size):
        end = min(start + chunk_size, count)
        coords, targets = _coordinates_and_labels(
            target_volume, start, end, resolution
        )
        physical_coords = (
            volume_center_phys + coords[:, :3].astype(np.float64) * 100.0
        )
        physical_homogeneous = np.concatenate(
            (physical_coords, np.ones((len(coords), 1))), axis=1
        )
        voxel_coords = physical_homogeneous @ inverse_affine.T
        pixel_coords = np.rint(voxel_coords[:, :3]).astype(np.int64)
        pixel_coords = np.clip(
            pixel_coords, 0, np.asarray(base_mask.shape, dtype=np.int64) - 1
        )
        sampled_mask = predicted_mask[
            pixel_coords[:, 0], pixel_coords[:, 1], pixel_coords[:, 2]
        ]
        predictions[start:end] = sampled_mask
        targets_array[start:end] = targets

    return predictions, targets_array


def _lstm_dataset(
    trajectories: list[Any],
    loaded: LoadedModel,
) -> LesionSequenceDataset:
    model = loaded.model
    grid_size = getattr(model, "grid_size", None)
    if grid_size is None:
        grid_size = model.decoder.out_size
    dataset_params = _literal_param(loaded.params, "dataset_params", {})
    if not isinstance(dataset_params, dict):
        dataset_params = {}
    return LesionSequenceDataset(
        trajectories,
        grid_size=tuple(grid_size),
        margin_mm=float(dataset_params.get("margin_mm", 20.0)),
        min_extent_mm=float(dataset_params.get("min_extent_mm", 80.0)),
        max_sequence_len=int(dataset_params.get("max_sequence_len", 6)),
    )


def _plot_lstm_contact_sheet(
    model: torch.nn.Module,
    trajectory: Any,
    sequence_dataset: LesionSequenceDataset,
    trajectory_index: int,
    output_path: Path,
    device: torch.device,
    embedding_override: torch.Tensor | None = None,
) -> None:
    from matplotlib import pyplot as plt
    from utils.train_plotting_lstm import plot_contanct_sheet

    dates = list(
        trajectory.allowed_dates
        if hasattr(trajectory, "allowed_dates")
        else trajectory.dates
    )
    if not dates:
        raise ValueError(
            f"Cannot plot LSTM contact sheet for "
            f"{trajectory.patient_id}_{trajectory.label_id}: no dates."
        )
    resampled = sequence_dataset._compute_resampled_trajectory(
        trajectory_index, dates
    )
    trajectory.grids = np.stack(
        [resampled["grids"][date] for date in dates], axis=0
    )[:, None]
    trajectory.times = np.asarray(
        [resampled["times"][date] for date in dates], dtype=np.float32
    )
    trajectory.embedding_id = sequence_dataset.get_embedding_id(trajectory)
    trajectory.canonical_center = resampled["center"]
    trajectory.canonical_extent_mm = float(resampled["extent"])

    plot_config = argparse.Namespace(
        device=device,
        time_evolution_steps=12,
        lstm_grid_size=tuple(sequence_dataset.grid_size),
        full_size_side_length=500,
        time_evolution_side_length=100,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hook = (
        _embedding_override(model, embedding_override)
        if embedding_override is not None
        else None
    )
    figure = None
    try:
        figure = plot_contanct_sheet(
            model,
            epoch=0,
            trj=trajectory,
            config=plot_config,
            final_side_length=True,
            jupyter_mode=False,
            output_path=str(output_path),
        )
    finally:
        if hook is not None:
            hook.remove()
        if figure is not None:
            plt.close(figure)


def _plot_continuous_contact_sheet(
    model: torch.nn.Module,
    trajectory: Any,
    embedding_id: int,
    output_path: Path,
    device: torch.device,
    embedding_override: torch.Tensor | None = None,
) -> None:
    from matplotlib import pyplot as plt
    from utils.train_plotting import plot_contanct_sheet

    trajectory.embedding_id = embedding_id
    plot_config = argparse.Namespace(
        device=device,
        time_evolution_steps=12,
        full_size_side_length=500,
        time_evolution_side_length=128,
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    hook = (
        _embedding_override(model, embedding_override)
        if embedding_override is not None
        else None
    )
    figure = None
    try:
        figure = plot_contanct_sheet(
            model,
            epoch=0,
            trj=trajectory,
            config=plot_config,
            final_side_length=False,
            jupyter_mode=False,
            output_path=str(output_path),
        )
    finally:
        if hook is not None:
            hook.remove()
        if figure is not None:
            plt.close(figure)


def _infer_lstm(
    loaded: LoadedModel,
    case: EvaluationCase,
    target_volume: TargetVolume,
    trajectory_index: int,
    sequence_dataset: LesionSequenceDataset,
    resolution: int,
    chunk_size: int,
    device: torch.device,
    embedding_override: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    if not case.history_dates:
        raise ValueError(
            f"No observed history for {case.lesion_id} at {case.target_date}."
        )
    dates_needed = list(dict.fromkeys((*case.history_dates, case.target_date)))
    resampled = sequence_dataset._compute_resampled_trajectory(
        trajectory_index, dates_needed
    )
    history_grids = np.stack(
        [resampled["grids"][date] for date in case.history_dates], axis=0
    )[:, None]
    history_times = np.asarray(
        [resampled["times"][date] for date in case.history_dates],
        dtype=np.float32,
    )
    target_time = float(resampled["times"][case.target_date])
    model = loaded.model
    patient_idx = sequence_dataset.get_embedding_id(case.trajectory)
    grids_tensor = torch.from_numpy(history_grids).unsqueeze(0).to(device)
    times_tensor = torch.from_numpy(
        np.concatenate((history_times, np.asarray([target_time], dtype=np.float32)))
    ).unsqueeze(0).to(device)
    patient_tensor = torch.tensor([patient_idx], dtype=torch.long, device=device)

    hook = (
        _embedding_override(model, embedding_override)
        if embedding_override is not None
        else None
    )
    try:
        with torch.inference_mode():
            logits = model(
                grids_tensor,
                times_tensor,
                patient_idx=patient_tensor,
                n_future=1,
            )[:, -1]
    finally:
        if hook is not None:
            hook.remove()

    extent = float(resampled["extent"])
    center = np.asarray(resampled["center"], dtype=np.float64)
    count = resolution**3
    predictions = np.empty(count, dtype=bool)
    targets_array = np.empty(count, dtype=bool)
    for start in _print_progress(
        range(0, count, chunk_size),
        f"LSTM {case.target_date} grid",
        "chunks",
    ):
        end = min(start + chunk_size, count)
        coords, targets = _coordinates_and_labels(
            target_volume, start, end, resolution
        )
        physical_coords = (
            target_volume.center_phys
            + coords[:, :3].astype(np.float64) * 100.0
        )
        normalized_axes = 2.0 * (physical_coords - center) / extent
        in_bounds = np.all(np.abs(normalized_axes) <= 1.0, axis=1)
        sample_grid = np.stack(
            (
                normalized_axes[:, 2],
                normalized_axes[:, 1],
                normalized_axes[:, 0],
            ),
            axis=1,
        ).astype(np.float32)
        sample_grid = torch.from_numpy(sample_grid).to(device).view(
            1, 1, 1, -1, 3
        )
        with torch.inference_mode():
            sampled_probabilities = F.grid_sample(
                torch.sigmoid(logits),
                sample_grid,
                mode="bilinear",
                padding_mode="zeros",
                align_corners=True,
            ).reshape(-1)
            probabilities = sampled_probabilities.cpu().numpy()
        probabilities[~in_bounds] = 0.0
        predictions[start:end] = probabilities >= 0.5
        targets_array[start:end] = targets
    return predictions, targets_array


def _point_lstm_ring_mm(loaded: LoadedModel) -> float:
    dataset_params = _literal_param(loaded.params, "dataset_params", {})
    if isinstance(dataset_params, dict):
        return float(dataset_params.get("ring_mm", 3.0))
    return 3.0


def _point_lstm_latent(
    loaded: LoadedModel,
    lesion_id: str,
    trajectory: Any,
    history_dates: tuple[str, ...],
    target_date: str,
    target_time: float,
    patient_idx: int,
    scan_cache: ScanCache,
    device: torch.device,
    embedding_override: torch.Tensor | None = None,
):
    """Encode the observed history and return (z, history ScanEntries)."""
    model = loaded.model
    history_dates = [date for date in history_dates if date != target_date][
        -model.max_history_len:
    ]
    if not history_dates:
        raise ValueError(f"No observed history before {target_date} for {lesion_id}.")
    entries = [scan_cache.get(trajectory, date) for date in history_dates]
    rng = np.random.default_rng(zlib.crc32(f"{lesion_id}|{target_date}".encode()))
    history = batch_to_device(
        collate_history(
            [history_arrays(entries, model.history_points, rng, _point_lstm_ring_mm(loaded))]
        ),
        device,
    )
    patient_tensor = torch.tensor([patient_idx], dtype=torch.long, device=device)
    time_tensor = torch.tensor([target_time], dtype=torch.float32, device=device)
    hook = (
        _embedding_override(model, embedding_override)
        if embedding_override is not None
        else None
    )
    try:
        with torch.inference_mode():
            z = model.latent(model.encode_history(history), time_tensor, patient_tensor)
    finally:
        if hook is not None:
            hook.remove()
    return z, entries


def _point_lstm_zero_embedding(
    loaded: LoadedModel, device: torch.device
) -> torch.Tensor | None:
    """Zero lesion embedding = how the Point-LSTM / Point-Mamba treat an unseen lesion."""
    model = loaded.model
    if not getattr(model, "use_lesion_embedding", False):
        return None
    return torch.zeros(model.lesion_embedding.embedding_dim, device=device)


def _infer_point_lstm(
    loaded: LoadedModel,
    case: EvaluationCase,
    target_volume: TargetVolume,
    patient_idx: int,
    scan_cache: ScanCache,
    resolution: int,
    chunk_size: int,
    device: torch.device,
    embedding_override: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    model = loaded.model
    z, entries = _point_lstm_latent(
        loaded,
        case.lesion_id,
        case.trajectory,
        case.history_dates,
        case.target_date,
        target_volume.time_point,
        patient_idx,
        scan_cache,
        device,
        embedding_override,
    )

    count = resolution**3
    predictions = np.empty(count, dtype=bool)
    targets_array = np.empty(count, dtype=bool)
    with torch.inference_mode():
        for start in _print_progress(
            range(0, count, chunk_size),
            f"{loaded.family} {target_volume.time_point:g}d grid",
            "chunks",
        ):
            end = min(start + chunk_size, count)
            coords, targets = _coordinates_and_labels(
                target_volume, start, end, resolution
            )
            sdf = None
            if model.use_sdf_prior:
                sdf = torch.from_numpy(entries[-1].sdf_at_model(coords[:, :3]))
                sdf = sdf.view(1, -1, 1).to(device)
            coords_tensor = torch.from_numpy(coords).unsqueeze(0).to(device)
            logits = model.decode(coords_tensor, z, sdf).reshape(-1)
            predictions[start:end] = torch.sigmoid(logits).cpu().numpy() >= 0.5
            targets_array[start:end] = targets
    return predictions, targets_array


def _plot_point_lstm_contact_sheet(
    loaded: LoadedModel,
    lesion_id: str,
    trajectory: Any,
    rows: list[tuple[tuple[str, ...], str]],
    patient_idx: int,
    scan_cache: ScanCache,
    output_path: Path,
    device: torch.device,
    embedding_override: torch.Tensor | None = None,
) -> None:
    """One row per (history, target): last observed | prediction | target, axial slice."""
    from matplotlib import pyplot as plt

    model = loaded.model
    if not rows:
        return
    figure, axes = plt.subplots(
        len(rows), 3, figsize=(9, 3 * len(rows)), squeeze=False
    )
    try:
        for row, (history_dates, target_date) in enumerate(rows):
            target = scan_cache.get(trajectory, target_date)
            z, entries = _point_lstm_latent(
                loaded,
                lesion_id,
                trajectory,
                history_dates,
                target_date,
                target.time,
                patient_idx,
                scan_cache,
                device,
                embedding_override,
            )
            last = entries[-1]
            reference = target if len(target.positive_voxels) else last
            boxes = [entry.crop_box for entry in (target, last) if entry.sdf_q is not None]
            if boxes:
                low = np.min([box[0] for box in boxes], axis=0)
                high = np.max([box[1] for box in boxes], axis=0)
            else:
                low, high = np.zeros(3, dtype=np.int64), np.asarray(target.shape)
            z_slice = (
                int(np.median(reference.positive_voxels[:, 2]))
                if len(reference.positive_voxels)
                else int((low[2] + high[2]) // 2)
            )
            grid_i, grid_j = np.meshgrid(
                np.arange(low[0], high[0]), np.arange(low[1], high[1]), indexing="ij"
            )
            voxels = np.stack(
                [grid_i.ravel(), grid_j.ravel(), np.full(grid_i.size, z_slice)], axis=1
            )
            xyz = target.voxels_to_model(voxels)
            coords = np.concatenate(
                [xyz, np.full((len(xyz), 1), target.time, np.float32)], axis=1
            )
            sdf = None
            if model.use_sdf_prior:
                sdf = torch.from_numpy(last.sdf_at_model(xyz)).view(1, -1, 1).to(device)
            with torch.inference_mode():
                logits = model.decode(
                    torch.from_numpy(coords).unsqueeze(0).to(device), z, sdf
                )
            probability = torch.sigmoid(logits).reshape(grid_i.shape).cpu().numpy()
            target_slice = target.label_at_voxels(voxels).reshape(grid_i.shape)
            last_date = [d for d in history_dates if d != target_date][-1]
            panels = [
                (last.label_at_voxels(voxels).reshape(grid_i.shape), f"last observed ({last_date})"),
                (probability, f"prediction (+{target.time - last.time:.0f} d)"),
                (target_slice, f"target ({target_date})"),
            ]
            for column, (image, title) in enumerate(panels):
                axis = axes[row, column]
                axis.imshow(image.T, cmap="magma", vmin=0, vmax=1, origin="lower")
                axis.contour(target_slice.T, levels=[0.5], colors="cyan", linewidths=0.7)
                axis.set_title(f"{lesion_id}\n{title}" if column == 0 else title, fontsize=8)
                axis.axis("off")
        figure.tight_layout()
        output_path.parent.mkdir(parents=True, exist_ok=True)
        figure.savefig(output_path, dpi=110)
    finally:
        plt.close(figure)


def _embedding_module(model: torch.nn.Module) -> torch.nn.Embedding:
    for name in ("patient_embedding", "latent_vectors", "patient_emb", "lesion_embedding"):
        module = getattr(model, name, None)
        if isinstance(module, torch.nn.Embedding):
            return module
    raise TypeError(
        f"{type(model).__name__} has no supported patient embedding table; "
        "embedding-only adaptation cannot be run for this checkpoint."
    )


def _embedding_override(model: torch.nn.Module, embedding: torch.Tensor):
    module = _embedding_module(model)

    def replace_embedding(_module, _inputs, output):
        return embedding.unsqueeze(0).expand_as(output)

    return module.register_forward_hook(replace_embedding)


# Support scans of the embedding fits, loaded once instead of every epoch
# (file load + dilation took ~0.5 s per sample, i.e. ~10 s per epoch). Small
# LRU cache shared by the parallel fit threads; ~10 MB per scan.
_SUPPORT_SCAN_CACHE: "OrderedDict[tuple, dict[str, Any]]" = OrderedDict()
_SUPPORT_SCAN_CACHE_SIZE = 32
_SUPPORT_SCAN_LOCK = threading.Lock()
_SUPPORT_DATASETS: dict[tuple, LesionDataset] = {}


def _support_dataset(loaded: LoadedModel) -> LesionDataset:
    key = (
        int(_literal_param(loaded.params, "dialation_iterations", 1)),
        int(_literal_param(loaded.params, "background_samples", 3000)),
        bool(_literal_param(loaded.params, "oversample_positive_samples", False)),
    )
    with _SUPPORT_SCAN_LOCK:
        if key not in _SUPPORT_DATASETS:
            _SUPPORT_DATASETS[key] = LesionDataset(
                [],
                device="cpu",
                dialation_iterations=key[0],
                background_samples=key[1],
                oversample_positive_samples=key[2],
            )
        return _SUPPORT_DATASETS[key]


def _support_scan(dataset: LesionDataset, trajectory: Any, date: str) -> dict[str, Any]:
    key = (trajectory.path, trajectory.label_id, date, dataset.dialation_iterations)
    with _SUPPORT_SCAN_LOCK:
        if key in _SUPPORT_SCAN_CACHE:
            _SUPPORT_SCAN_CACHE.move_to_end(key)
            return _SUPPORT_SCAN_CACHE[key]
    scan = dataset.load_scan(date, trajectory)  # outside the lock: threads load in parallel
    with _SUPPORT_SCAN_LOCK:
        _SUPPORT_SCAN_CACHE[key] = scan
        while len(_SUPPORT_SCAN_CACHE) > _SUPPORT_SCAN_CACHE_SIZE:
            _SUPPORT_SCAN_CACHE.popitem(last=False)
    return scan


def _patient_wise_support_scan(
    dataset: LesionDataset, trajectory: Any, date: str, root: str
) -> dict[str, Any]:
    """Support scan of the patient-wise model in LesionDataset.load_scan's
    format (for sample_from_scan): time in days since the patient's first
    scan; the patient's other labelled lesions are never sampled. They are
    marked 0.75 in ``labels``: no positive (pos_coords is the target only),
    no border (removed) and no background (sample_from_scan draws background
    where labels <= 0.5)."""
    key = (trajectory.path, trajectory.label_id, date, dataset.dialation_iterations, "patient-wise")
    with _SUPPORT_SCAN_LOCK:
        if key in _SUPPORT_SCAN_CACHE:
            _SUPPORT_SCAN_CACHE.move_to_end(key)
            return _SUPPORT_SCAN_CACHE[key]
    image = nib.load(str(Path(trajectory.path).parent / date / "trajectory.nii.gz"))
    volume = np.asarray(image.dataobj)
    target = volume == trajectory.label_id
    other = (volume != 0) & ~target
    border = binary_dilation(target, iterations=dataset.dialation_iterations) & ~target & ~other
    scan = {
        "labels": np.where(target, 1.0, np.where(other, 0.75, 0.0)).astype(np.float32),
        "time_point": float(
            (datetime.date.fromisoformat(date) - _patient_time_origin(trajectory, root)).days
        ),
        "affine": image.affine,
        "pos_coords": np.argwhere(target),
        "border_samples_coords": np.argwhere(border),
    }
    with _SUPPORT_SCAN_LOCK:
        _SUPPORT_SCAN_CACHE[key] = scan
        while len(_SUPPORT_SCAN_CACHE) > _SUPPORT_SCAN_CACHE_SIZE:
            _SUPPORT_SCAN_CACHE.popitem(last=False)
    return scan


def _prepare_continuous_support(
    loaded: LoadedModel,
    case: EvaluationCase,
    samples_per_epoch: int,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if not case.history_dates:
        raise ValueError(f"No adaptation scans available for {case.lesion_id}.")
    # Keep adaptation patient-specific: every support sample comes from this
    # case's trajectory, never from another validation patient. Same random
    # draws as LesionDataset.prepare_data, only the scans are cached.
    dataset = _support_dataset(loaded)
    root = _patient_wise_settings(loaded)[1] if loaded.family == PATIENT_WISE_FAMILY else None
    samples = []
    for _ in range(samples_per_epoch):
        date = random.choice(case.history_dates)
        scan = (
            _patient_wise_support_scan(dataset, case.trajectory, date, root)
            if root is not None
            else _support_scan(dataset, case.trajectory, date)
        )
        coords, labels = dataset.sample_from_scan(scan)
        samples.append(
            (
                torch.as_tensor(coords, dtype=torch.float32),
                torch.as_tensor(labels, dtype=torch.float32).unsqueeze(-1),
            )
        )
    return samples


def _prepare_lstm_support(
    loaded: LoadedModel,
    case: EvaluationCase,
    trajectory_index: int,
    sequence_dataset: LesionSequenceDataset,
) -> tuple[torch.Tensor, torch.Tensor]:
    if len(case.history_dates) < 2:
        raise ValueError(
            f"LSTM embedding adaptation for {case.lesion_id} requires at least "
            "two observed history scans."
        )
    resampled = sequence_dataset._compute_resampled_trajectory(
        trajectory_index, list(case.history_dates)
    )
    grids = np.stack(
        [resampled["grids"][date] for date in case.history_dates], axis=0
    )[:, None]
    times = np.asarray(
        [resampled["times"][date] for date in case.history_dates],
        dtype=np.float32,
    )
    return torch.from_numpy(grids).unsqueeze(0), torch.from_numpy(times).unsqueeze(0)


def _fit_embedding(
    loaded: LoadedModel,
    case: EvaluationCase,
    trajectory_index: int,
    lstm_dataset: LesionSequenceDataset | None,
    epochs: int,
    combination_epochs: int,
    learning_rate: float,
    batch_size: int,
    samples_per_epoch: int,
    device: torch.device,
    continuous_patient_idx: int = 0,
    basis_row_indices: torch.Tensor | None = None,
    min_learning_rate: float = EMBEDDING_MIN_LR,
    dense: DenseSupport | None = None,
    dense_bce_weight: float = 0.1,
    dense_negatives: int = 16384,
    scheduler_patience: int = 8,
    return_combination: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Two-phase embedding fit: convex combination of the trained rows on the
    sampled support points, then the vector itself at 1 % of the lr.

    With ``dense`` (INR / NODE, --embedding-fit improved) the direct phase is
    fitted on every voxel of the support crops instead (BCE weight
    ``dense_bce_weight`` + soft Dice, one step per support scan per epoch,
    scheduler stepped per epoch with ``scheduler_patience``) and ends on its
    epoch with the best hard Dice on the support crops, not on the last one
    (the dense fit can collapse to an empty prediction it never leaves).
    ``return_combination`` also returns the result of the first phase."""
    if epochs < 1:
        raise ValueError("--embedding-epochs must be positive.")
    if combination_epochs < 0:
        raise ValueError("--embedding-combination-epochs cannot be negative.")
    if batch_size < 1 or samples_per_epoch < 1:
        raise ValueError("Embedding batch size and samples per epoch must be positive.")

    model = loaded.model
    embedding_layer = _embedding_module(model)
    original_training_mode = model.training
    # Continuous models are fitted in train mode, as they were trained (e.g. no
    # region prior if region_prior_in_training=False); same as new_patient_fit.py.
    if loaded.family == "lstm":
        model.eval()
    else:
        model.train()
    original_requires_grad = {
        parameter: parameter.requires_grad for parameter in model.parameters()
    }
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    recurrent_module = getattr(model, "rnn", None)
    if isinstance(recurrent_module, torch.nn.RNNBase):
        recurrent_module.train()

    # Convex combination of TRAINED rows only (see utils/new_lesion_fit.py),
    # starting from their mean.
    basis_embeddings = embedding_layer.weight.detach()
    if basis_row_indices is not None:
        basis_embeddings = basis_embeddings[basis_row_indices.to(basis_embeddings.device)]
    basis_embeddings = basis_embeddings.clone()
    coefficients = torch.nn.Parameter(
        uniform_coefficients(basis_embeddings.shape[0], device)
    )
    direct_embedding = None
    criterion = Loss_BCE_Dice()
    phase_epochs = min(combination_epochs, epochs)
    support_sequence = None

    def train_phase(
        phase_name: str,
        phase_length: int,
        parameter: torch.nn.Parameter,
        optimizer: optim.Optimizer,
        project_coefficients: bool,
    ) -> None:
        if phase_length == 0:
            return

        def embedding_for_output(output):
            if project_coefficients:
                vector = coefficients @ basis_embeddings
            else:
                vector = parameter
            return vector.unsqueeze(0).expand_as(output)

        def hook(_module, _inputs, output):
            return embedding_for_output(output)

        embedding_hook = embedding_layer.register_forward_hook(hook)
        use_dense = dense is not None and not project_coefficients and loaded.family != "lstm"
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=scheduler_patience if use_dense else 25
        )
        best_dice, best_state = -1.0, None
        try:
            bar = _print_progress(
                range(phase_length),
                f"{loaded.family} {case.lesion_id} {phase_name}",
                "epochs",
            )
            for _epoch in bar:
                if loaded.family == "lstm":
                    assert support_sequence is not None
                    grids, times = (
                        tensor.to(device) for tensor in support_sequence
                    )
                    patient_idx = torch.zeros(1, dtype=torch.long, device=device)
                    predictions = model(
                        grids, times, patient_idx=patient_idx, n_future=0
                    )
                    targets = grids[:, 1:]
                    if predictions.shape != targets.shape:
                        raise ValueError(
                            f"LSTM prediction shape {tuple(predictions.shape)} "
                            f"does not match adaptation targets "
                            f"{tuple(targets.shape)}."
                        )
                    optimizer.zero_grad()
                    loss = criterion(predictions, targets)
                    loss.backward()
                    optimizer.step()
                    scheduler.step(loss.item())
                    if project_coefficients:
                        with torch.no_grad():
                            coefficients.copy_(
                                _project_onto_simplex(coefficients)
                            )
                elif use_dense:
                    # one step per support scan, random order; all lesion voxels
                    # + importance-weighted background of the crop
                    losses, intersection, predicted_sum, target_sum = [], 0.0, 0.0, 0.0
                    for scan_index in random.sample(range(len(dense.scans)), len(dense.scans)):
                        coords, labels, weights = dense.step_batch(
                            dense.scans[scan_index], dense_negatives
                        )
                        patient_idx = torch.full(
                            (1,), continuous_patient_idx, dtype=torch.long, device=device
                        )
                        optimizer.zero_grad()
                        logits = model(coords, patient_idx)
                        bce, dice = weighted_bce_dice(logits, labels, weights)
                        loss = dense_bce_weight * bce + dice
                        loss.backward()
                        optimizer.step()
                        losses.append(loss.item())
                        with torch.no_grad():
                            hard = (logits >= 0).reshape(labels.shape)
                            positive = labels >= 0.5
                            intersection += float((weights * (hard & positive)).sum())
                            predicted_sum += float((weights * hard).sum())
                            target_sum += float((weights * positive).sum())
                    scheduler.step(float(np.mean(losses)))
                    epoch_dice = (2.0 * intersection + 1e-6) / (predicted_sum + target_sum + 1e-6)
                    if epoch_dice > best_dice:
                        best_dice, best_state = epoch_dice, parameter.detach().clone()
                    last_dice = epoch_dice
                else:
                    epoch_samples = _prepare_continuous_support(
                        loaded, case, samples_per_epoch
                    )
                    shuffled = random.sample(epoch_samples, len(epoch_samples))
                    for start in range(0, len(shuffled), batch_size):
                        batch = shuffled[start : start + batch_size]
                        coords = torch.stack([item[0] for item in batch]).to(device)
                        labels = torch.stack([item[1] for item in batch]).to(device)
                        # The hook replaces the embedding; the index only
                        # selects the region-prior box (if the model has one).
                        patient_idx = torch.full(
                            (len(batch),),
                            continuous_patient_idx,
                            dtype=torch.long,
                            device=device,
                        )
                        optimizer.zero_grad()
                        predictions = model(coords, patient_idx)
                        loss = criterion(predictions, labels)
                        loss.backward()
                        optimizer.step()
                        scheduler.step(loss.item())
                        if project_coefficients:
                            with torch.no_grad():
                                coefficients.copy_(
                                    _project_onto_simplex(coefficients)
                                )
                bar.set_postfix(
                    lr=f"{optimizer.param_groups[0]['lr']:.0e}",
                    **({"support_dice": f"{last_dice:.3f}"} if use_dense else {}),
                    refresh=False,
                )
                if learning_rate_exhausted(optimizer, min_learning_rate):
                    break  # settled: the scheduler has run the lr down
            if best_state is not None and best_dice > last_dice:
                with torch.no_grad():
                    parameter.copy_(best_state)  # best epoch on the support crops
        finally:
            embedding_hook.remove()

    try:
        if loaded.family == "lstm":
            if lstm_dataset is None:
                raise ValueError("LSTM support dataset was not initialized.")
            support_sequence = _prepare_lstm_support(
                loaded, case, trajectory_index, lstm_dataset
            )

        combination_optimizer = optim.AdamW(
            [coefficients], lr=learning_rate, weight_decay=1e-6
        )
        train_phase(
            "linear_combination",
            phase_epochs,
            coefficients,
            combination_optimizer,
            project_coefficients=True,
        )
        with torch.no_grad():
            fitted_embedding = coefficients @ basis_embeddings

        direct_embedding = torch.nn.Parameter(fitted_embedding.detach().clone())
        direct_optimizer = optim.AdamW(
            [direct_embedding], lr=learning_rate * 0.01, weight_decay=1e-6
        )
        train_phase(
            "direct_embedding",
            epochs - phase_epochs,
            direct_embedding,
            direct_optimizer,
            project_coefficients=False,
        )
        if return_combination:
            return direct_embedding.detach().clone(), fitted_embedding.detach().clone()
        return direct_embedding.detach().clone()
    finally:
        for parameter, requires_grad in original_requires_grad.items():
            parameter.requires_grad_(requires_grad)
        model.train(original_training_mode)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate MLflow INR, Neural ODE, LSTM, Point-LSTM and/or Point-Mamba runs alongside "
            "calculated dilation baselines on a shared uniform spatial grid."
        )
    )
    for family in MODEL_CLASSES:
        parser.add_argument(
            f"--{_flag(family)}-run-id",
            help=(
                "MLflow run ID of a patient-wise Neural ODE (train_ode_patientwise.py)"
                if family == PATIENT_WISE_FAMILY else f"MLflow {family} run ID"
            ),
        )
        parser.add_argument(
            f"--{_flag(family)}-artifact",
            help=f"Model artifact path in the {family} run (auto-detected if omitted)",
        )
    parser.add_argument(
        "--tracking-uri",
        default="http://127.0.0.1:5124",
        help="MLflow tracking URI (default: http://127.0.0.1:5124)",
    )
    parser.add_argument(
        "--resolution",
        type=int,
        default=500,
        help="Number of uniformly spaced points per cube axis (default: 500)",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=65536,
        help="Query points processed per inference chunk (default: 65536)",
    )
    parser.add_argument(
        "--device",
        default="cuda" if torch.cuda.is_available() else "cpu",
        help="Torch device used for inference",
    )
    parser.add_argument(
        "--split",
        choices=("both", "interpolation", "extrapolation"),
        default="both",
        help="Which held-out validation targets to evaluate",
    )
    parser.add_argument(
        "--max-cases",
        type=int,
        help="Optional limit on the number of validation targets, for smoke tests",
    )
    parser.add_argument(
        "--max-horizon-days",
        type=float,
        default=None,
        help=(
            "Skip extrapolation targets more than this many days after their lesion's "
            "last training scan; lesions are weighted by the targets they have left "
            "(default: keep all). Interpolation targets and embedding tests are unaffected."
        ),
    )
    parser.add_argument(
        "--skip-embedding-test",
        action="store_true",
        help="Evaluate only the original saved embeddings, without adaptation.",
    )
    parser.add_argument(
        "--plot-contact-sheets",
        "--plot-lstm-contact-sheets",
        dest="plot_contact_sheets",
        action="store_true",
        help=(
            "Save contact sheets for up to five distinct validation lesions "
            "per model and, unless embedding testing is skipped, each fitted "
            "embedding trajectory. The LSTM-specific option name remains an "
            "alias."
        ),
    )
    parser.add_argument(
        "--embedding-epochs",
        type=int,
        default=100,
        help="Total embedding adaptation epochs (default: 100).",
    )
    parser.add_argument(
        "--embedding-combination-epochs",
        type=int,
        default=30,
        help="Linear-combination phase epochs (default: 30).",
    )
    parser.add_argument(
        "--embedding-min-lr",
        type=float,
        default=EMBEDDING_MIN_LR,
        help=(
            "Each fit phase stops once its learning rate is below this "
            "(default: %(default)s; 0 = always run all epochs)."
        ),
    )
    parser.add_argument(
        "--embedding-lr",
        type=float,
        default=1.0,
        help="First-phase learning rate; second phase uses 1%% of this (default: 1.0).",
    )
    parser.add_argument(
        "--embedding-batch-size",
        type=int,
        default=5,
        help="Continuous-model adaptation batch size (default: 5).",
    )
    parser.add_argument(
        "--embedding-samples-per-epoch",
        type=int,
        default=20,
        help="Sampled support batches per continuous-model epoch (default: 20).",
    )
    parser.add_argument(
        "--embedding-tasks",
        nargs="+",
        choices=tuple(EMBEDDING_TASKS),
        default=list(EMBEDDING_TASKS),
        help=(
            "New-lesion tasks: 'trajectory' fits all scans and scores the fit on "
            "them (embedding_trajectory, fit quality), 'extrapolation' fits all "
            "scans but the last and predicts it (embedding_extrapolation). Default: both."
        ),
    )
    parser.add_argument(
        "--long-horizon-prediction",
        action="store_true",
        help=(
            "New-lesion 'extrapolation' task only: fit all growth scans but the last "
            "two, skip the second-to-last and predict only the last one (e.g. 5 scans: "
            "fit 3, score the 5th). Embeddings and predictions are cached separately."
        ),
    )
    parser.add_argument(
        "--embedding-workers",
        type=int,
        default=2,
        help=(
            "Parallel threads for the INR / NODE embedding fits, each on its own "
            "model copy (default: 2; 1 = sequential and reproducible)."
        ),
    )
    parser.add_argument(
        "--embedding-yale-only",
        action="store_true",
        help="Use only YG_69FMUN9PHHKE_2 for the embedding tests (no PROTEAS lesions).",
    )
    parser.add_argument(
        "--embedding-lesion-list",
        type=Path,
        default=None,
        help=(
            "JSON lesion list (utils.new_lesion_fit.save_lesion_list), e.g. "
            "experiments/03_new_patient_fit/yale_15_big_growing_lesions.json: the "
            "embedding tests use exactly these lesions with their stored growth "
            "dates instead of YG_69FMUN9PHHKE_2 + PROTEAS."
        ),
    )
    parser.add_argument(
        "--embedding-only",
        action="store_true",
        help=(
            "Run only the new-lesion embedding tests (models and baselines); the "
            "validation scans of the training lesions are not evaluated."
        ),
    )
    parser.add_argument(
        "--embedding-fit",
        choices=("improved", "arena"),
        default="improved",
        help=(
            "INR / NODE embedding fit. improved (default): the sample-phase "
            "combination is followed by a direct phase on every voxel of a crop "
            "around the support masks (best support epoch kept), the threshold is "
            "calibrated on the support crops, and the better of this fit, its first "
            "phase and the arena fit (by support Dice) is used. arena: the original "
            "fit at threshold 0.5. The LSTM always uses the arena fit."
        ),
    )
    parser.add_argument(
        "--embedding-improved-epochs",
        type=int,
        default=200,
        help="Total epochs of the improved fit (first phase: --embedding-combination-epochs; default: 200).",
    )
    parser.add_argument(
        "--embedding-dense-margin-mm",
        type=float,
        default=20.0,
        help="Crop of the dense fit / calibration: support masks + this margin in mm (default: 20).",
    )
    parser.add_argument(
        "--embedding-dense-bce-weight",
        type=float,
        default=0.1,
        help="Weight of the BCE term next to the soft Dice in the dense phase (default: 0.1).",
    )
    parser.add_argument(
        "--embedding-dense-negatives",
        type=int,
        default=16384,
        help="Background voxels drawn per dense step, importance-weighted (default: 16384).",
    )
    parser.add_argument(
        "--embedding-scheduler-patience",
        type=int,
        default=8,
        help="Plateau patience in epochs of the dense phase's lr scheduler (default: 8).",
    )
    parser.add_argument(
        "--no-embedding-threshold-calibration",
        action="store_true",
        help="Improved fit at threshold 0.5 (candidates are still compared on the support crops).",
    )
    parser.add_argument(
        "--no-embedding-safety-net",
        action="store_true",
        help="Improved fit without the arena fit as a candidate.",
    )
    parser.add_argument(
        "--max-embedding-cases",
        type=int,
        help="Optional limit on the number of (task, lesion) embedding cases, for smoke tests.",
    )
    parser.add_argument(
        "--embedding-seed",
        type=int,
        default=42,
        help="Random seed reset before each embedding fit (default: 42).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=(
            "Optional local copy of the per-target results CSV. Everything is "
            "always logged to the MLflow run; by default nothing is written locally."
        ),
    )
    parser.add_argument(
        "--baselines-only",
        action="store_true",
        help=(
            "Evaluate only the dilation / last-scan baselines. The given run IDs are "
            "still required: their params set the lesion filters that define the "
            "dilation growth rates, but their models are not loaded or evaluated."
        ),
    )
    args = parser.parse_args()
    if not any(getattr(args, f"{family}_run_id") for family in MODEL_CLASSES):
        parser.error(
            "Provide at least one of "
            + ", ".join(f"--{_flag(family)}-run-id" for family in MODEL_CLASSES)
            + "."
        )
    if args.resolution < 2:
        parser.error("--resolution must be at least 2.")
    if args.chunk_size < 1:
        parser.error("--chunk-size must be positive.")
    if args.max_cases is not None and args.max_cases < 1:
        parser.error("--max-cases must be positive.")
    if args.embedding_epochs < 1:
        parser.error("--embedding-epochs must be positive.")
    if args.embedding_combination_epochs < 0:
        parser.error("--embedding-combination-epochs cannot be negative.")
    if args.embedding_improved_epochs <= args.embedding_combination_epochs and args.embedding_fit == "improved":
        parser.error("--embedding-improved-epochs must exceed --embedding-combination-epochs.")
    if args.embedding_only and args.skip_embedding_test:
        parser.error("--embedding-only and --skip-embedding-test exclude each other.")
    if args.embedding_lr <= 0:
        parser.error("--embedding-lr must be positive.")
    if args.embedding_batch_size < 1 or args.embedding_samples_per_epoch < 1:
        parser.error(
            "--embedding-batch-size and --embedding-samples-per-epoch must be positive."
        )
    return args


def main() -> None:
    args = _parse_args()
    device = torch.device(args.device)
    # Everything the arena produces goes to MLflow: files are written to this
    # temporary folder, logged as run artifacts at the end, then deleted.
    artifact_dir = Path(tempfile.mkdtemp(prefix="validation_arena_"))
    atexit.register(shutil.rmtree, artifact_dir, True)
    contact_dir = artifact_dir / "contact_sheets"
    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)

    models = []
    for family in MODEL_CLASSES:
        run_id = getattr(args, f"{family}_run_id")
        if run_id and not args.baselines_only:
            models.append(
                _load_model(
                    client,
                    family,
                    run_id,
                    getattr(args, f"{family}_artifact"),
                    device,
                )
            )

    if args.baselines_only:
        run_params = [
            client.get_run(getattr(args, f"{family}_run_id")).data.params
            for family in MODEL_CLASSES
            if getattr(args, f"{family}_run_id")
        ]
    else:
        run_params = [loaded.params for loaded in models]
    selected_by_model = []
    for params in run_params:
        dataloader = MRI_Dataloader()
        selected_by_model.append(_selected_trajectories(dataloader, params))
    common_ids = set(selected_by_model[0])
    for selected in selected_by_model[1:]:
        common_ids.intersection_update(selected)

    validation = _validation_samples()
    with open(DatasetPaths().patient_to_idx(), encoding="utf-8") as file:
        patient_to_idx = json.load(file)
    # Every lesion all runs trained on (training scans only) -> global dilation rate
    training_trajectories = {
        lesion_id: selected_by_model[0][lesion_id] for lesion_id in sorted(common_ids)
    }
    common_ids.intersection_update(validation)
    if not common_ids:
        raise ValueError(
            "The supplied runs have no common validation lesions after "
            "applying each run's scan-count and growth filters."
        )

    trajectories = {
        lesion_id: selected_by_model[0][lesion_id]
        for lesion_id in sorted(common_ids)
    }
    cases = _make_cases(trajectories, validation, args.split)
    if args.max_horizon_days is not None:
        cases = _drop_long_horizons(cases, args.max_horizon_days)
    if args.max_cases is not None:
        cases = cases[: args.max_cases]
    if not cases:
        raise ValueError(f"No {args.split} validation cases were selected.")
    # Global rate = mean over all training lesions (as Continuous_Dilation_Model in
    # train_dilation.py), not only over the validation lesions.
    global_growth_rate, all_lesion_rates = _dilation_growth_rates(
        training_trajectories, validation
    )
    lesion_growth_rates = {lesion_id: all_lesion_rates[lesion_id] for lesion_id in trajectories}

    print(
        f"Evaluating {len(models)} model(s) and {len(BASELINE_NAMES)} baselines, "
        f"{len(trajectories)} shared lesion(s), "
        f"{len(cases)} target(s), {args.resolution}^3 = "
        f"{args.resolution**3:,} query points per target on {device}."
    )
    print(
        "Calculated global dilation growth rate: "
        f"{global_growth_rate:.6f} mm/day (equivalent-sphere radius)."
    )

    lstm_datasets = {
        loaded.run_id: _lstm_dataset(list(trajectories.values()), loaded)
        for loaded in models
        if loaded.family == "lstm"
    }
    trajectory_indices = {
        lesion_id: index for index, lesion_id in enumerate(trajectories)
    }
    point_lstm_caches = {
        loaded.run_id: ScanCache(sdf_clip_mm=loaded.model.sdf_clip_mm)
        for loaded in models
        if loaded.family in POINT_FAMILIES
    }

    if args.embedding_only:
        # only the new-lesion tests; the validation lesions above still define
        # the dilation baselines' global growth rate
        cases = []
    rows = []
    embedding_fit_rows: list[dict[str, Any]] = []
    embedding_lstm_datasets: dict[tuple[str, str], Any] = {}
    embedding_families = {
        loaded.family
        for loaded in models
        if loaded.family in EMBEDDING_SUPPORTED_FAMILIES
    }
    # New-lesion embedding tasks: every (task, lesion) pair of utils/new_lesion_fit.py
    embedding_cases: list[dict[str, Any]] = []
    if not args.skip_embedding_test and embedding_families:
        task_selection = {split: EMBEDDING_TASKS[split] for split in args.embedding_tasks}
        if args.long_horizon_prediction and "extrapolation" in task_selection:
            # hold out the last two scans, then score only the last one
            task_selection["extrapolation"] = EMBEDDING_TASKS["extrapolation"] + 1
        if args.embedding_lesion_list is not None:
            lesions = load_lesion_list(args.embedding_lesion_list)
        else:
            lesions = new_lesions(include_proteas=not args.embedding_yale_only)
        for split, heldout, lesion_id, trajectory, support, held in task_cases(lesions, task_selection):
            if args.long_horizon_prediction and split == "extrapolation":
                held = held[-1:]  # the skipped scan(s) are neither fitted nor scored
            embedding_cases.append({
                "split": split,
                "heldout_scans": heldout,
                "lesion_id": lesion_id,
                "trajectory": trajectory,
                "support": list(support),
                "heldout_dates": list(held),
                "index": lesion_index(trajectory, patient_to_idx),
                "growth_rate": (
                    float(calculate_lesion_growth_rate_mm(trajectory, support)) if heldout > 0 else None
                ),
            })
        if args.max_embedding_cases is not None:
            embedding_cases = embedding_cases[: args.max_embedding_cases]
        print(
            f"New-lesion embedding tests: {len(embedding_cases)} case(s) "
            + ", ".join(
                f"{split}={sum(c['split'] == split for c in embedding_cases)}"
                for split in task_selection
            )
            + f" over {len({c['lesion_id'] for c in embedding_cases})} lesion(s)."
        )
    mlflow.set_experiment("Uniform Grid Validation")
    mlflow.start_run(run_name="Uniform Grid Validation")
    validation_params: dict[str, str] = {
        "resolution_per_axis": str(args.resolution),
        "query_points_per_target": str(args.resolution**3),
        "decision_threshold": "0.5",
        "split": args.split,
        "max_horizon_days": (
            f"{args.max_horizon_days:g}" if args.max_horizon_days is not None else "none"
        ),
        "contact_sheets_enabled": str(args.plot_contact_sheets),
        "embedding_test_enabled": str(
            not args.skip_embedding_test and bool(embedding_families)
        ),
        "dilation_global_growth_rate_mm_per_day": str(global_growth_rate),
        "dilation_method": "continuous mm (distance transform), radius rate in mm/day",
        "dilation_lesion_growth_rate_count": str(len(lesion_growth_rates)),
        "dilation_global_rate_lesion_count": str(len(all_lesion_rates)),
        "dilation_growth_rate_excludes_validation_timepoints": "true",
        **{f"{family}_run_id": getattr(args, f"{family}_run_id") or "" for family in MODEL_CLASSES},
    }
    for loaded in models:
        validation_params[f"{loaded.family}_embedding_test_enabled"] = str(
            not args.skip_embedding_test
            and loaded.family in EMBEDDING_SUPPORTED_FAMILIES
        )
    for baseline_name in BASELINE_NAMES:
        validation_params[f"{baseline_name}_embedding_test_enabled"] = str(
            bool(embedding_cases)
        )
    if not args.skip_embedding_test and embedding_families:
        validation_params.update(
            {
                "embedding_adaptation_epochs": str(args.embedding_epochs),
                "embedding_combination_phase_epochs": str(
                    min(args.embedding_combination_epochs, args.embedding_epochs)
                ),
                "embedding_initial_learning_rate": str(args.embedding_lr),
                "embedding_direct_phase_learning_rate": str(
                    args.embedding_lr * 0.01
                ),
                "embedding_batch_size": str(args.embedding_batch_size),
                "embedding_samples_per_epoch": str(
                    args.embedding_samples_per_epoch
                ),
                "embedding_seed": str(args.embedding_seed),
                "embedding_min_lr": str(args.embedding_min_lr),
                "embedding_tasks": ",".join(
                    f"{split}(fit quality, all scans)" if EMBEDDING_TASKS[split] == 0
                    else f"{split}(last 2 held out, last one scored)"
                    if split == "extrapolation" and args.long_horizon_prediction
                    else f"{split}(last {EMBEDDING_TASKS[split]} held out)"
                    for split in args.embedding_tasks
                ),
                "embedding_workers": str(args.embedding_workers),
                "embedding_long_horizon_prediction": str(args.long_horizon_prediction),
                "embedding_cases": str(len(embedding_cases)),
                "embedding_lesions": str(len({c["lesion_id"] for c in embedding_cases})),
                "embedding_protocol": NEW_LESION_PROTOCOL,
                "embedding_lesion_set": (
                    args.embedding_lesion_list.stem if args.embedding_lesion_list is not None
                    else "yale" if args.embedding_yale_only else "default"
                ),
                "embedding_only": str(args.embedding_only),
                "embedding_fit": args.embedding_fit,
                **({
                    "embedding_improved_fit_families": ",".join(IMPROVED_FIT_FAMILIES),
                    "embedding_improved_epochs": str(args.embedding_improved_epochs),
                    "embedding_dense_margin_mm": str(args.embedding_dense_margin_mm),
                    "embedding_dense_bce_weight": str(args.embedding_dense_bce_weight),
                    "embedding_dense_negatives": str(args.embedding_dense_negatives),
                    "embedding_scheduler_patience": str(args.embedding_scheduler_patience),
                    "embedding_threshold_calibration": str(not args.no_embedding_threshold_calibration),
                    "embedding_safety_net": str(not args.no_embedding_safety_net),
                } if args.embedding_fit == "improved" else {}),
            }
        )
    patient_wise_patients: dict[str, set[str]] = {}

    def patient_wise_seen(target: LoadedModel, info: dict[str, Any]) -> bool:
        """True if ``target`` is patient-wise and trained on the lesion's
        patient: all tracked lesions of its training patients were training
        positives, so such a lesion is no new lesion for it (skipped)."""
        if target.family != PATIENT_WISE_FAMILY:
            return False
        if target.run_id not in patient_wise_patients:
            patient_wise_patients[target.run_id] = _patient_wise_training_patients(target)
        return info["trajectory"].patient_id in patient_wise_patients[target.run_id]

    for loaded in models:
        validation_params[f"{loaded.family}_run_id"] = loaded.run_id
        if loaded.family == PATIENT_WISE_FAMILY:
            protocol, _, margin_mm = _patient_wise_settings(loaded)
            validation_params[f"{loaded.family}_validation_protocol"] = protocol
            validation_params[f"{loaded.family}_crop_margin_mm"] = f"{margin_mm:g}"
            if embedding_cases and not args.skip_embedding_test:
                seen = sorted({info["lesion_id"] for info in embedding_cases if patient_wise_seen(loaded, info)})
                validation_params[f"{loaded.family}_embedding_skipped_lesions"] = ",".join(seen) or "none"
    mlflow.log_params(validation_params)
    logged_params = set(validation_params)

    def record_result(
        model_name: str,
        run_id: str,
        case: EvaluationCase,
        result_sums: dict[str, float],
        growth_rate: float | None = None,
    ) -> None:
        overall.update(1)
        dice_score = _dice_results(result_sums)
        voxel_volume_cm3 = (200.0 / (args.resolution - 1)) ** 3 / 1000.0
        predicted_volume_cm3 = (
            result_sums["hard_prediction"] * voxel_volume_cm3
        )
        target_volume_cm3 = result_sums["target"] * voxel_volume_cm3
        rows.append(
            {
                "model": model_name,
                "run_id": run_id,
                "lesion_id": case.lesion_id,
                "split": case.split,
                "target_date": case.target_date,
                "days_from_endpoint": case.days_from_endpoint,
                "extrapolation_timepoints": case.extrapolation_timepoints,
                "resolution_per_axis": args.resolution,
                "growth_rate_mm_per_day": growth_rate,
                "dice_score": dice_score,
                "wrongly_predicted_volume_cm3": abs(
                    predicted_volume_cm3 - target_volume_cm3
                ),
            }
        )

    def cached_result(
        model_name: str,
        run_id: str,
        case: EvaluationCase,
        infer: Callable[[TargetVolume], tuple[np.ndarray, np.ndarray]],
        growth_rate: float | None = None,
        inference_key: str | None = None,
        load_target: Callable[[EvaluationCase], TargetVolume] = _load_target_volume,
    ) -> dict[str, float]:
        cache_path = _prediction_cache_path(
            run_id,
            model_name,
            case,
            args.resolution,
            args.chunk_size,
            device,
            growth_rate=growth_rate,
            inference_key=inference_key,
            # new-lesion extrapolation cases only (their model names end in _embedding)
            long_horizon=(
                args.long_horizon_prediction
                and model_name.endswith("_embedding")
                and case.split == "extrapolation"
            ),
        )
        return _cached_case_sums(
            cache_path, case, args.resolution**3, infer, load_target
        )

    def model_index(target: LoadedModel, info: dict[str, Any]) -> int:
        """Embedding row of the lesion in ``target``'s table; lesions of patients
        added after training (id beyond the table) use row 0 (the fitted
        embedding replaces the row's output anyway). The patient-wise model is
        indexed by patient, so a new lesion always gets the external row."""
        if target.family == PATIENT_WISE_FAMILY:
            return EXTERNAL_LESION_INDEX
        try:
            rows = _embedding_module(target.model).num_embeddings
        except TypeError:  # no embedding table (e.g. a Point-LSTM without lesion embedding)
            rows = None
        return lesion_index(info["trajectory"], patient_to_idx, rows)

    def long_horizon(info: dict[str, Any]) -> bool:
        """--long-horizon-prediction applies to the extrapolation task only."""
        return args.long_horizon_prediction and info["split"] == "extrapolation"

    def fit_or_load_embedding(
        target: LoadedModel, info: dict[str, Any], lstm_dataset=None
    ) -> tuple[torch.Tensor, float, dict[str, Any] | None]:
        """Fitted embedding of one (task, lesion) case on its support scans:
        loaded from the embedding cache, or fitted on ``target`` and cached.
        Returns (embedding, decision threshold, fit details or None).

        --embedding-fit improved (INR / NODE): candidates "main" (sample-phase
        combination, then the dense direct phase), "main_combination" (its
        first phase alone) and, unless --no-embedding-safety-net, "arena" (the
        original fit with the --embedding-* settings). Each gets the threshold
        with the best Dice on the dense support crops; the candidate with the
        best such Dice is used. Held-out scans are never looked at."""
        lesion_id, trajectory = info["lesion_id"], info["trajectory"]
        idx = model_index(target, info)
        if target.family == PATIENT_WISE_FAMILY:
            if patient_wise_seen(target, info):
                raise ValueError(
                    f"{lesion_id}: its patient is a training patient of {target.run_id}; "
                    "the embedding test needs an unseen lesion."
                )
            # the trained patient rows (and evaluation copies), no row to exclude
            basis = _patient_wise_basis(target)
        else:
            training_ids = training_lesion_ids(
                int(_literal_param(target.params, "lesion_trajectories_with_more_than_n_scans", 6)),
                bool(_literal_param(target.params, "use_only_growing_lesions", True)),
            )
            if trajectory.patient_id in patient_to_idx and global_lesion_id(trajectory, patient_to_idx) in training_ids:
                raise ValueError(
                    f"{lesion_id} is a training lesion of {target.run_id}; "
                    "the embedding test needs an unseen lesion."
                )
            basis = basis_rows(target.model, _embedding_module(target.model), training_ids, exclude_id=idx)
        # Region prior (INR/NODE): box from the support scans only, restored afterwards.
        region_prior = getattr(target.model, "region_prior", None)
        saved_box = region_prior.get_box(idx) if region_prior is not None else None
        try:
            if region_prior is not None:
                box = support_box(trajectory, info["support"])
                if box is not None:
                    region_prior.set_box(idx, box)
            fit_case = _embedding_case(info, info["heldout_dates"][-1])

            def fit() -> torch.Tensor:
                _seed_embedding_fit(args.embedding_seed)
                return _fit_embedding(
                    target, fit_case, 0, lstm_dataset,
                    args.embedding_epochs, args.embedding_combination_epochs,
                    args.embedding_lr, args.embedding_batch_size,
                    args.embedding_samples_per_epoch, device,
                    continuous_patient_idx=idx, basis_row_indices=basis,
                    min_learning_rate=args.embedding_min_lr,
                )

            def arena_fit() -> torch.Tensor:
                return _load_or_fit_embedding(
                    _embedding_cache_path(
                        target, args, lesion_id, info["support"], device, long_horizon(info)
                    ),
                    device, fit,
                )

            if args.embedding_fit != "improved" or target.family not in IMPROVED_FIT_FAMILIES:
                return arena_fit(), 0.5, None

            path = _improved_embedding_cache_path(
                target, args, lesion_id, info["support"], device, long_horizon(info)
            )
            cached = _load_improved_embedding(path, device)
            if cached is not None:
                return cached
            dense = DenseSupport(
                trajectory, info["support"], args.embedding_dense_margin_mm, device,
                time_origin=(
                    _patient_time_origin(trajectory, _patient_wise_settings(target)[1])
                    if target.family == PATIENT_WISE_FAMILY else None
                ),
            )
            _seed_embedding_fit(args.embedding_seed)
            main_embedding, combination = _fit_embedding(
                target, fit_case, 0, None,
                args.embedding_improved_epochs, args.embedding_combination_epochs,
                args.embedding_lr, args.embedding_batch_size,
                args.embedding_samples_per_epoch, device,
                continuous_patient_idx=idx, basis_row_indices=basis,
                min_learning_rate=args.embedding_min_lr,
                dense=dense, dense_bce_weight=args.embedding_dense_bce_weight,
                dense_negatives=args.embedding_dense_negatives,
                scheduler_patience=args.embedding_scheduler_patience,
                return_combination=True,
            )
            candidates = {"main": main_embedding, "main_combination": combination}
            if not args.no_embedding_safety_net:
                candidates["arena"] = arena_fit()
            details: dict[str, Any] = {}
            for name, vector in candidates.items():
                threshold, dice, dice_05 = calibrate_threshold(
                    target.model, idx, vector, dense, args.chunk_size, device
                )
                if args.no_embedding_threshold_calibration:
                    threshold, dice = 0.5, dice_05
                details[f"threshold_{name}"] = threshold
                details[f"support_dice_{name}"] = dice
            preference = {"main": 2, "main_combination": 1, "arena": 0}
            chosen = max(candidates, key=lambda n: (details[f"support_dice_{n}"], preference[n]))
            details = {"chosen_fit": chosen, "threshold": details[f"threshold_{chosen}"],
                       "support_dice": details[f"support_dice_{chosen}"], **details}
            del dense
            _save_improved_embedding(path, candidates[chosen], details)
            return candidates[chosen].detach(), float(details["threshold"]), details
        finally:
            if region_prior is not None:
                region_prior.set_box(idx, saved_box)

    def prefit_embeddings(loaded: LoadedModel) -> None:
        """Fit the not-yet-cached embeddings of INR / NODE in parallel threads,
        each on its own copy of the model (fits change the embedding layer's
        output and the region-prior box, so they must not share one model).
        The evaluation afterwards loads them from the embedding cache."""
        if args.embedding_workers <= 1 or loaded.family not in ("inr", "node", PATIENT_WISE_FAMILY):
            return
        cache_path = (
            _improved_embedding_cache_path if args.embedding_fit == "improved" else _embedding_cache_path
        )
        pending = [
            info for info in embedding_cases
            if not patient_wise_seen(loaded, info)
            and not cache_path(
                loaded, args, info["lesion_id"], info["support"], device, long_horizon(info)
            ).is_file()
        ]
        if not pending:
            return
        workers = min(args.embedding_workers, len(pending))
        training_lesion_ids(  # fill the id cache before the threads start
            int(_literal_param(loaded.params, "lesion_trajectories_with_more_than_n_scans", 6)),
            bool(_literal_param(loaded.params, "use_only_growing_lesions", True)),
        )
        if loaded.family == PATIENT_WISE_FAMILY:
            for info in pending:  # prepared-index lookups before the threads start
                _patient_time_origin(info["trajectory"], _patient_wise_settings(loaded)[1])
        copies: queue.Queue = queue.Queue()
        for _ in range(workers):
            copies.put(LoadedModel(loaded.family, loaded.run_id, copy.deepcopy(loaded.model), loaded.params))

        def job(info: dict[str, Any]) -> None:
            target = copies.get()
            try:
                fit_or_load_embedding(target, info)
            finally:
                copies.put(target)

        print(f"Fitting {len(pending)} {loaded.family} embedding(s) with {workers} parallel workers.")
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futures = [pool.submit(job, info) for info in pending]
            for future in _print_progress(futures, f"{loaded.family} parallel embedding fits", "fits"):
                future.result()
        del copies
        if device.type == "cuda":
            torch.cuda.empty_cache()

    def run_embedding_case(loaded: LoadedModel, info: dict[str, Any]) -> None:
        """Score one (task, lesion) case: fit (or load) the embedding on the
        support scans and evaluate the evaluation scans."""
        lesion_id, trajectory = info["lesion_id"], info["trajectory"]
        if patient_wise_seen(loaded, info):
            print(f"Skipping {loaded.family} {info['split']} {lesion_id}: its patient is a "
                  f"training patient of {loaded.run_id[:8]} (all its lesions were trained on).")
            return
        idx = model_index(loaded, info)
        support, targets = info["support"], info["heldout_dates"]
        tag = f"{info['split']}_{lesion_id}"

        if loaded.family in POINT_FAMILIES:
            # Nothing to fit: each scored scan is predicted from the observed
            # scans before it (trajectory: scans 2..n, each from its predecessors).
            zero_embedding = _point_lstm_zero_embedding(loaded, device)
            target_cases = _embedding_target_cases(info)
            for case in target_cases:
                sums = cached_result(
                    f"{loaded.family}_embedding",
                    loaded.run_id,
                    case,
                    lambda target_volume, case=case: _infer_point_lstm(
                        loaded, case, target_volume, idx,
                        point_lstm_caches[loaded.run_id],
                        args.resolution, args.chunk_size, device,
                        embedding_override=zero_embedding,
                    ),
                    inference_key=(
                        "observed-history-zero-embedding"
                        if zero_embedding is not None
                        else "observed-history"
                    ),
                )
                record_result(f"{loaded.family}_embedding", loaded.run_id, case, sums)
            if args.plot_contact_sheets:
                _plot_point_lstm_contact_sheet(
                    loaded, lesion_id, trajectory,
                    [(case.history_dates, case.target_date) for case in target_cases],
                    idx, point_lstm_caches[loaded.run_id],
                    contact_dir / f"{loaded.family}_embedding_{tag}.png",
                    device, embedding_override=zero_embedding,
                )
            return

        lstm_dataset = None
        if loaded.family == "lstm":
            key = (loaded.run_id, lesion_id)
            if key not in embedding_lstm_datasets:
                try:
                    embedding_lstm_datasets[key] = _lstm_dataset([trajectory], loaded)
                except Exception as error:  # e.g. other datasets without LSTM grids
                    print(f"Skipping lstm embedding test for {lesion_id}: {error}")
                    embedding_lstm_datasets[key] = None
            lstm_dataset = embedding_lstm_datasets[key]
            if lstm_dataset is None:
                return

        fitted_embedding, threshold, details = fit_or_load_embedding(loaded, info, lstm_dataset)
        fitted_embedding_key = _embedding_fingerprint(fitted_embedding)
        if threshold != 0.5:
            fitted_embedding_key += f"-threshold{threshold:g}"
        if details is not None:
            embedding_fit_rows.append({
                "model": f"{loaded.family}_embedding", "run_id": loaded.run_id,
                "split": info["split"], "lesion_id": lesion_id, **details,
            })
            print(
                f"{loaded.family} {tag}: chose {details['chosen_fit']} at threshold "
                f"{details['threshold']:g} (support Dice "
                + ", ".join(f"{k[len('support_dice_'):]} {v:.3f}" for k, v in details.items()
                            if k.startswith("support_dice_"))
                + ")"
            )
        region_prior = getattr(loaded.model, "region_prior", None)
        saved_region_box = region_prior.get_box(idx) if region_prior is not None else None
        try:
            if region_prior is not None:
                box = support_box(trajectory, support)
                if box is not None:
                    region_prior.set_box(idx, box)
            for date in targets:
                case = _embedding_case(info, date)
                load_target = _load_target_volume
                inference_key = fitted_embedding_key
                if loaded.family == "lstm":
                    infer = lambda target_volume, case=case: _infer_lstm(
                        loaded, case, target_volume, 0, lstm_dataset,
                        args.resolution, args.chunk_size, device,
                        embedding_override=fitted_embedding,
                    )
                elif loaded.family == PATIENT_WISE_FAMILY:
                    protocol, root, margin_mm = _patient_wise_settings(loaded)
                    infer = lambda target_volume: _infer_patient_wise(
                        loaded, target_volume, idx, args.resolution,
                        args.chunk_size, device,
                        embedding_override=fitted_embedding,
                        threshold=threshold,
                    )
                    load_target = lambda case, root=root, margin_mm=margin_mm: (
                        _load_patient_wise_target_volume(case, root, margin_mm)
                    )
                    inference_key += f":patient-wise-v1:crop{margin_mm:g}mm"
                else:
                    infer = lambda target_volume: _infer_continuous_model(
                        loaded, target_volume, idx, args.resolution,
                        args.chunk_size, device,
                        embedding_override=fitted_embedding,
                        threshold=threshold,
                    )
                sums = cached_result(
                    f"{loaded.family}_embedding", loaded.run_id, case, infer,
                    inference_key=inference_key, load_target=load_target,
                )
                record_result(f"{loaded.family}_embedding", loaded.run_id, case, sums)
            if args.plot_contact_sheets and loaded.family != PATIENT_WISE_FAMILY:
                output_path = contact_dir / f"{loaded.family}_embedding_{tag}.png"
                try:
                    if loaded.family == "lstm":
                        _plot_lstm_contact_sheet(
                            loaded.model, trajectory, lstm_dataset, 0,
                            output_path, device, embedding_override=fitted_embedding,
                        )
                    else:
                        _plot_continuous_contact_sheet(
                            loaded.model, trajectory, idx, output_path, device,
                            embedding_override=fitted_embedding,
                        )
                except Exception as error:
                    print(f"Contact sheet for {loaded.family} {tag} failed: {error}")
        finally:
            if region_prior is not None:
                region_prior.set_box(idx, saved_region_box)

    # One bar over everything that gets scored: each scored scan of every model
    # and baseline, validation and new-lesion tasks (ETA assumes equal cost).
    embedding_targets = {
        "fitted": sum(len(info["heldout_dates"]) for info in embedding_cases),
        "from_history": sum(len(_embedding_target_cases(info)) for info in embedding_cases),
    }
    total_targets = 0
    for loaded in models:
        total_targets += len(cases)
        if not args.skip_embedding_test and loaded.family == PATIENT_WISE_FAMILY:
            total_targets += sum(
                len(info["heldout_dates"]) for info in embedding_cases
                if not patient_wise_seen(loaded, info)
            )
        elif not args.skip_embedding_test and loaded.family in EMBEDDING_SUPPORTED_FAMILIES:
            total_targets += embedding_targets[
                "from_history" if loaded.family in POINT_FAMILIES else "fitted"
            ]
    total_targets += len(BASELINE_NAMES) * (len(cases) + embedding_targets["from_history"])
    overall = tqdm(
        total=total_targets,
        desc="All tasks",
        unit=" scans",
        position=0,
        dynamic_ncols=True,
        file=sys.stderr,
    )

    for loaded in models:
        for case in _print_progress(
            cases,
            f"Evaluating {loaded.family} ({loaded.run_id[:8]})",
            "targets",
        ):
            if loaded.family == PATIENT_WISE_FAMILY:
                protocol, root, margin_mm = _patient_wise_settings(loaded)
                embedding_id = evaluation_embedding_id(
                    case.trajectory.patient_id, case.trajectory.label_id, root, patient_to_idx
                )
                sums = cached_result(
                    loaded.family,
                    loaded.run_id,
                    case,
                    lambda target_volume: _infer_patient_wise(
                        loaded, target_volume, embedding_id,
                        args.resolution, args.chunk_size, device,
                    ),
                    # the scored region and time origin are part of the key
                    inference_key=f"patient-wise-v1:{protocol}:crop{margin_mm:g}mm",
                    load_target=lambda case: _load_patient_wise_target_volume(
                        case, root, margin_mm
                    ),
                )
                record_result(loaded.family, loaded.run_id, case, sums)
                continue
            if loaded.family == "lstm":
                infer = lambda target_volume: _infer_lstm(
                    loaded,
                    case,
                    target_volume,
                    trajectory_indices[case.lesion_id],
                    lstm_datasets[loaded.run_id],
                    args.resolution,
                    args.chunk_size,
                    device,
                )
            elif loaded.family in POINT_FAMILIES:
                patient_idx = (
                    int(patient_to_idx[case.trajectory.patient_id]) * 100
                    + int(case.trajectory.label_id)
                )
                infer = lambda target_volume: _infer_point_lstm(
                    loaded,
                    case,
                    target_volume,
                    patient_idx,
                    point_lstm_caches[loaded.run_id],
                    args.resolution,
                    args.chunk_size,
                    device,
                )
            else:
                patient_idx = (
                    int(patient_to_idx[case.trajectory.patient_id]) * 100
                    + int(case.trajectory.label_id)
                )
                infer = lambda target_volume: _infer_continuous_model(
                    loaded,
                    target_volume,
                    patient_idx,
                    args.resolution,
                    args.chunk_size,
                    device,
                )
            sums = cached_result(
                loaded.family, loaded.run_id, case, infer
            )

            record_result(loaded.family, loaded.run_id, case, sums)

        if args.plot_contact_sheets and loaded.family == PATIENT_WISE_FAMILY:
            print(f"No contact sheets for {loaded.family}: not supported.")
        elif args.plot_contact_sheets:
            plotted_lesions = set()
            normal_plot_count = 0
            contact_sheet_dir = contact_dir
            for case in cases:
                if case.lesion_id in plotted_lesions:
                    continue
                plotted_lesions.add(case.lesion_id)
                normal_plot_count += 1
                output_path = contact_sheet_dir / (
                    f"{loaded.family}_normal_{normal_plot_count:02d}_"
                    f"{case.lesion_id}.png"
                )
                if loaded.family == "lstm":
                    _plot_lstm_contact_sheet(
                        loaded.model,
                        case.trajectory,
                        lstm_datasets[loaded.run_id],
                        trajectory_indices[case.lesion_id],
                        output_path,
                        device,
                    )
                elif loaded.family in POINT_FAMILIES:
                    _plot_point_lstm_contact_sheet(
                        loaded,
                        case.lesion_id,
                        case.trajectory,
                        [
                            (lesion_case.history_dates, lesion_case.target_date)
                            for lesion_case in cases
                            if lesion_case.lesion_id == case.lesion_id
                        ],
                        int(patient_to_idx[case.trajectory.patient_id]) * 100
                        + int(case.trajectory.label_id),
                        point_lstm_caches[loaded.run_id],
                        output_path,
                        device,
                    )
                else:
                    embedding_id = (
                        int(patient_to_idx[case.trajectory.patient_id]) * 100
                        + int(case.trajectory.label_id)
                    )
                    _plot_continuous_contact_sheet(
                        loaded.model,
                        case.trajectory,
                        embedding_id,
                        output_path,
                        device,
                    )
                if normal_plot_count == 5:
                    break

        model_metrics = _summary_metrics(rows, loaded.family)
        if model_metrics:
            mlflow.log_metrics(model_metrics)

        if (
            args.skip_embedding_test
            or loaded.family not in EMBEDDING_SUPPORTED_FAMILIES
        ):
            continue
        prefit_embeddings(loaded)
        for info in _print_progress(
            embedding_cases,
            f"{loaded.family} new-lesion embedding tests",
            "cases",
        ):
            run_embedding_case(loaded, info)
        embedding_metrics = _summary_metrics(rows, f"{loaded.family}_embedding")
        if embedding_metrics:
            mlflow.log_metrics(embedding_metrics)

    for model_name in BASELINE_NAMES:
        for case in _print_progress(
            cases, f"Evaluating {model_name}", "targets"
        ):
            growth_rate = _baseline_growth_rate(
                model_name, global_growth_rate, lesion_growth_rates[case.lesion_id]
            )
            sums = cached_result(
                model_name,
                "computed",
                case,
                lambda target_volume: _infer_dilation_baseline(
                    case,
                    target_volume,
                    growth_rate,
                    args.resolution,
                    args.chunk_size,
                ),
                growth_rate=growth_rate,
                inference_key=DILATION_CACHE_KEY,
            )
            record_result(
                model_name,
                "computed",
                case,
                sums,
                growth_rate=growth_rate,
            )
        baseline_metrics = _summary_metrics(rows, model_name)
        if baseline_metrics:
            mlflow.log_metrics(baseline_metrics)
        if embedding_cases:
            embedding_model_name = f"{model_name}_embedding"
            for info in _print_progress(
                embedding_cases,
                f"Evaluating {embedding_model_name}",
                "cases",
            ):
                # Each scored scan from the observed scans before it: copy the
                # last one, or dilate it (global rate; lesion rate from the first
                # and last observed scan, 0 with one observed scan).
                for case in _embedding_target_cases(info):
                    lesion_rate = (
                        info["growth_rate"] if info["heldout_scans"] > 0
                        else float(calculate_lesion_growth_rate_mm(case.trajectory, case.history_dates))
                    )
                    embedding_growth_rate = _baseline_growth_rate(
                        model_name, global_growth_rate, lesion_rate
                    )
                    sums = cached_result(
                        embedding_model_name,
                        "computed",
                        case,
                        lambda target_volume, case=case, rate=embedding_growth_rate: _infer_dilation_baseline(
                            case, target_volume, rate, args.resolution, args.chunk_size,
                        ),
                        growth_rate=embedding_growth_rate,
                        inference_key=DILATION_CACHE_KEY,
                    )
                    record_result(
                        embedding_model_name, "computed", case, sums,
                        growth_rate=embedding_growth_rate,
                    )
            embedding_metrics = _summary_metrics(rows, embedding_model_name)
            if embedding_metrics:
                mlflow.log_metrics(embedding_metrics)

    overall.close()
    results_path = artifact_dir / "validation_arena_results.csv"
    with results_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    if embedding_fit_rows:
        fit_path = artifact_dir / "embedding_fits.csv"
        fieldnames = list(dict.fromkeys(key for row in embedding_fit_rows for key in row))
        with fit_path.open("w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(embedding_fit_rows)
        for model_name in sorted({row["model"] for row in embedding_fit_rows}):
            model_rows = [row for row in embedding_fit_rows if row["model"] == model_name]
            for split in ("trajectory", "extrapolation"):
                split_rows = [row for row in model_rows if row["split"] == split]
                if split_rows:
                    choices = {name: sum(row["chosen_fit"] == name for row in split_rows)
                               for name in ("main", "main_combination", "arena")}
                    validation_params[f"{model_name}_{split}_chosen_fits"] = json.dumps(choices)
                    validation_params[f"{model_name}_{split}_median_threshold"] = str(
                        float(np.median([row["threshold"] for row in split_rows]))
                    )
    if embedding_cases:
        (artifact_dir / "embedding_cases.json").write_text(json.dumps([
            {key: value for key, value in info.items() if key != "trajectory"}
            for info in embedding_cases
        ], indent=2))
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(results_path, args.output)
        print(f"\nPer-target results also copied to {args.output}")
    model_names_to_summarize = []
    for loaded in models:
        model_names = [loaded.family]
        if (
            not args.skip_embedding_test
            and loaded.family in EMBEDDING_SUPPORTED_FAMILIES
        ):
            model_names.append(f"{loaded.family}_embedding")
        model_names_to_summarize.extend(model_names)
    model_names_to_summarize.extend(BASELINE_NAMES)
    if embedding_cases:
        model_names_to_summarize.extend(
            f"{name}_embedding" for name in BASELINE_NAMES
        )
    for model_name in model_names_to_summarize:
        splits = (
            ("trajectory", "extrapolation")
            if model_name.endswith("_embedding")
            else ("interpolation", "extrapolation")
        )
        for split in splits:
            split_rows = [
                row
                for row in rows
                if row["model"] == model_name and row["split"] == split
            ]
            if split_rows:
                prefix = f"{model_name}_{split}"
                if split == "extrapolation":
                    weights = _extrapolation_weights(split_rows)
                    print(
                        f"{model_name} extrapolation weights: "
                        + ", ".join(
                            f"{lesion_id}={weight:.4g}"
                            for lesion_id, weight in sorted(weights.items())
                        )
                    )
                dice_score = float(
                    _average_metric(split_rows, "dice_score")
                )
                volume_errors = [
                    row["wrongly_predicted_volume_cm3"] for row in split_rows
                ]
                validation_params.update(
                    {
                        f"{prefix}_dice_loss": str(1.0 - dice_score),
                        f"{prefix}_dice_score": str(dice_score),
                        f"{prefix}_median_wrongly_predicted_volume_cm3": str(
                            float(np.median(volume_errors))
                        ),
                        f"{prefix}_average_wrongly_predicted_volume_cm3": str(
                            _average_metric(
                                split_rows, "wrongly_predicted_volume_cm3"
                            )
                        ),
                        f"{prefix}_wrongly_predicted_volume_cm3": str(
                            float(np.sum(volume_errors))
                        ),
                    }
                )
                print(
                    f"{model_name} {split}: "
                    f"dice loss={1.0 - dice_score:.5f}, "
                    f"dice score={dice_score:.5f}, "
                    f"median volume error={np.median(volume_errors):.5f} cm^3, "
                    f"average volume error="
                    f"{_average_metric(split_rows, 'wrongly_predicted_volume_cm3'):.5f} cm^3, "
                    f"total volume error={np.sum(volume_errors):.5f} cm^3, "
                    f"(n={len(split_rows)})"
                )
    summary_params = {
        key: value
        for key, value in validation_params.items()
        if key not in logged_params
    }
    if summary_params:
        mlflow.log_params(summary_params)
    # Everything this run produced (results CSV, embedding cases, contact sheets)
    mlflow.log_artifacts(str(artifact_dir))
    print(
        "Logged validation parameters, per-target CSV and plots to MLflow "
        f"experiment 'Validation' (run {mlflow.active_run().info.run_id})."
    )
    mlflow.end_run()


if __name__ == "__main__":
    try:
        main()
    except BaseException:
        if mlflow.active_run() is not None:
            mlflow.end_run(status="FAILED")
        raise