"""Close-up grid of lesion predictions for the paper.

Three lesions, each a block of 7 rows x 3 columns. Rows are the models: three
dilation baselines (copy last scan, global rate, lesion rate) and four deep
learning models (INR, Point-LSTM, Point-Mamba, Neural ODE). Columns are three
timepoints: the first scan, one context scan picked by size change (as in
plot_main_page.py) and the last (extrapolation) scan. The interpolation scan and
earlier extrapolation scans are left out. Red contour: label, green contour: prediction,
both on the lesion's axial slice, cropped around the lesion. The dashed gold frame
marks the extrapolation scan.

Only 2D slices at the label dates are inferred (not the 3D timeline), and the
per-lesion results are cached next to the output, so re-plotting is cheap:

    python experiments/11_paper/close_up_grid/plot_close_up_grid.py              # uses cache
    python experiments/11_paper/close_up_grid/plot_close_up_grid.py --recompute  # ignore cache
    python experiments/11_paper/close_up_grid/plot_close_up_grid.py --lesions YG_0Y74OO0HCJZA_lesion_1
"""

import argparse
import json
import math
import os
import sys
import zlib
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import mlflow
from mlflow.pytorch import load_model
from mlflow.tracking import MlflowClient
import numpy as np
import torch

# plot_main_page.py lives in the parent directory (experiments/11_paper).
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# plot_main_page registers the Roboto font, puts the project root on sys.path,
# and provides the model, label and MRI helpers reused below.
import plot_main_page as main_plot
from utils.dataloader_point_lstm import (
    ScanCache,
    batch_to_device,
    collate_history,
    history_arrays,
    load_validation_samples,
    training_dates,
)
from utils.model_last_scan import calculate_lesion_growth_rate_mm, dilate_mm
from utils.model_point_mamba import PointMamba


CACHE_VERSION = 6  # 6: 3 columns, no interpolation scan; 5: 5: Point-Mamba row, 4 columns with only the last evaluation scan; 4: 4: dilation from the last scan; 3: last-day-copy row back; 2: first-scan dilation, extrapolation flags
N_LESIONS = 3
DEFAULT_LESIONS = (
    "YG_NRSFSRTTONBY_lesion_3",
    "YG_R4Z3IXHG01L2_lesion_1",
    "YG_DFS01ZHF1G5R_lesion_2",
)
N_COLUMNS = 3
LESIONS_PER_ROW = 3
CELL_HEIGHT_RATIO = 0.68  # cell height / width: crops the close-ups vertically
# Hand-picked middle column (day since the first scan) per lesion; other lesions
# use the size-change rule of _panel_indices.
MIDDLE_DAY_OVERRIDES = {
    "YG_R4Z3IXHG01L2_lesion_1": 781,  # instead of 340
}
DEFAULT_PMAMBA_RUN_ID = "61a0671bc2b94ceca8ae40ee315bf2da"  # Point-Mamba + SDF prior (configs/07_mamba)
BATCH_SIZE = 8192
VALIDATION_EXPERIMENT = "Uniform Grid Validation"
GLOBAL_RATE_PARAM = "dilation_global_growth_rate_mm_per_day"
OUTPUT_PATH = main_plot.PROJECT_ROOT / "experiments/11_paper/close_up_grid/close_up_grid.png"

# Row order of the predictions array and of the figure, top to bottom.
ROW_KEYS = ("dilation_global", "copy", "dilation_lesion", "inr", "plstm", "pmamba", "node")
ROW_LABELS = (
    "Global\nDilation\nModel",
    "Last-day-copy\nModel",
    "Lesion-specific\nDilation\nModel",
    "INR",
    "Latent\nLSTM",  # paper name; the row is computed by the Point-LSTM run (DEFAULT_PLSTM_RUN_ID)
    "Latent\nMamba",  # Point-Mamba run (DEFAULT_PMAMBA_RUN_ID)
    "Latent\nNeural ODE",
)


def _arguments():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--tracking-uri", default=main_plot.TRACKING_URI)
    parser.add_argument("--run-id", default=main_plot.RUN_ID, help="Neural ODE run")
    parser.add_argument("--model-artifact", default=main_plot.MODEL_ARTIFACT)
    parser.add_argument("--inr-run-id", default=main_plot.DEFAULT_INR_RUN_ID)
    parser.add_argument("--inr-model-artifact", default="lesion_inr_model")
    parser.add_argument("--plstm-run-id", default=main_plot.DEFAULT_PLSTM_RUN_ID)
    parser.add_argument("--plstm-model-artifact", default="point_lstm_model")
    parser.add_argument("--pmamba-run-id", default=DEFAULT_PMAMBA_RUN_ID)
    parser.add_argument("--pmamba-model-artifact", default="point_mamba_model")
    parser.add_argument(
        "--validation-run-id",
        help=f"'{VALIDATION_EXPERIMENT}' run that logged the global dilation rate "
             "(default: the newest run that has it).",
    )
    parser.add_argument(
        "--lesions", nargs="+", default=list(DEFAULT_LESIONS),
        help="Lesion names such as YG_0Y74OO0HCJZA_lesion_1 (default: "
             f"{', '.join(DEFAULT_LESIONS)}).",
    )
    parser.add_argument("--recompute", action="store_true", help="Ignore cached predictions.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def _global_growth_rate(tracking_uri, run_id):
    """Global dilation rate (mm/day) logged by validation_arena.py."""
    client = MlflowClient(tracking_uri)
    if run_id:
        runs = [client.get_run(run_id)]
    else:
        experiment = client.get_experiment_by_name(VALIDATION_EXPERIMENT)
        if experiment is None:
            raise ValueError(f"No MLflow experiment named {VALIDATION_EXPERIMENT!r}.")
        runs = client.search_runs(
            [experiment.experiment_id],
            order_by=["attributes.start_time DESC"],
            max_results=200,
        )
    for run in runs:
        value = run.data.params.get(GLOBAL_RATE_PARAM)
        if value is not None:
            return float(value), run.info.run_id
    raise ValueError(
        f"No validation run has {GLOBAL_RATE_PARAM!r}; pass --validation-run-id."
    )


def _lesion_name(trajectory):
    return f"{trajectory.patient_id}_lesion_{trajectory.label_id}"


def _select_trajectories(trajectories, names):
    if not names:
        return list(trajectories[:N_LESIONS])
    by_name = {_lesion_name(trajectory): trajectory for trajectory in trajectories}
    wanted = [Path(name).stem for name in names]
    missing = [name for name in wanted if name not in by_name]
    if missing:
        raise ValueError(f"Lesions not in the plotting dataset: {missing}")
    return [by_name[name] for name in wanted]


def _load_models(args, device):
    node = load_model(f"runs:/{args.run_id}/{args.model_artifact}", map_location=device)
    if not isinstance(node, (main_plot.NeuralODE_INR, main_plot.NeuralODETranslationINR)):
        raise TypeError(f"Expected a Neural ODE model, got {type(node).__name__}.")
    inr = load_model(f"runs:/{args.inr_run_id}/{args.inr_model_artifact}", map_location=device)
    if not isinstance(inr, main_plot.LesionINR):
        raise TypeError(f"Expected LesionINR, got {type(inr).__name__}.")
    plstm = load_model(f"runs:/{args.plstm_run_id}/{args.plstm_model_artifact}", map_location=device)
    if not isinstance(plstm, main_plot.PointLSTM) or isinstance(plstm, PointMamba):
        raise TypeError(f"Expected PointLSTM, got {type(plstm).__name__}.")
    plstm.ring_mm = main_plot._point_lstm_ring_mm(args.tracking_uri, args.plstm_run_id)
    pmamba = load_model(f"runs:/{args.pmamba_run_id}/{args.pmamba_model_artifact}", map_location=device)
    if not isinstance(pmamba, PointMamba):
        raise TypeError(f"Expected PointMamba, got {type(pmamba).__name__}.")
    pmamba.ring_mm = main_plot._point_lstm_ring_mm(args.tracking_uri, args.pmamba_run_id)
    return {
        "node": node.to(device).eval(),
        "inr": inr.to(device).eval(),
        "plstm": plstm.to(device).eval(),
        "pmamba": pmamba.to(device).eval(),
    }


def _node_slices(model, patient_idx, days, slice_xyz, slice_shape, device):
    states = main_plot._ode_states(model, patient_idx, days)
    plain_encoding = main_plot._encode_chunks(model, slice_xyz, device, BATCH_SIZE)
    masks = []
    for state in states:
        encoding = plain_encoding
        if isinstance(state, tuple):
            encoding = main_plot._encode_chunks(
                model, slice_xyz, device, BATCH_SIZE, state[1]
            )
        mask = main_plot._prediction_slice_masks(
            model,
            encoding,
            state,
            model_xyz=slice_xyz,
            patient_idx=patient_idx,
            batch_size=BATCH_SIZE,
        )
        masks.append(mask.reshape(slice_shape))
    return masks


def _inr_slices(model, patient_idx, days, slice_xyz, slice_shape, device):
    dtype = next(model.parameters()).dtype
    masks = []
    for day in days:
        time_column = np.full((len(slice_xyz), 1), float(day), dtype=np.float32)
        coords = np.concatenate([slice_xyz, time_column], axis=1)
        logits = model(
            torch.as_tensor(coords, dtype=dtype, device=device).unsqueeze(0),
            patient_idx,
        )
        masks.append((logits.reshape(-1) >= 0).cpu().numpy().reshape(slice_shape))
    return masks


def _point_lstm_slices(model, trajectory, patient_idx, days, slice_xyz, slice_shape, device):
    """Point-LSTM and Point-Mamba (same interface). Same history rule as the Point-LSTM volume in plot_main_page.py: the training
    scans before each day, held-out scans are never used."""
    scan_cache = ScanCache(sdf_clip_mm=model.sdf_clip_mm)
    known = [str(d) for d in training_dates(trajectory, load_validation_samples())]
    entries = {d: scan_cache.get(trajectory, d) for d in known}
    rng_seed = zlib.crc32(_lesion_name(trajectory).encode())
    contexts = {}
    masks = []
    for day in days:
        history = [d for d in known if entries[d].time < float(day) - 0.5] or known[:1]
        history = tuple(history[-model.max_history_len:])
        if history not in contexts:
            rng = np.random.default_rng(rng_seed)
            batch = batch_to_device(collate_history([history_arrays(
                [entries[d] for d in history], model.history_points, rng, model.ring_mm
            )]), device)
            contexts[history] = model.encode_history(batch)
        time_tensor = torch.tensor([float(day)], dtype=torch.float32, device=device)
        z = model.latent(contexts[history], time_tensor, patient_idx)
        sdf = None
        if model.use_sdf_prior:
            sdf = torch.from_numpy(
                entries[history[-1]].sdf_at_model(slice_xyz)
            ).view(1, -1, 1).to(device)
        coords = torch.as_tensor(slice_xyz, dtype=torch.float32, device=device).unsqueeze(0)
        logits = model.decode(coords, z, sdf)
        masks.append((logits.reshape(-1) >= 0).cpu().numpy().reshape(slice_shape))
    return masks


def _last_scan_copy_slices(labels, dates, training, training_days, panel_days, lesion_z):
    """Last training scan before each day, copied unchanged (the last-scan baseline)."""
    slices = []
    for day in panel_days:
        earlier = [i for i, d in enumerate(training_days) if d < day - 0.5]
        anchor = earlier[-1] if earlier else 0
        base = np.asarray(labels[dates.index(training[anchor])]) > 0.5
        slices.append(base[:, :, lesion_z])
    return slices


def _last_scan_dilation_slices(labels, affine, dates, training, training_days, panel_days,
                               lesion_z, growth_rate):
    """Last training scan before each day, grown by growth_rate * days since it
    (the dilation baselines of validation_arena.py)."""
    slices = []
    for day in panel_days:
        earlier = [i for i, d in enumerate(training_days) if d < day - 0.5]
        anchor = earlier[-1] if earlier else 0
        base = np.asarray(labels[dates.index(training[anchor])]) > 0.5
        elapsed = max(0.0, float(day) - training_days[anchor])
        grown = dilate_mm(base, affine, elapsed * growth_rate)
        slices.append(grown[:, :, lesion_z])
    return slices


def _pad_to_slice(masks, box, slice_shape):
    """Place crop-sized masks back into the full slice (zeros outside the crop)."""
    row_start, row_stop, column_start, column_stop = box
    padded = []
    for mask in masks:
        full = np.zeros(slice_shape, dtype=bool)
        full[row_start:row_stop, column_start:column_stop] = mask
        padded.append(full)
    return padded


def _panel_indices(dates, label_radii_mm, interpolation_date, held_out,
                   label_days=None, middle_day=None):
    """N_COLUMNS scans: the first, the last (the extrapolation scan shown) and context
    scans picked by size change as in plot_main_page.py. The interpolation scan and
    earlier held-out scans are skipped."""
    last = len(dates) - 1
    candidates = [
        i for i, d in enumerate(dates)
        if i == last or (d not in held_out and d != interpolation_date)
    ]
    sizes = main_plot._volume_from_radius_mm(np.asarray(label_radii_mm, dtype=float)[candidates])
    if middle_day is not None and N_COLUMNS == 3:
        inner = candidates[1:-1]
        middle = min(inner, key=lambda i: abs(float(label_days[i]) - middle_day))
        return np.asarray([candidates[0], middle, last], dtype=int)
    picked = main_plot._representative_label_indices(sizes, None, max_labels=N_COLUMNS)
    return np.asarray(candidates, dtype=int)[picked]


def _lesion_closeups(trajectory, dataloader, models, global_rate, validation, device):
    """Close-up slices for one lesion: mri, label, predictions (ROW_KEYS order), days."""
    dates = [str(d) for d in trajectory.allowed_dates]
    labels, label_days, affine, geometry, shape, lesion_z, label_radii_mm = (
        main_plot._trajectory_data(trajectory)
    )
    interpolation_date = main_plot._interpolation_date(trajectory)
    sample = validation.get(f"{trajectory.patient_id}_{trajectory.label_id}") or {}
    held_out = {str(d) for d in sample.get("extrapolation_dates", [])}
    panel_indices = _panel_indices(
        dates, label_radii_mm, interpolation_date, held_out,
        label_days, MIDDLE_DAY_OVERRIDES.get(_lesion_name(trajectory)),
    )
    panel_days = np.asarray(label_days, dtype=float)[panel_indices]

    training = [str(d) for d in training_dates(trajectory, validation)]
    training_days = [float(label_days[dates.index(d)]) for d in training]
    lesion_rate = float(calculate_lesion_growth_rate_mm(trajectory, training))

    dilation_args = (labels, affine, dates, training, training_days, panel_days, lesion_z)
    copy = _last_scan_copy_slices(labels, dates, training, training_days, panel_days, lesion_z)
    dilation_global = _last_scan_dilation_slices(*dilation_args, global_rate)
    dilation_lesion = _last_scan_dilation_slices(*dilation_args, lesion_rate)

    # Query the models only inside the crop that gets plotted (same window as _render).
    label_stack = np.stack([labels[i][:, :, lesion_z] > 0.5 for i in panel_indices])
    center_row, center_column, half = _crop_window(label_stack, shape[:2])
    row_start = max(0, int(np.floor(center_row - half)))
    row_stop = min(shape[0], int(np.ceil(center_row + half)))
    column_start = max(0, int(np.floor(center_column - half)))
    column_stop = min(shape[1], int(np.ceil(center_column + half)))
    box = (row_start, row_stop, column_start, column_stop)
    grid_rows, grid_columns = np.meshgrid(
        np.arange(row_start, row_stop), np.arange(column_start, column_stop), indexing="ij"
    )
    voxels = np.stack(
        [grid_rows.ravel(), grid_columns.ravel(), np.full(grid_rows.size, lesion_z)], axis=1
    ).astype(np.float32)
    slice_xyz = main_plot._voxel_to_model_space(voxels, affine, geometry.volume_center_phys)
    crop_shape = grid_rows.shape

    patient_idx = torch.tensor([trajectory.embedding_id], dtype=torch.long, device=device)
    with torch.inference_mode():
        inr = _inr_slices(models["inr"], patient_idx, panel_days, slice_xyz, crop_shape, device)
        plstm = _point_lstm_slices(
            models["plstm"], trajectory, patient_idx, panel_days, slice_xyz, crop_shape, device
        )
        pmamba = _point_lstm_slices(
            models["pmamba"], trajectory, patient_idx, panel_days, slice_xyz, crop_shape, device
        )
        node = _node_slices(models["node"], patient_idx, panel_days, slice_xyz, crop_shape, device)
    inr, plstm, pmamba, node = (
        _pad_to_slice(masks, box, shape[:2]) for masks in (inr, plstm, pmamba, node)
    )

    predictions = [dilation_global, copy, dilation_lesion, inr, plstm, pmamba, node]
    mri_slices = main_plot._aligned_mri_slices(dataloader, trajectory, affine, shape, lesion_z)
    return {
        "mri": np.stack([mri_slices[i] for i in panel_indices]).astype(np.float32),
        "label": np.stack([labels[i][:, :, lesion_z] > 0.5 for i in panel_indices]),
        "predictions": np.stack([np.stack(rows) for rows in predictions]).astype(bool),
        "days": panel_days,
        "dates": np.asarray([dates[i] for i in panel_indices]),
        "interpolation": np.asarray([dates[i] == interpolation_date for i in panel_indices]),
        "extrapolation": np.asarray([dates[i] in held_out for i in panel_indices]),
        "name": np.asarray(_lesion_name(trajectory)),
    }


def _signature(args, name, global_rate):
    return json.dumps(
        {
            "version": CACHE_VERSION,
            "lesion": name,
            "middle_day": MIDDLE_DAY_OVERRIDES.get(name),
            "columns": N_COLUMNS,
            "global_growth_rate_mm_per_day": global_rate,
            "node": [args.run_id, args.model_artifact],
            "inr": [args.inr_run_id, args.inr_model_artifact],
            "plstm": [args.plstm_run_id, args.plstm_model_artifact],
            "pmamba": [args.pmamba_run_id, args.pmamba_model_artifact],
        },
        sort_keys=True,
    )


def _read_cache(path, signature):
    if not path.is_file():
        return None
    try:
        with np.load(path, allow_pickle=False) as archive:
            if str(archive["signature"]) != signature:
                return None
            return {key: archive[key] for key in archive.files if key != "signature"}
    except (OSError, ValueError, KeyError) as error:
        print(f"Ignoring unreadable cache {path}: {error}")
        return None


def _write_cache(path, signature, data):
    temporary = path.with_name(path.name + ".tmp")
    with temporary.open("wb") as file:
        np.savez_compressed(file, signature=np.asarray(signature), **data)
    os.replace(temporary, path)


def _crop_window(label_slices, shape):
    """Centre and half-width of a square crop around the lesion (union over panels)."""
    height, width = shape
    rows, columns = np.nonzero(np.any(label_slices, axis=0))
    if rows.size == 0:
        return height / 2, width / 2, min(height, width) / 4
    row_min, row_max = rows.min(), rows.max()
    column_min, column_max = columns.min(), columns.max()
    size = max(row_max - row_min + 1, column_max - column_min + 1)
    half = min(max(16, math.ceil(size * 1.5)), height / 2, width / 2)
    center_row = np.clip((row_min + row_max) / 2, half, height - half)
    center_column = np.clip((column_min + column_max) / 2, half, width - half)
    return center_row, center_column, half


def _draw_cell(ax, mri, label, prediction, window, frame):
    """frame: None, "interpolation" (solid gold) or "extrapolation" (dashed)."""
    center_row, center_column, half = window
    low, high = np.percentile(mri, [1, 99])
    if low == high:
        high = low + 1
    ax.imshow(mri, cmap="gray", vmin=low, vmax=high, origin="upper")
    if np.any(label):
        ax.contour(label, levels=[0.5], colors=[main_plot.LABEL_COLOR], linewidths=0.9)
    if np.any(prediction):
        ax.contour(prediction, levels=[0.5], colors=[main_plot.PREDICTION_COLOR], linewidths=0.9)
    ax.set_xlim(center_column - half, center_column + half)
    half_height = half * CELL_HEIGHT_RATIO
    ax.set_ylim(center_row + half_height, center_row - half_height)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(frame is not None)
        spine.set_edgecolor(
            main_plot.INTERPOLATION_COLOR if frame == "interpolation"
            else main_plot.EVALUATION_LABEL_COLOR
        )
        spine.set_linestyle("--" if frame == "extrapolation" else "-")
        spine.set_linewidth(2.0)


def _render(lesions, output_path):
    lesion_rows = math.ceil(len(lesions) / LESIONS_PER_ROW)
    figure = plt.figure(figsize=(17, 12.3 * CELL_HEIGHT_RATIO * lesion_rows + 1.2))
    outer = figure.add_gridspec(
        lesion_rows,
        LESIONS_PER_ROW,
        left=0.12,
        right=0.995,
        top=0.925,
        bottom=0.065,
        hspace=0.12,
        wspace=0.05,
    )
    for index, lesion in enumerate(lesions):
        block = outer[index // LESIONS_PER_ROW, index % LESIONS_PER_ROW].subgridspec(
            len(ROW_KEYS), N_COLUMNS, wspace=0.04, hspace=0.015
        )
        window = _crop_window(lesion["label"], lesion["label"].shape[1:])
        for row in range(len(ROW_KEYS)):
            for column in range(N_COLUMNS):
                ax = figure.add_subplot(block[row, column])
                if lesion["interpolation"][column]:
                    frame = "interpolation"
                elif lesion["extrapolation"][column]:
                    frame = "extrapolation"
                else:
                    frame = None
                _draw_cell(
                    ax,
                    lesion["mri"][column],
                    lesion["label"][column],
                    lesion["predictions"][row, column],
                    window,
                    frame,
                )
                if row == 0 and column == 0:
                    patient, lesion_id = str(lesion["name"]).split("_lesion_")
                    ax.set_title(
                        f"Lesion {lesion_id} of patient {patient}", loc="left", fontsize=16
                    )
                if column == 0 and index % LESIONS_PER_ROW == 0:
                    last_row = row == len(ROW_KEYS) - 1
                    ax.text(
                        -0.06, 0.5, ROW_LABELS[row],
                        transform=ax.transAxes, ha="right", va="center", fontsize=20,
                        multialignment="right",
                        fontweight="bold" if last_row else "normal",
                    )
                if row == len(ROW_KEYS) - 1:
                    ax.text(
                        0.5, -0.05, f"{lesion['days'][column]:.0f} d",
                        transform=ax.transAxes, ha="center", va="top",
                        fontsize=9, color="grey",
                    )
    figure.legend(
        handles=[
            Line2D([], [], color=main_plot.LABEL_COLOR, linewidth=2, label="Label"),
            Line2D([], [], color=main_plot.PREDICTION_COLOR, linewidth=2, label="Prediction"),
            Patch(facecolor="none", edgecolor=main_plot.EVALUATION_LABEL_COLOR, linewidth=2,
                  linestyle="--", label="Extrapolation scan"),
        ],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=13,
    )
    figure.suptitle("Lesion close-ups comparison", y=0.985, fontsize=16)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(figure)
    print(f"Saved plot to {output_path}")


def main():
    args = _arguments()
    mlflow.set_tracking_uri(args.tracking_uri)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)

    global_rate, global_run_id = _global_growth_rate(args.tracking_uri, args.validation_run_id)
    print(f"Global dilation rate {global_rate:.4g} mm/day (validation run {global_run_id}).")
    validation = load_validation_samples()
    dataloader, plotting_dataset = main_plot._plotting_dataset()
    selected = _select_trajectories(plotting_dataset.trajectories, args.lesions)

    cache_dir = args.output.parent / f"{args.output.stem}_data"
    cache_dir.mkdir(parents=True, exist_ok=True)
    data_by_name = {}
    to_compute = []
    for trajectory in selected:
        name = _lesion_name(trajectory)
        signature = _signature(args, name, global_rate)
        cached = None if args.recompute else _read_cache(cache_dir / f"{name}.npz", signature)
        if cached is not None:
            print(f"Using cached close-ups for {name}")
            data_by_name[name] = cached
        else:
            to_compute.append(trajectory)

    if to_compute:
        models = _load_models(args, device)
        plotting_dataset.trajectories = to_compute
        for index, _ in enumerate(to_compute):
            # plotting_dataset[] sets the embedding id that the models need.
            trajectory = plotting_dataset[index]
            name = _lesion_name(trajectory)
            print(f"Computing close-ups for {name} ({index + 1}/{len(to_compute)})")
            data = _lesion_closeups(
                trajectory, dataloader, models, global_rate, validation, device
            )
            _write_cache(
                cache_dir / f"{name}.npz",
                _signature(args, name, global_rate),
                data,
            )
            data_by_name[name] = data

    lesions = [data_by_name[_lesion_name(trajectory)] for trajectory in selected]
    _render(lesions, args.output)


if __name__ == "__main__":
    main()
