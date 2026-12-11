"""Toy test: NODE embedding fit with artificial future timepoints (future prior).

Setting: the new-lesion extrapolation task: every growth scan but the last is
fitted, the last one is predicted (e.g. 4 fitted scans). With --long-horizon,
as validation_arena.py --long-horizon-prediction: all scans but the last two
are fitted, the second-to-last is skipped and only the last one is predicted.
Only the Neural ODE is evaluated; validation_arena.py is not touched.

Idea: with only the observed scans, the fitted trajectories often go flat or
shrink right after the last fitted scan, although every lesion is a growth
phase. The fit therefore also sees artificial scans between the last fitted
scan and the extrapolation date (--pseudo-count of them, evenly spaced, the
last one at the extrapolation date), built from the LAST FITTED mask:

    label 1     the core of the last mask (eroded by --core-erosion-mm)
    unlabeled   the shell: everything within --shell-mm (20) of the last mask,
                and the eroded rim of the mask itself (no loss there)
    label 0     background beyond the shell, in a crop that reaches
                --background-margin-mm further out

So the prior only says "the lesion is still there and has not jumped far
away"; how much it grows inside the shell is left to the model. The pseudo
loss is masked (only labeled voxels: all core voxels + importance-weighted
background, plain BCE x --dense-bce-weight + soft Dice, as the dense fit) and
added with a low weight (--pseudo-weights) to every optimizer step, using one
random pseudo timepoint per step. The extrapolation date is known when the
prediction is made, so no target information is used.

The fit itself is the arena's improved "main" fit (validation_arena._fit_embedding:
convex combination on sampled support points, then the dense direct phase on
the support crops, best support-Dice epoch), followed by the threshold
calibration on the REAL support crops. Pseudo weight 0 is that fit unchanged
(the reference); the safety-net candidates of the arena are not run.

Scored per lesion: Dice on the extrapolation scan on the arena's uniform grid
(--resolution, region-prior box from the fitted scans as in the arena),
predicted and true volume at the last fitted scan and at the target, and
their growth ratio.

Example (from the repository root):

    python experiments/15_future_prior/future_prior_fit.py --pseudo-weights 0 0.1 0.3

Outputs: --output-dir/results.csv (one row per lesion and weight) and
summary.csv (mean per weight).
"""

import argparse
import csv
import json
import random
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

import mlflow  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.optim as optim  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402
from scipy.ndimage import distance_transform_edt  # noqa: E402
from tqdm import tqdm  # noqa: E402

import validation_arena as va  # noqa: E402
from utils.embedding_fit_dense import DenseSupport, calibrate_threshold, weighted_bce_dice  # noqa: E402
from utils.loss_bce_dice import Loss_BCE_Dice  # noqa: E402
from utils.new_lesion_fit import (  # noqa: E402
    EMBEDDING_MIN_LR,
    basis_rows,
    global_lesion_id,
    learning_rate_exhausted,
    lesion_dates,
    lesion_index,
    load_lesion_list,
    support_box,
    training_lesion_ids,
    uniform_coefficients,
)
from utils.paths import DatasetPaths  # noqa: E402


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--node-run-id", default="b9d08dec5e6c4c37bc9e1beeb01159b2")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5124")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--lesion-list", type=Path,
        default=REPO / "experiments/03_new_patient_fit/yale_15_big_growing_lesions.json",
    )
    parser.add_argument("--max-lesions", type=int, default=None, help="Only the first N lesions (smoke test).")
    parser.add_argument(
        "--long-horizon", action="store_true",
        help="Fit all scans but the last two, skip the second-to-last, predict the last one.",
    )
    # Future prior
    parser.add_argument(
        "--pseudo-weights", type=float, nargs="+", default=[0.0, 0.1, 0.3],
        help="Weights of the pseudo loss next to the real loss; 0 = the plain fit (default: 0 0.1 0.3).",
    )
    parser.add_argument(
        "--pseudo-count", type=int, default=3,
        help="Artificial timepoints, evenly spaced after the last fitted scan up to the "
             "extrapolation date (included) (default: 3).",
    )
    parser.add_argument("--shell-mm", type=float, default=20.0, help="Unlabeled shell around the last mask (default: 20).")
    parser.add_argument(
        "--core-erosion-mm", type=float, default=2.0,
        help="Positive core = last mask eroded by this (whole mask if nothing is left) (default: 2).",
    )
    parser.add_argument(
        "--background-margin-mm", type=float, default=15.0,
        help="Background labeled beyond the shell up to this distance (default: 15).",
    )
    parser.add_argument(
        "--pseudo-phases", choices=("both", "direct"), default="both",
        help="Use the pseudo loss in both fit phases (default) or only in the dense direct phase.",
    )
    # Fit settings: the arena's improved fit defaults
    parser.add_argument("--embedding-epochs", type=int, default=200)
    parser.add_argument("--embedding-combination-epochs", type=int, default=30)
    parser.add_argument("--embedding-lr", type=float, default=1.0)
    parser.add_argument("--embedding-min-lr", type=float, default=EMBEDDING_MIN_LR)
    parser.add_argument("--embedding-batch-size", type=int, default=5)
    parser.add_argument("--embedding-samples-per-epoch", type=int, default=20)
    parser.add_argument("--dense-margin-mm", type=float, default=20.0)
    parser.add_argument("--dense-bce-weight", type=float, default=0.1)
    parser.add_argument("--dense-negatives", type=int, default=16384)
    parser.add_argument("--scheduler-patience", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    # Scoring
    parser.add_argument("--resolution", type=int, default=200, help="Arena grid points per axis (default: 200).")
    parser.add_argument("--chunk-size", type=int, default=65536)
    parser.add_argument("--output-dir", type=Path, default=REPO / "outputs/future_prior")
    return parser.parse_args()


class FuturePrior:
    """Artificial scans after the last fitted scan, built from the last fitted mask."""

    def __init__(self, trajectory, last_date, pseudo_times, shell_mm, core_erosion_mm,
                 background_margin_mm, device):
        (labels, _), affine = trajectory.load_labels_for_inr(
            selected_date=str(last_date), absolute_day_number=True, affine=True
        )
        mask = np.asarray(labels) > 0.5
        if not mask.any():
            raise ValueError(f"Last fitted scan {last_date} contains no lesion voxel.")
        affine = np.asarray(affine, dtype=np.float64)
        spacing = np.linalg.norm(affine[:3, :3], axis=0)
        shape = np.asarray(mask.shape)
        # crop: last mask + shell + background margin
        reach = np.ceil((shell_mm + background_margin_mm) / spacing).astype(int)
        positive = np.argwhere(mask)
        lo = np.maximum(positive.min(axis=0) - reach, 0)
        hi = np.minimum(positive.max(axis=0) + 1 + reach, shape)
        crop = tuple(slice(l, h) for l, h in zip(lo, hi))
        # distances in mm (anisotropic voxels), computed on the whole volume so the
        # crop border does not distort them
        outside_mm = distance_transform_edt(~mask, sampling=spacing)[crop]
        inside_mm = distance_transform_edt(mask, sampling=spacing)[crop]
        mask_crop = mask[crop]
        core = mask_crop & (inside_mm > core_erosion_mm)
        if not core.any():
            core = mask_crop
        background = (~mask_crop) & (outside_mm > shell_mm)
        ranges = [np.arange(l, h) for l, h in zip(lo, hi)]
        ijk = np.stack(np.meshgrid(*ranges, indexing="ij"), axis=-1).reshape(-1, 3).astype(np.float64)
        center = affine[:3, :3] @ ((shape.astype(np.float64) - 1.0) / 2.0) + affine[:3, 3]
        xyz = (ijk @ affine[:3, :3].T + affine[:3, 3] - center) / 100.0
        core, background = core.reshape(-1), background.reshape(-1)
        self.xyz = torch.from_numpy(xyz.astype(np.float32)).to(device)
        self.positive = torch.from_numpy(np.flatnonzero(core)).to(device)
        self.negative = torch.from_numpy(np.flatnonzero(background)).to(device)
        self.times = [float(t) for t in pseudo_times]
        self.voxel_counts = {
            "core": int(core.sum()), "background": int(background.sum()),
            "unlabeled": int(len(core) - core.sum() - background.sum()),
        }

    def loss(self, model, patient_idx, negatives, bce_weight):
        """Masked loss at one random pseudo timepoint: all core voxels and
        ``negatives`` importance-weighted background voxels; the shell has no loss."""
        time = random.choice(self.times)
        negative = self.negative
        if len(negative) > negatives:
            drawn = negative[torch.randperm(len(negative), device=negative.device)[:negatives]]
            negative_weight = len(negative) / negatives
        else:
            drawn, negative_weight = negative, 1.0
        index = torch.cat([self.positive, drawn])
        coords = torch.cat(
            [self.xyz[index], torch.full((len(index), 1), time, device=index.device)], dim=1
        ).unsqueeze(0)
        labels = torch.cat([
            torch.ones(len(self.positive), device=index.device),
            torch.zeros(len(drawn), device=index.device),
        ]).unsqueeze(0)
        weights = torch.cat([
            torch.ones(len(self.positive), device=index.device),
            torch.full((len(drawn),), float(negative_weight), device=index.device),
        ]).unsqueeze(0)
        bce, dice = weighted_bce_dice(model(coords, patient_idx), labels, weights)
        return bce_weight * bce + dice


def fit_embedding(loaded, case, idx, basis_row_indices, dense, prior, pseudo_weight, args, device):
    """validation_arena._fit_embedding (continuous model, improved "main" fit) plus
    ``pseudo_weight`` x the future-prior loss in every step. Returns the embedding."""
    model = loaded.model
    embedding_layer = va._embedding_module(model)
    original_training_mode = model.training
    model.train()  # fitted in train mode, as in the arena
    original_requires_grad = {p: p.requires_grad for p in model.parameters()}
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    basis = embedding_layer.weight.detach()[basis_row_indices.to(device)].clone()
    coefficients = torch.nn.Parameter(uniform_coefficients(basis.shape[0], device))
    criterion = Loss_BCE_Dice()
    patient_idx = torch.full((1,), idx, dtype=torch.long, device=device)

    def pseudo_term(phase_is_dense):
        if pseudo_weight <= 0 or (args.pseudo_phases == "direct" and not phase_is_dense):
            return 0.0
        return pseudo_weight * prior.loss(model, patient_idx, args.dense_negatives, args.dense_bce_weight)

    def train_phase(name, length, parameter, optimizer, project):
        if length == 0:
            return

        def hook(_module, _inputs, output):
            vector = coefficients @ basis if project else parameter
            return vector.unsqueeze(0).expand_as(output)

        handle = embedding_layer.register_forward_hook(hook)
        use_dense = not project
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, patience=args.scheduler_patience if use_dense else 25
        )
        best_dice, best_state, last_dice = -1.0, None, None
        try:
            for _ in tqdm(range(length), desc=f"  {name} (w={pseudo_weight:g})", unit=" epochs", leave=False):
                if use_dense:
                    losses, intersection, predicted_sum, target_sum = [], 0.0, 0.0, 0.0
                    for scan_index in random.sample(range(len(dense.scans)), len(dense.scans)):
                        coords, labels, weights = dense.step_batch(dense.scans[scan_index], args.dense_negatives)
                        optimizer.zero_grad()
                        logits = model(coords, patient_idx)
                        bce, dice = weighted_bce_dice(logits, labels, weights)
                        loss = args.dense_bce_weight * bce + dice + pseudo_term(True)
                        loss.backward()
                        optimizer.step()
                        losses.append(loss.item())
                        with torch.no_grad():  # best epoch by the Dice on the REAL support crops
                            hard = (logits >= 0).reshape(labels.shape)
                            positive = labels >= 0.5
                            intersection += float((weights * (hard & positive)).sum())
                            predicted_sum += float((weights * hard).sum())
                            target_sum += float((weights * positive).sum())
                    scheduler.step(float(np.mean(losses)))
                    last_dice = (2.0 * intersection + 1e-6) / (predicted_sum + target_sum + 1e-6)
                    if last_dice > best_dice:
                        best_dice, best_state = last_dice, parameter.detach().clone()
                else:
                    samples = va._prepare_continuous_support(loaded, case, args.embedding_samples_per_epoch)
                    shuffled = random.sample(samples, len(samples))
                    for start in range(0, len(shuffled), args.embedding_batch_size):
                        batch = shuffled[start:start + args.embedding_batch_size]
                        coords = torch.stack([item[0] for item in batch]).to(device)
                        labels = torch.stack([item[1] for item in batch]).to(device)
                        optimizer.zero_grad()
                        predictions = model(coords, patient_idx.expand(len(batch)))
                        loss = criterion(predictions, labels) + pseudo_term(False)
                        loss.backward()
                        optimizer.step()
                        scheduler.step(loss.item())
                        if project:
                            with torch.no_grad():
                                coefficients.copy_(va._project_onto_simplex(coefficients))
                if learning_rate_exhausted(optimizer, args.embedding_min_lr):
                    break
            if best_state is not None and best_dice > last_dice:
                with torch.no_grad():
                    parameter.copy_(best_state)
        finally:
            handle.remove()

    try:
        phase_epochs = min(args.embedding_combination_epochs, args.embedding_epochs)
        train_phase(
            "linear_combination", phase_epochs, coefficients,
            optim.AdamW([coefficients], lr=args.embedding_lr, weight_decay=1e-6), project=True,
        )
        with torch.no_grad():
            fitted = coefficients @ basis
        direct = torch.nn.Parameter(fitted.detach().clone())
        train_phase(
            "direct_embedding", args.embedding_epochs - phase_epochs, direct,
            optim.AdamW([direct], lr=args.embedding_lr * 0.01, weight_decay=1e-6), project=False,
        )
        return direct.detach().clone()
    finally:
        for parameter, requires_grad in original_requires_grad.items():
            parameter.requires_grad_(requires_grad)
        model.train(original_training_mode)


def score(loaded, case, date, idx, embedding, threshold, args, device):
    """(predicted mask, target mask) of ``date`` on the arena grid."""
    scored = va.EvaluationCase(case.lesion_id, case.trajectory, case.split, date, None, case.history_dates, 1)
    return va._infer_continuous_model(
        loaded, va._load_target_volume(scored), idx, args.resolution, args.chunk_size, device,
        embedding_override=embedding, threshold=threshold,
    )


def dice(a, b):
    return float(2.0 * (a & b).sum() / max(int(a.sum()) + int(b.sum()), 1))


def main() -> None:
    args = _parse_args()
    if any(weight < 0 for weight in args.pseudo_weights):
        raise SystemExit("--pseudo-weights must be >= 0.")
    if args.pseudo_count < 1:
        raise SystemExit("--pseudo-count must be >= 1.")
    device = torch.device(args.device)
    mlflow.set_tracking_uri(args.tracking_uri)
    loaded = va._load_model(MlflowClient(args.tracking_uri), "node", args.node_run_id, None, device)
    model = loaded.model
    with open(DatasetPaths().patient_to_idx(), encoding="utf-8") as file:
        patient_to_idx = json.load(file)
    training_ids = training_lesion_ids(
        int(va._literal_param(loaded.params, "lesion_trajectories_with_more_than_n_scans", 6)),
        bool(va._literal_param(loaded.params, "use_only_growing_lesions", True)),
    )
    lesions = load_lesion_list(args.lesion_list)
    if args.max_lesions is not None:
        lesions = lesions[: args.max_lesions]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    voxel_ml = (200.0 / (args.resolution - 1)) ** 3 / 1000.0  # grid spans +-100 mm
    rows = []

    for number, (lesion_id, trajectory) in enumerate(lesions, 1):
        dates = lesion_dates(trajectory)
        skipped = 2 if args.long_horizon else 1  # held-out scans, only the last one is scored
        if len(dates) < skipped + 2:
            print(f"Skipping {lesion_id}: {len(dates)} scans.")
            continue
        support, target_date = dates[:-skipped], dates[-1]
        idx = lesion_index(trajectory, patient_to_idx, va._embedding_module(model).num_embeddings)
        if trajectory.patient_id in patient_to_idx and global_lesion_id(trajectory, patient_to_idx) in training_ids:
            raise ValueError(f"{lesion_id} is a training lesion of {args.node_run_id}.")
        case = va.EvaluationCase(lesion_id, trajectory, "extrapolation", target_date, None, tuple(support), 1)
        times = {date: float(trajectory.load_labels_for_inr(selected_date=date, absolute_day_number=True)[1])
                 for date in (support[-1], target_date)}
        t_last, t_target = times[support[-1]], times[target_date]
        pseudo_times = [t_last + (t_target - t_last) * k / args.pseudo_count for k in range(1, args.pseudo_count + 1)]
        prior = FuturePrior(trajectory, support[-1], pseudo_times, args.shell_mm, args.core_erosion_mm,
                            args.background_margin_mm, device)
        dense = DenseSupport(trajectory, support, args.dense_margin_mm, device)
        basis = basis_rows(model, va._embedding_module(model), training_ids, exclude_id=idx)
        print(f"\n[{number}/{len(lesions)}] {lesion_id}: fit {len(support)} scans, predict {target_date} "
              f"(+{t_target - t_last:g} d); pseudo days {[round(t) for t in pseudo_times]}, "
              f"voxels {prior.voxel_counts}")

        region_prior = model.region_prior
        saved_box = region_prior.get_box(idx) if region_prior is not None else None
        try:
            if region_prior is not None:
                box = support_box(trajectory, support)
                if box is not None:
                    region_prior.set_box(idx, box)
            reference = {}
            for weight in args.pseudo_weights:
                va._seed_embedding_fit(args.seed)  # same start for every weight
                embedding = fit_embedding(loaded, case, idx, basis, dense, prior, weight, args, device)
                threshold, support_dice, _ = calibrate_threshold(model, idx, embedding, dense, args.chunk_size, device)
                predicted, target = score(loaded, case, target_date, idx, embedding, threshold, args, device)
                predicted_last, observed_last = score(loaded, case, support[-1], idx, embedding, threshold, args, device)
                if not reference:  # observed masks do not depend on the weight
                    reference = {"copy_last_dice": dice(observed_last, target)}
                volumes = {
                    "V_last_observed": observed_last.sum() * voxel_ml, "V_target_observed": target.sum() * voxel_ml,
                    "V_last_predicted": predicted_last.sum() * voxel_ml, "V_target_predicted": predicted.sum() * voxel_ml,
                }
                true_ratio = volumes["V_target_observed"] / max(volumes["V_last_observed"], 1e-9)
                predicted_ratio = volumes["V_target_predicted"] / max(volumes["V_last_predicted"], 1e-9)
                row = {
                    "lesion_id": lesion_id, "pseudo_weight": weight, "target_date": target_date,
                    "horizon_days": t_target - t_last, "threshold": threshold,
                    "support_dice": support_dice, "last_fitted_dice": dice(predicted_last, observed_last),
                    "target_dice": dice(predicted, target), **reference,
                    **{k: round(float(v), 4) for k, v in volumes.items()},
                    "true_growth_ratio": true_ratio, "predicted_growth_ratio": predicted_ratio,
                }
                rows.append(row)
                print(f"  w={weight:g}: target Dice {row['target_dice']:.3f} (copy last {row['copy_last_dice']:.3f}), "
                      f"support Dice {support_dice:.3f} at thr {threshold:g}, volume last "
                      f"{volumes['V_last_predicted']:.2f}/{volumes['V_last_observed']:.2f} ml, target "
                      f"{volumes['V_target_predicted']:.2f}/{volumes['V_target_observed']:.2f} ml "
                      f"(growth x{predicted_ratio:.2f} vs x{true_ratio:.2f})")
        finally:
            if region_prior is not None:
                region_prior.set_box(idx, saved_box)
        del dense, prior
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _write(args.output_dir / "results.csv", rows)  # after every lesion: partial results survive

    summary = []
    for weight in args.pseudo_weights:
        subset = [row for row in rows if row["pseudo_weight"] == weight]
        if not subset:
            continue
        log_ratio = [np.log(max(r["predicted_growth_ratio"], 1e-6) / r["true_growth_ratio"]) for r in subset]
        summary.append({
            "pseudo_weight": weight, "lesions": len(subset),
            "target_dice": np.mean([r["target_dice"] for r in subset]),
            "copy_last_dice": np.mean([r["copy_last_dice"] for r in subset]),
            "support_dice": np.mean([r["support_dice"] for r in subset]),
            "last_fitted_dice": np.mean([r["last_fitted_dice"] for r in subset]),
            "median_predicted_over_true_growth": float(np.exp(np.median(log_ratio))),
            "growth_underestimated": int(sum(value < 0 for value in log_ratio)),
            "predicted_shrinking": int(sum(r["predicted_growth_ratio"] < 1.0 for r in subset)),
            "beats_copy_last": int(sum(r["target_dice"] > r["copy_last_dice"] for r in subset)),
        })
    _write(args.output_dir / "summary.csv", summary)
    print("\nSummary (mean over lesions):")
    for entry in summary:
        print("  " + ", ".join(f"{k} {v:.3f}" if isinstance(v, float) else f"{k} {v}" for k, v in entry.items()))
    print(f"Results: {args.output_dir}")


def _write(path, rows):
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
