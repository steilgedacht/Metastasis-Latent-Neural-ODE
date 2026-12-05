"""Fit a trained Neural ODE to NEW lesions by learning only their embedding.

Protocol (honest new-patient test, shared with validation_arena.py through
utils/new_lesion_fit.py):
    * Lesions: YG_69FMUN9PHHKE_2 (never trained, MRI_Dataloader skips it) plus
      the PROTEAS lesions (experiments/13_further_dataset/prepare_proteas.py),
      growth phase only.
    * Tasks (--tasks):
        trajectory    -> fit quality: fitted on all scans, scored on the same
                         scans (embedding_trajectory)
        extrapolation -> all scans but the last are fitted, the last one is
                         predicted (embedding_extrapolation)
      Only the support scans are used for fitting.
    * The embedding is fitted in two phases (as before): a convex combination
      of the TRAINED embeddings (238 rows; the table has ~133k rows, the rest
      were never trained), then a direct fine-tune of that vector.
    * The region prior gets a box from the support scans only.
    * Evaluation: held-out (and support) scans on the same coarse-to-fine
      uniform grid as the training validation / validation_arena.py.

The protocol lives in utils/new_lesion_fit.py and is shared with the
embedding test of validation_arena.py.

Results go to one MLflow run (experiment "Lesion_Embedding"): the mean Dice
per task as metrics and a per-case CSV as artifact; nothing is written locally.

Usage:
    python new_patient_fit.py --run-id 315faa8e61c74cceaced1bc78e9497a0
    python new_patient_fit.py --tasks extrapolation --lesion PROTEAS_P28_1 --plot
"""
import argparse
import copy
import csv
import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils import model_neural_ode_translation, model_neural_ode
from utils.dataloader import LesionDataset, Plotting_LesionDataset
from utils.grid_validation import evaluator_from_config
from utils.loss_bce_dice import Loss_BCE_Dice
from utils.new_lesion_fit import (
    EMBEDDING_MIN_LR, EMBEDDING_TASKS, PROTOCOL, learning_rate_exhausted, basis_rows, lesion_index, new_lesions, support_box,
    task_cases, training_lesion_ids, uniform_coefficients,
)
from utils.train_plotting import plot_contanct_sheet, plot_lesion_time_evolution

DEFAULT_RUN_ID = "315faa8e61c74cceaced1bc78e9497a0"  # ODE + fixes, round 2 (6 GB)


def load_config(config_path: str):
    config_file = Path(config_path)
    spec = importlib.util.spec_from_file_location(config_file.stem, config_file)
    config_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(config_module)
    return config_module.Config()


def add_base_configurations(config):
    with open("configs/base_config.json", "r") as f:
        base_config = json.load(f)
    for key, value in base_config.items():
        if not hasattr(config, key):
            setattr(config, key, value)
    return config


def load_mlflow_model(model_uri: str, device):
    validation_modules = {
        "utils.model_neural_ode": model_neural_ode,
        "utils.model_neural_ode_translation": model_neural_ode_translation,
    }
    original_modules = {name: sys.modules.get(name) for name in validation_modules}
    sys.modules.update(validation_modules)
    try:
        return mlflow.pytorch.load_model(model_uri, map_location=device)
    finally:
        for name, module in original_modules.items():
            if module is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


def _project_onto_simplex(values):
    """Project values onto the non-negative vectors whose entries sum to one."""
    sorted_values, _ = torch.sort(values, descending=True)
    cumulative = torch.cumsum(sorted_values, dim=0)
    indices = torch.arange(1, values.numel() + 1, device=values.device, dtype=values.dtype)
    active = sorted_values - (cumulative - 1) / indices > 0
    last_active = torch.nonzero(active, as_tuple=False)[-1, 0]
    threshold = (cumulative[last_active] - 1) / (last_active + 1)
    return torch.clamp(values - threshold, min=0)


# ---------------------------------------------------------------------------
# Embedding fit
# ---------------------------------------------------------------------------
def fit_embedding(model, train_loader, basis_embeddings, lesion_idx, epochs, combination_epochs, lr, device,
                  log_steps=True, min_lr=EMBEDDING_MIN_LR):
    """Two-phase embedding fit; returns the fitted vector. Model weights stay frozen."""
    if epochs < 0 or combination_epochs < 0:
        raise ValueError("epochs and combination_epochs must be non-negative")
    combination_phase_epochs = min(combination_epochs, epochs)
    direct_phase_epochs = epochs - combination_phase_epochs
    for parameter in model.parameters():
        parameter.requires_grad_(False)

    # Start at the mean of the trained embeddings (uniform combination).
    coefficients = torch.nn.Parameter(uniform_coefficients(basis_embeddings.shape[0], device))
    criterion = Loss_BCE_Dice()
    global_step = 0

    def train_phase(phase_name, phase_epochs, optimizer, embedding_for_batch, project_coefficients=False):
        nonlocal global_step
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=25)
        hook = model.patient_embedding.register_forward_hook(
            lambda _module, _inputs, output: embedding_for_batch(output)
        )
        try:
            for phase_epoch in range(phase_epochs):
                total_loss = 0.0
                model.train()  # same mode as in training (region prior off if trained so)
                for coords, labels, _ in tqdm(
                    train_loader, desc=f"{phase_name} epoch {phase_epoch + 1}/{phase_epochs}", leave=False
                ):
                    if coords.shape[1] == 0:
                        continue
                    coords = coords.to(device)
                    labels = labels.to(device).unsqueeze(-1)
                    patient_idx = torch.full((coords.shape[0],), lesion_idx, dtype=torch.long, device=device)

                    optimizer.zero_grad()
                    loss = criterion(model(coords, patient_idx), labels)
                    loss.backward()
                    optimizer.step()
                    if project_coefficients:
                        with torch.no_grad():
                            coefficients.copy_(_project_onto_simplex(coefficients))
                    scheduler.step(metrics=loss.item())
                    total_loss += loss.item()
                    if log_steps:
                        mlflow.log_metrics({
                            "training_loss": loss.item(),
                            "training_loss_bce": criterion.loss_bce.item(),
                            "training_loss_dice": criterion.loss_dice.item(),
                            f"{phase_name}_training_loss": loss.item(),
                            "learning_rate": optimizer.param_groups[0]["lr"],
                        }, step=global_step)
                    global_step += 1
                model.eval()
                if (phase_epoch + 1) % 10 == 0:
                    print(f"{phase_name} epoch {phase_epoch + 1}/{phase_epochs}, "
                          f"loss {total_loss / max(len(train_loader), 1):.4f}")
                if learning_rate_exhausted(optimizer, min_lr):
                    print(f"{phase_name}: lr below {min_lr:.0e}, stopped after epoch {phase_epoch + 1}")
                    break
        finally:
            hook.remove()

    train_phase(
        "linear_combination", combination_phase_epochs,
        optim.AdamW([coefficients], lr=lr, weight_decay=1e-6),
        lambda output: (coefficients @ basis_embeddings).unsqueeze(0).expand_as(output),
        project_coefficients=True,
    )
    with torch.no_grad():
        fitted = coefficients @ basis_embeddings
    mlflow.log_metrics({
        "coefficient_max": coefficients.max().item(),
        "coefficient_effective_count": (1.0 / (coefficients ** 2).sum()).item(),
    })

    direct_embedding = torch.nn.Parameter(fitted.detach().clone())
    train_phase(
        "direct_embedding", direct_phase_epochs,
        optim.AdamW([direct_embedding], lr=lr * 0.01, weight_decay=1e-6),
        lambda output: direct_embedding.unsqueeze(0).expand_as(output),
    )
    return direct_embedding.detach().clone()


# ---------------------------------------------------------------------------
# Evaluation on the validation grid
# ---------------------------------------------------------------------------
def evaluate(model, evaluator, trj, dates, lesion_idx):
    rows = []
    for date in dates:
        result = evaluator.evaluate(model, trj, date, lesion_idx)
        rows.append(dict(
            date=date,
            dice=result.dice_score,
            volume_error_cm3=evaluator.wrongly_predicted_volume_cm3(result),
            target_cm3=result.target_count * evaluator.grid_point_volume_cm3,
            predicted_cm3=result.predicted_count * evaluator.grid_point_volume_cm3,
        ))
    return rows


def fit_and_evaluate(model, config, args, device, training_ids, split, lesion_id, trj,
                     support_dates, heldout_dates, log_steps):
    """Fit one new lesion on its support scans, score its held-out (and support) scans."""
    lesion_idx = lesion_index(trj)
    if trj.patient_id.startswith("YG_") and lesion_idx in training_ids and not args.allow_training_lesion:
        raise SystemExit(f"{lesion_id} is a training lesion; use an unseen lesion "
                         "(or --allow-training-lesion).")
    if lesion_idx >= model.patient_embedding.num_embeddings:
        raise SystemExit(f"Embedding id {lesion_idx} is outside the model's table.")
    # Support-only copy: same first date (same time origin), later scans hidden.
    support_trj = copy.copy(trj)
    support_trj.allowed_dates = list(support_dates)

    rows = basis_rows(model, model.patient_embedding, training_ids, exclude_id=lesion_idx)
    basis = model.patient_embedding.weight.detach()[rows.to(device)].clone()
    prior = getattr(model, "region_prior", None)
    saved_box = prior.get_box(lesion_idx) if prior is not None else None
    if prior is not None:
        box = support_box(trj, support_dates)
        if box is not None:
            prior.set_box(lesion_idx, box)

    train_dataset = LesionDataset(
        [support_trj] * args.samples_per_epoch,
        device="cpu",
        dialation_iterations=config.dialation_iterations,
        background_samples=config.background_samples,
        oversample_positive_samples=getattr(config, "oversample_positive_samples", True),
    )
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=4)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    embedding = fit_embedding(model, train_loader, basis, lesion_idx, args.epochs,
                              args.combination_epochs, args.lr, device, log_steps=log_steps,
                              min_lr=args.min_lr)
    saved_row = model.patient_embedding.weight[lesion_idx].detach().clone()
    with torch.no_grad():
        model.patient_embedding.weight[lesion_idx].copy_(embedding)
    model.eval()
    evaluator = evaluator_from_config(config)
    with torch.no_grad():
        heldout = evaluate(model, evaluator, trj, heldout_dates, lesion_idx)
        # fit quality (trajectory task): the evaluated scans are the support scans
        support = [] if list(heldout_dates) == list(support_dates) else evaluate(
            model, evaluator, trj, support_dates, lesion_idx
        )

    if args.plot:
        # Plotting_LesionDataset keeps only its plotting list, so set the lesion
        # afterwards; __getitem__ overwrites embedding_id, so set it after that.
        plotting = Plotting_LesionDataset([trj], device="cpu")
        plotting.trajectories = [trj]
        plot_trj = plotting[0]
        plot_trj.embedding_id = np.int64(lesion_idx)
        with torch.no_grad():
            plot_contanct_sheet(model, args.epochs, plot_trj, config, final_side_length=True)
            plot_lesion_time_evolution(model, args.epochs, plot_trj, config, final_side_length=True)

    with torch.no_grad():  # leave the shared row / box as they were for the next lesion
        model.patient_embedding.weight[lesion_idx].copy_(saved_row)
    if prior is not None:
        prior.set_box(lesion_idx, saved_box)

    out = []
    for kind, results in (("evaluated", heldout), ("support", support)):
        for r in results:
            out.append({"task": split, "lesion": lesion_id, "kind": kind, **r,
                        "support_scans": len(support_dates)})
    return out


def main():
    parser = argparse.ArgumentParser(description="Fit a trained NODE to unseen lesions (embedding only).")
    parser.add_argument("--config", default="configs/06_neural_ode/config_fixes_round2.py")
    parser.add_argument("--run-id", default=DEFAULT_RUN_ID, help="MLflow run of the trained NODE")
    parser.add_argument("--tasks", nargs="+", choices=tuple(EMBEDDING_TASKS), default=list(EMBEDDING_TASKS),
                        help="trajectory: last 2 scans held out; extrapolation: last scan held out (default: both)")
    parser.add_argument("--lesion", action="append",
                        help="only these lesions (<patient_id>_<label_id>, repeatable); default: all new lesions")
    parser.add_argument("--yale-only", action="store_true", help="only YG_69FMUN9PHHKE_2, no PROTEAS lesions")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--combination-epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=1.0)
    parser.add_argument("--min-lr", type=float, default=EMBEDDING_MIN_LR,
                        help="each fit phase stops once its lr is below this (0 = run all epochs)")
    parser.add_argument("--batch-size", type=int, default=5)
    parser.add_argument("--samples-per-epoch", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true", help="contact sheet + time evolution per case (slow)")
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5124")
    parser.add_argument("--allow-training-lesion", action="store_true",
                        help="permit a lesion from the training set (not a new-patient test)")
    args = parser.parse_args()

    config = add_base_configurations(load_config(args.config))
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config.device = device
    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("Lesion_Embedding")

    lesions = new_lesions(include_proteas=not args.yale_only)
    if args.lesion:
        lesions = [(name, trj) for name, trj in lesions if name in set(args.lesion)]
        missing = set(args.lesion) - {name for name, _ in lesions}
        if missing:
            raise SystemExit(f"Unknown lesion(s): {sorted(missing)}")
    cases = task_cases(lesions, {split: EMBEDDING_TASKS[split] for split in args.tasks})
    if not cases:
        raise SystemExit("No (task, lesion) case has enough scans.")
    print(f"{len(cases)} case(s): " + ", ".join(f"{t}={sum(c[0] == t for c in cases)}" for t in args.tasks))

    training_ids = training_lesion_ids(
        config.lesion_trajectories_with_more_than_n_scans, config.use_only_growing_lesions
    )
    model = load_mlflow_model(f"runs:/{args.run_id}/lesion_ode_model", device).to(device)

    with mlflow.start_run(run_name="embedding learning", tags={"type": "new_patient_fit"}):
        mlflow.log_params({
            "model_run_id": args.run_id, "protocol": PROTOCOL, "tasks": ",".join(args.tasks),
            "cases": len(cases), "lesions": len({c[2] for c in cases}), "epochs": args.epochs,
            "combination_epochs": args.combination_epochs, "lr": args.lr, "min_lr": args.min_lr,
            "batch_size": args.batch_size, "samples_per_epoch": args.samples_per_epoch, "seed": args.seed,
        })
        results = []
        for number, (split, heldout, lesion_id, trj, support_dates, heldout_dates) in enumerate(cases, 1):
            case_rows = fit_and_evaluate(model, config, args, device, training_ids, split, lesion_id, trj,
                                         support_dates, heldout_dates, log_steps=len(cases) == 1)
            results.extend(case_rows)
            held = [r["dice"] for r in case_rows if r["kind"] == "evaluated"]
            print(f"[{number}/{len(cases)}] {split:13s} {lesion_id:22s} fitted on {len(support_dates)} scans, "
                  f"Dice on {len(heldout_dates)} evaluated scan(s): {', '.join(f'{d:.3f}' for d in held)}")

        metrics = {}
        for split in args.tasks:
            held = [r for r in results if r["task"] == split and r["kind"] == "evaluated"]
            sup = [r for r in results if r["task"] == split and r["kind"] == "support"] or held
            if not held:
                continue
            # mean over lesions (each lesion's held-out scans averaged first)
            per_lesion = {}
            for r in held:
                per_lesion.setdefault(r["lesion"], []).append(r["dice"])
            metrics[f"new_patient_embedding_{split}_dice_score"] = float(np.mean([np.mean(v) for v in per_lesion.values()]))
            metrics[f"new_patient_embedding_{split}_wrongly_predicted_volume_cm3"] = float(np.mean([r["volume_error_cm3"] for r in held]))
            metrics[f"new_patient_embedding_{split}_support_dice_score"] = float(np.mean([r["dice"] for r in sup]))
            metrics[f"new_patient_embedding_{split}_lesions"] = len(per_lesion)
        mlflow.log_metrics(metrics)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "new_patient_fit_results.csv"
            with path.open("w", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=list(results[0]))
                writer.writeheader()
                writer.writerows(results)
            mlflow.log_artifact(str(path))
        print({k: round(v, 3) for k, v in metrics.items()})


if __name__ == "__main__":
    main()
