"""Fit the Neural ODE embedding of one new lesion and plot prediction vs label.

Runs one case of node_embedding_convergence.py (which writes the same
figure for each of its cases, see utils/embedding_fit_plot.py) (same basis, region-prior box,
seed and two-phase optimizer, so the fitted embedding is the same up to GPU
nondeterminism) and then predicts every scan of the lesion, also the scans
outside the growth phase that were not fitted, on the scan's own 1 mm voxel
grid in a crop around the lesion.

Figure: label and prediction volume over time, then one row per scan with
the maximum projection along each axis. Grey = predicted and labelled, blue =
label only (missed), orange = prediction only (false positive). The dashed
rectangle is the region-prior box (the model is pushed to 0 beyond it + its
margin). The arena's 500^3 grid Dice of the evaluated scans is in the title.

Without a region prior in the model no box is drawn.

Works for any PROTEAS lesion, also ones outside the 14 of the embedding test
(e.g. PROTEAS_P04b_2), and for the Yale test lesion.

    python experiments/13_further_dataset/plot_embedding_fit.py \
        --node-run-id b53a7a09df234854a86a982346abeff0 --lesion PROTEAS_P04b_2
"""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)  # data paths are relative to the repository root

import mlflow
import torch
from mlflow.tracking import MlflowClient

import node_embedding_convergence as nec
import validation_arena as va
from utils.embedding_fit_plot import plot_prediction_vs_label
from utils.lesion_trajectory import Lesion_Trajectory
from utils.new_lesion_fit import (
    EMBEDDING_MIN_LR,
    EMBEDDING_TASKS,
    PROTEAS_PREDICTIONS,
    basis_rows,
    lesion_dates,
    lesion_index,
    new_lesions,
    split_support_heldout,
    support_box,
    training_lesion_ids,
)
from utils.paths import DatasetPaths


def _parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--node-run-id", required=True)
    p.add_argument("--node-artifact")
    p.add_argument("--lesion", required=True, help="e.g. PROTEAS_P04b_2")
    p.add_argument("--task", choices=list(EMBEDDING_TASKS), default="trajectory")
    p.add_argument("--tracking-uri", default="http://127.0.0.1:5124")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--margin-mm", type=int, default=12, help="Crop margin around all label masks.")
    p.add_argument("--resolution", type=int, default=500, help="Arena grid for the reported Dice.")
    p.add_argument("--chunk-size", type=int, default=262144)
    # fit settings, defaults as in validation_arena.py / node_embedding_convergence.py
    p.add_argument("--embedding-epochs", type=int, default=100)
    p.add_argument("--embedding-combination-epochs", type=int, default=30)
    p.add_argument("--embedding-lr", type=float, default=1.0)
    p.add_argument("--embedding-min-lr", type=float, default=EMBEDDING_MIN_LR)
    p.add_argument("--embedding-batch-size", type=int, default=5)
    p.add_argument("--embedding-samples-per-epoch", type=int, default=20)
    p.add_argument("--embedding-seed", type=int, default=42)
    p.add_argument("--probe-every", type=int, default=10)
    p.add_argument("--output-dir", type=Path, default=Path("outputs/embedding_fit_plots"))
    return p.parse_args()


def _trajectory(lesion_id):
    if lesion_id.startswith("PROTEAS_"):
        patient, label = lesion_id.rsplit("_", 1)
        path = PROTEAS_PREDICTIONS / patient / f"lesion_trajectories_{label}.npz"
        if not path.is_file():
            raise FileNotFoundError(path)
        return Lesion_Trajectory(load_from_trajectory_path=str(path))
    for name, trajectory in new_lesions(include_proteas=False):
        if name == lesion_id:
            return trajectory
    raise ValueError(f"Unknown lesion {lesion_id}")


def main():
    args = _parse_args()
    device = torch.device(args.device)
    mlflow.set_tracking_uri(args.tracking_uri)
    loaded = va._load_model(MlflowClient(tracking_uri=args.tracking_uri), "node",
                            args.node_run_id, args.node_artifact, device)
    model = loaded.model
    with open(DatasetPaths().patient_to_idx(), encoding="utf-8") as f:
        patient_to_idx = json.load(f)
    training_ids = training_lesion_ids(
        int(va._literal_param(loaded.params, "lesion_trajectories_with_more_than_n_scans", 6)),
        bool(va._literal_param(loaded.params, "use_only_growing_lesions", True)),
    )

    trajectory = _trajectory(args.lesion)
    growth = lesion_dates(trajectory)
    heldout = EMBEDDING_TASKS[args.task]
    if len(growth) < heldout + 2:
        raise ValueError(f"{args.lesion}: {len(growth)} growth scan(s), too few for {args.task}")
    support, evaluation = (list(growth), list(growth)) if heldout == 0 else split_support_heldout(growth, heldout)
    idx = lesion_index(trajectory, patient_to_idx, va._embedding_module(model).num_embeddings)
    if trajectory.patient_id in patient_to_idx and idx in training_ids:
        raise ValueError(f"{args.lesion} is a training lesion of {args.node_run_id}.")
    info = {"lesion_id": args.lesion, "trajectory": trajectory, "split": args.task,
            "support": support, "heldout_dates": list(evaluation)}
    cases_by_date = {d: va._embedding_case(info, d) for d in evaluation}
    basis = basis_rows(model, va._embedding_module(model), training_ids, exclude_id=idx)
    all_dates = [str(d) for d in trajectory.dates]
    print(f"{args.task} {args.lesion}: scans {all_dates}\n  growth {growth}, fit on {support}, "
          f"score {evaluation}; basis of {len(basis)} rows")

    region_prior = getattr(model, "region_prior", None)
    saved_box = region_prior.get_box(idx) if region_prior is not None else None
    box = None
    try:
        if region_prior is not None:
            box = support_box(trajectory, support)
            if box is not None:
                region_prior.set_box(idx, box)
        probe_scorer = nec._GridScorer(loaded, 120, 24, 1, args.chunk_size, device, False)
        va._seed_embedding_fit(args.embedding_seed)
        embedding, history, probes = nec._fit_with_logging(
            loaded, va._embedding_case(info, evaluation[-1]), idx, basis,
            lambda v: probe_scorer(cases_by_date, idx, v), args, device,
        )
        verdict = nec._convergence_verdict(history, probes)
        final = nec._GridScorer(loaded, args.resolution, 50, 1, args.chunk_size, device, False)(
            cases_by_date, idx, embedding)
        print(f"  loss {verdict['loss_first_epochs']:.4f} -> {verdict['loss_last_epochs']:.4f}, "
              f"probe Dice {verdict['probe_dice_start']:.3f} -> {verdict['probe_dice_end']:.3f}, "
              f"{len(history)} epochs")
        print("  Dice @%d^3: %s" % (args.resolution, ", ".join(f"{d} {s:.3f}" for d, s in final.items())))

        fitted = list(support)
        out = args.output_dir / args.node_run_id / f"{args.task}_{args.lesion}.png"
        arena = ", ".join(f"{d}: {s:.2f}" for d, s in final.items())
        rows = plot_prediction_vs_label(
            out, f"NODE {args.task} {args.lesion} (run {args.node_run_id[:8]})\n"
                 f"Dice on the arena {args.resolution}³ grid: {arena}",
            model, idx, embedding, trajectory, fitted, box, args.chunk_size, device, args.margin_mm,
            scored_dates=list(final),
        )
        for r in rows:
            print(f"  {r['date']} (t={r['time']:+.0f} d){' fitted' if r['date'] in fitted else '       '}: "
                  f"label {r['label_ml']:.3f} ml, prediction {r['pred_ml']:.3f} ml, "
                  f"Dice (crop, 1 mm) {r['dice']:.3f}, max p {r['max_prob']:.2f}")
        print(f"Figure: {out}")
    finally:
        if region_prior is not None:
            region_prior.set_box(idx, saved_box)
        model.train()


if __name__ == "__main__":
    main()
