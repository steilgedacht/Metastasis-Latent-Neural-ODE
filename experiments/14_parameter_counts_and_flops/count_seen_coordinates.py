"""Training samples and query coordinates seen, computed from logged MLflow params.

The INR, Neural ODE and Point-LSTM runs predate utils/compute_tracker.py, so
the counts are reconstructed:

  samples / epoch = dataset_size                        (INR, Neural ODE)
                  = floor(dataset_size / batch) * batch (Point-LSTM / -Mamba, drop_last)
  coords / sample = background_samples                  (DenseLesionDataset: every
                                                         item has exactly this many)
                  = dataset_params["query_points"]      (Point-LSTM / -Mamba)
  seen            = samples / epoch * epochs, summed over the warm-start chain

The number of batches is checked against the last logged training step.

A run that has not finished (e.g. the Point-Mamba) is counted up to now, from
the train_*_seen metrics that the compute tracker logs (or, without them, from
the last logged step); the planned totals for all epochs are reported as well.

Point-LSTM / -Mamba only: on top of the query coordinates, the encoder gets
history_points (1024) surface points for each of 1-5 history scans per sample.
Those are model inputs, not supervised coordinates, so they are not counted.

Usage:
    python experiments/14_parameter_counts_and_flops/count_seen_coordinates.py
"""

import argparse
import ast
import json
import math
from pathlib import Path

from mlflow.tracking import MlflowClient

DEFAULT_RUN_IDS = {
    "inr": "adea3d5301684f30aed0345694012672",
    "node": "8463b078768946888fcfd0cf724de3bc",
    "plstm": "0836f1856b284eb59ef2e1a125cb8fcb",
    "mamba": "9a02b8fd59c5455287c7b1c3d369d8d1",
}
FAMILY_NAMES = {
    "inr": "INR",
    "node": "Neural ODE",
    "plstm": "Point-LSTM",
    "mamba": "Point-Mamba",
}
DROP_LAST = {"inr": False, "node": False, "plstm": True, "mamba": True}
POINT_SEQUENCE_FAMILIES = {"plstm", "mamba"}


def run_counts(client: MlflowClient, family: str, run_id: str) -> dict:
    run = client.get_run(run_id)
    p = run.data.params
    size, batch, epochs = int(p["dataset_size"]), int(p["batchsize"]), int(p["epochs"])
    if family in POINT_SEQUENCE_FAMILIES:
        coords_per_sample = int(ast.literal_eval(p["dataset_params"])["query_points"])
    else:
        coords_per_sample = int(p["background_samples"])

    if DROP_LAST[family]:
        batches_per_epoch = size // batch
        samples_per_epoch = batches_per_epoch * batch
    else:
        batches_per_epoch = math.ceil(size / batch)
        samples_per_epoch = size

    planned_steps = batches_per_epoch * epochs
    planned_samples = samples_per_epoch * epochs
    history = client.get_metric_history(run_id, "training_loss")
    last_logged = max((m.step for m in history), default=None)
    finished = run.info.status == "FINISHED"

    if finished:
        log_interval = int(p.get("train_log_interval", 10))
        if last_logged is not None and not planned_steps - log_interval <= last_logged < planned_steps:
            print(
                f"  WARNING {run_id}: expected {planned_steps} steps, "
                f"last logged step {last_logged}"
            )
        steps, samples = planned_steps, planned_samples
    elif "train_samples_seen" in run.data.metrics:
        steps = int(run.data.metrics["train_steps_seen"])
        samples = int(run.data.metrics["train_samples_seen"])
    else:
        steps = (last_logged or 0) + 1
        samples = steps * batch

    return {
        "run_id": run_id,
        "run_name": run.info.run_name,
        "status": run.info.status,
        "epochs": epochs,
        "epochs_done": samples / samples_per_epoch,
        "batchsize": batch,
        "steps": steps,
        "samples_per_epoch": samples_per_epoch,
        "coords_per_sample": coords_per_sample,
        "samples_seen": samples,
        "coords_seen": samples * coords_per_sample,
        "planned_steps": planned_steps,
        "planned_samples_seen": planned_samples,
        "planned_coords_seen": planned_samples * coords_per_sample,
        "warm_start_run_id": p.get("warm_start_run_id"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for family, run_id in DEFAULT_RUN_IDS.items():
        parser.add_argument(f"--{family}-run-id", default=run_id)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5124")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "seen_coordinates.json",
    )
    args = parser.parse_args()
    client = MlflowClient(tracking_uri=args.tracking_uri)

    results = {}
    for family in DEFAULT_RUN_IDS:
        run_id = getattr(args, f"{family}_run_id")
        if not run_id:
            continue
        chain = []
        while run_id:  # follow warm starts back to the run trained from scratch
            chain.append(run_counts(client, family, run_id))
            run_id = chain[-1]["warm_start_run_id"]
        results[family] = {
            key: sum(r[key] for r in chain)
            for key in (
                "steps", "samples_seen", "coords_seen",
                "planned_steps", "planned_samples_seen", "planned_coords_seen",
            )
        }
        results[family]["runs"] = chain

        print(f"\n=== {FAMILY_NAMES[family]} ===")
        for r in chain:
            print(
                f"  {r['run_id']} ({r['run_name']}): {r['epochs_done']:.1f} ep x "
                f"{r['samples_per_epoch']:,} samples x {r['coords_per_sample']:,} coords"
                f" = {r['coords_seen']:,}"
            )
            if r["status"] != "FINISHED":
                print(
                    f"    {r['status']}: {r['epochs_done']:.1f} of {r['epochs']} epochs;"
                    f" planned total {r['planned_coords_seen']:,} coords"
                )

    print("\n=== Summary (whole warm-start chain) ===")
    print(f"  {'model':<12} {'runs':>4} {'steps':>9} {'samples seen':>14} {'coords seen':>16}")
    for family, r in results.items():
        print(
            f"  {FAMILY_NAMES[family]:<12} {len(r['runs']):>4} {r['steps']:>9,}"
            f" {r['samples_seen']:>14,} {r['coords_seen']:>16,}"
        )

    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
