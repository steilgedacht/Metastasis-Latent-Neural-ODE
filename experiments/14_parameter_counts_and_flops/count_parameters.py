"""Count learnable parameters of the INR, Neural ODE, Point-LSTM and Point-Mamba models.

Models are loaded from MLflow exactly as in validation_arena.py. The Point-Mamba
is built from its logged model_params instead (validation_arena.py does not
know it, and a running run has no saved model yet); the parameter count does
not depend on the trained weights. For each model
the script prints the number of trainable parameters, where every per-lesion
embedding table (nn.Embedding) is counted only for the lesions actually trained
on (--num-lesions x embedding_dim), with a breakdown per top-level submodule.

Usage (from anywhere):
    python experiments/14_parameter_counts_and_flops/count_parameters.py \
        --inr-run-id adea3d5301684f30aed0345694012672 \
        --node-run-id 8463b078768946888fcfd0cf724de3bc \
        --plstm-run-id 0836f1856b284eb59ef2e1a125cb8fcb \
        --mamba-run-id 9a02b8fd59c5455287c7b1c3d369d8d1
"""

import argparse
import ast
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
os.chdir(PROJECT_ROOT)

import mlflow  # noqa: E402
import torch  # noqa: E402
from mlflow.tracking import MlflowClient  # noqa: E402

from validation_arena import _load_model  # noqa: E402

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


def count_parameters(model: torch.nn.Module, num_lesions: int) -> dict:
    """Trainable parameters with each nn.Embedding counted as num_lesions x dim.

    Some embedding tables are allocated larger than the number of training
    lesions (e.g. the Neural ODE indexes by a global id), so only the rows that
    can actually be used are counted.
    """
    embeddings = {
        id(module.weight): module
        for module in model.modules()
        if isinstance(module, torch.nn.Embedding)
    }
    per_submodule = {}
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if id(param) in embeddings:
            module = embeddings[id(param)]
            n = min(module.num_embeddings, num_lesions) * module.embedding_dim
        else:
            n = param.numel()
        top = name.split(".", 1)[0]
        per_submodule[top] = per_submodule.get(top, 0) + n
    return {
        "class": type(model).__name__,
        "num_lesions": num_lesions,
        "trainable_params": sum(per_submodule.values()),
        "per_submodule": per_submodule,
    }


def print_report(family: str, run_id: str, counts: dict) -> None:
    print(f"\n=== {FAMILY_NAMES[family]} ({counts['class']}) — run {run_id} ===")
    print(f"  trainable (effective embedding): {counts['trainable_params']:>12,}")
    for name, n in counts["per_submodule"].items():
        print(f"    {name:<30} {n:>12,}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for family, run_id in DEFAULT_RUN_IDS.items():
        parser.add_argument(f"--{family}-run-id", default=run_id)
        parser.add_argument(f"--{family}-artifact", default=None)
    parser.add_argument("--tracking-uri", default="http://127.0.0.1:5124")
    parser.add_argument(
        "--num-lesions",
        type=int,
        default=238,
        help="Number of training lesions; each embedding counts num_lesions x dim.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "parameter_counts.json",
        help="Where to write the counts as JSON.",
    )
    args = parser.parse_args()

    mlflow.set_tracking_uri(args.tracking_uri)
    client = MlflowClient(tracking_uri=args.tracking_uri)
    device = torch.device("cpu")

    results = {}
    for family in DEFAULT_RUN_IDS:
        run_id = getattr(args, f"{family}_run_id")
        if not run_id:
            continue
        if family == "mamba":
            from utils.model_point_mamba import PointMamba

            params = client.get_run(run_id).data.params
            model = PointMamba(**ast.literal_eval(params["model_params"]))
        else:
            model = _load_model(
                client, family, run_id, getattr(args, f"{family}_artifact"), device
            ).model
        counts = count_parameters(model, args.num_lesions)
        print_report(family, run_id, counts)
        results[family] = {"run_id": run_id, **counts}

    print("\n=== Summary (trainable parameters, effective embedding) ===")
    for family, r in results.items():
        print(f"  {FAMILY_NAMES[family]:<12} {r['trainable_params']:>12,}")

    args.output.write_text(json.dumps(results, indent=2))
    print(f"\nSaved to {args.output}")


if __name__ == "__main__":
    main()
