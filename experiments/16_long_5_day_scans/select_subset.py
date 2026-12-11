"""
Pick N lesions from yale_long_5_scan_trajectories.json by span and growth range.
Keeps the order of the source file (strongest growth first) and takes the first N.

Usage (from this folder or the repo root):
    python select_subset.py --span 100 1500 --growth 1 10 --n 15 --out yale_15_100_1500_days_growth_1_10.json
"""

import argparse
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "yale_long_5_scan_trajectories.json"

parser = argparse.ArgumentParser()
parser.add_argument("--span", type=float, nargs=2, required=True, metavar=("MIN", "MAX"), help="span in days")
parser.add_argument("--growth", type=float, nargs=2, required=True, metavar=("MIN", "MAX"), help="growth fold")
parser.add_argument("--n", type=int, required=True)
parser.add_argument("--out", type=str, required=True)
args = parser.parse_args()

data = json.loads(SOURCE.read_text(encoding="utf-8"))
matches = [
    r for r in data["lesions"]
    if args.span[0] <= r["span_days"] <= args.span[1] and args.growth[0] <= r["growth_fold"] <= args.growth[1]
]
chosen = matches[: args.n]

print(f"{len(matches)} lesions match; saving the first {len(chosen)}")
for r in chosen:
    print(r["rank_by_growth"], r["lesion_id"], r["span_days"], r["growth_fold"])

out = {
    "description": (f"{len(chosen)} lesions of the 146 set with span {args.span[0]:g}-{args.span[1]:g} days "
                    f"and growth {args.growth[0]:g}-{args.growth[1]:g}x ({len(matches)} match; first {len(chosen)} by growth rank)"),
    "selection": {"span_days": args.span, "growth_fold": args.growth, "n": args.n, "pick": "first N by rank_by_growth"},
    "lesions": chosen,
}
(HERE / args.out).write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print(f"Wrote {HERE / args.out}")
