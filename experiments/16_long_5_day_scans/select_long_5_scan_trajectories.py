"""
Growing Yale lesions with exactly 5 growth-phase scans, loaded as in train_ode.py.

Steps:
1. Load growing trajectories with a growth phase of >= 5 scans and of >= 6 scans
   (cache_lesion_trajectories_from_n_scans, only_growing=True).
2. The difference: lesions with exactly 5 growth-phase scans.
3. Order them by growth strength (growth-phase volume at the last scan divided by
   the volume at the first scan), and also record the span in days between the
   first and last scan.

YG_69FMUN9PHHKE_2 is skipped by the loader.

Run from the repository root:
    python experiments/16_long_5_day_scans/select_long_5_scan_trajectories.py
"""

import json
import math
import sys
from datetime import date
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from utils.mri_dataloader import MRI_Dataloader
from utils.new_lesion_fit import NEW_LESION, growth_volumes_ml, lesion_dates, lesion_name

N_SCANS = 5
OUT_PATH = Path(__file__).resolve().parent / "yale_long_5_scan_trajectories.json"


def main():
    dataloader = MRI_Dataloader()

    # 1. growing trajectories with growth phase >= 5 scans, and >= 6 scans
    dataloader.cache_lesion_trajectories_from_n_scans(n_scans=N_SCANS, only_growing=True)
    at_least_5 = list(dataloader.cache_lesion_trajectories or [])
    dataloader.cache_lesion_trajectories_from_n_scans(n_scans=N_SCANS + 1, only_growing=True)
    at_least_6 = {(trj.patient_id, trj.label_id) for trj in (dataloader.cache_lesion_trajectories or [])}

    # 2. the difference: exactly 5 growth-phase scans
    trajectories = [trj for trj in at_least_5 if (trj.patient_id, trj.label_id) not in at_least_6]
    print(f"Growth phase >= {N_SCANS}: {len(at_least_5)}, >= {N_SCANS + 1}: {len(at_least_6)}, "
          f"difference (exactly {N_SCANS} growth scans): {len(trajectories)}")

    # 3. measure growth strength and span
    rows = []
    for trj in trajectories:
        trj.extract_growth_phase(trj.sizes)  # sets trj.allowed_dates (growth phase)
        growth_dates = lesion_dates(trj)
        volumes = growth_volumes_ml(trj)
        all_dates = [str(d) for d in trj.dates]
        span_days = (date.fromisoformat(all_dates[-1]) - date.fromisoformat(all_dates[0])).days
        all_volumes = [1000.0 * math.exp(float(s)) for s in trj.sizes]
        rows.append({
            "lesion_id": lesion_name(trj),
            "growth_fold": volumes[-1] / volumes[0],
            "span_days": span_days,
            "scan_dates": all_dates,
            "scan_volumes_ml": [round(v, 4) for v in all_volumes],
            "growth_dates": growth_dates,
            "growth_volumes_ml": [round(v, 4) for v in volumes],
        })

    # rank by growth strength (primary) and by span (secondary)
    rows.sort(key=lambda r: (-r["growth_fold"], -r["span_days"], r["lesion_id"]))
    by_span = sorted(rows, key=lambda r: (-r["span_days"], r["lesion_id"]))
    for rank, r in enumerate(by_span, start=1):
        r["rank_by_span"] = rank
    for rank, r in enumerate(rows, start=1):
        r["rank_by_growth"] = rank
        r["growth_fold"] = round(r["growth_fold"], 3)

    for r in rows:
        print(f"{r['rank_by_growth']:>3} {r['lesion_id']:<24} growth={r['growth_fold']:>8.2f}x  "
              f"span={r['span_days']:>5} d (span rank {r['rank_by_span']:>3})  "
              f"{r['growth_volumes_ml'][0]:.3f} -> {r['growth_volumes_ml'][-1]:.3f} ml")

    out = {
        "description": (f"Growing Yale lesions with exactly {N_SCANS} growth-phase scans "
                        f"(growth phase >= {N_SCANS} minus >= {N_SCANS + 1}), ordered by growth strength "
                        f"(last / first growth-phase volume, descending); span_days = last scan - first scan; "
                        f"{NEW_LESION[0]}_{NEW_LESION[1]} excluded"),
        "selection": {
            "growth_scans": N_SCANS,
            "excluded": f"{NEW_LESION[0]}_{NEW_LESION[1]}",
            "sort": "growth_fold desc, then span_days desc",
        },
        "lesions": rows,
    }
    OUT_PATH.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_PATH}")


if __name__ == "__main__":
    main()
