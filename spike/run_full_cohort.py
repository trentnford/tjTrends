"""Orchestrate the full-cohort analysis end-to-end.

Prerequisite: bulk_pull.ensure_seasons(2015..2024) must have been run.

Steps:
  1. Pick the full 2017-2024 MLB TJ cohort.
  2. Attach bref season records (role, IP).
  3. Run tier-matched control sampler -> matched_controls_full.parquet.
  4. Build trajectories from bulk season cache (no per-pitcher pulls).
  5. Run report and plots.
"""
from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

os.environ["TJ_FULL_COHORT"] = "1"

CACHE = Path(__file__).resolve().parent / "cache"


def main():
    from sample import pick_full_cohort
    from match_controls import build_matched_controls
    from report2 import attach_tj_bref, main as report_main
    from plot_trajectories import main as plot_main

    print("=== STEP 1: pick full cohort ===")
    cohort = pick_full_cohort()
    print(f"{len(cohort)} TJ events / {cohort['player'].nunique()} pitchers / "
          f"{cohort['is_multi_tj'].sum()} multi-TJ rows")

    print("\n=== STEP 2: attach bref roles ===")
    enriched = attach_tj_bref(cohort)
    print(f"{len(enriched)} pitchers with bref records "
          f"({len(cohort) - len(enriched)} dropped --- not in bref)")
    print(f"by role: {enriched['role'].value_counts().to_dict()}")

    print("\n=== STEP 3: match controls ===")
    matched_path = CACHE / "matched_controls_full.parquet"
    if matched_path.exists():
        print(f"using cached {matched_path.name}")
        matched = pd.read_parquet(matched_path)
    else:
        matched = build_matched_controls(cohort)
        matched.to_parquet(matched_path)
        print(f"saved -> {matched_path}")
    print(f"matched controls: {len(matched)} rows, {matched['mlbID'].nunique()} unique pitchers")

    print("\n=== STEP 4: report ===")
    report_main()

    print("\n=== STEP 5: plots ===")
    plot_main()


if __name__ == "__main__":
    main()
