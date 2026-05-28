"""Pull Statcast data for tier-matched controls."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from pull_statcast import pull_one

MATCHED_PATH = Path(__file__).resolve().parent / "cache" / "matched_controls.parquet"


def main() -> None:
    controls = pd.read_parquet(MATCHED_PATH)
    # dedupe -- if same pitcher matched to multiple TJ pitchers with same anchor,
    # we only need to pull once
    unique = controls[["mlbID", "match_anchor", "Name"]].drop_duplicates()
    print(f"unique (mlbID, anchor) control pulls: {len(unique)}")

    for i, (_, r) in enumerate(unique.iterrows(), 1):
        mid = int(r["mlbID"])
        anchor = pd.Timestamp(r["match_anchor"])
        print(f"[{i}/{len(unique)}] {r['Name']}  mlbamid={mid}  anchor={anchor.date()}")
        df = pull_one(mid, anchor)
        print(f"  -> {len(df)} pitches")


if __name__ == "__main__":
    main()
