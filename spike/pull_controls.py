"""Pull control pitchers anchored at end-of-2023 season as synthetic T-0."""
from __future__ import annotations

import pandas as pd

from pull_statcast import pull_one

CONTROLS = [
    ("Aaron Nola",      605400, "SP", "R", 30),
    ("Kevin Gausman",   592332, "SP", "R", 32),
    ("Framber Valdez",  664285, "SP", "L", 30),
    ("Emmanuel Clase",  661403, "RP", "R", 25),
    ("Josh Hader",      623352, "RP", "L", 29),
    ("Ryan Helsley",    664854, "RP", "R", 29),
]
ANCHOR = pd.Timestamp("2023-09-30")


def pull_all() -> pd.DataFrame:
    rows = []
    for name, mid, role, throws, age in CONTROLS:
        print(f"{name}  (mlbamid={mid}, anchor={ANCHOR.date()})")
        df = pull_one(mid, ANCHOR)
        print(f"  -> {len(df)} pitches")
        rows.append({
            "player": name, "mlbamid_int": mid, "surgery_date": ANCHOR,
            "throws": throws, "age": age, "role": role,
            "tj_number": 0, "tj_count": 0, "is_multi_tj": False, "pitches": len(df),
        })
    return pd.DataFrame(rows)


if __name__ == "__main__":
    summary = pull_all()
    print()
    print(summary.to_string(index=False))
