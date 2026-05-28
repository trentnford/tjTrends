"""Analysis B: Multi-TJ risk.

Three parts:
  1. Pre-TJ-1 prediction: do features at first TJ predict who later had TJ-2?
     (n=177, ~10 positives -- small but worth doing)
  2. Pre-TJ-2 profile: how do features ~24mo before second TJ differ from a
     typical pre-TJ-1 profile? Describes the "re-tear risk profile."
  3. Currently-active TJ survivors: which pitchers in our cohort had TJ-1 and
     are scoring high on the XGBoost model right now? These are practical
     watch-list candidates.
"""
from __future__ import annotations

import os
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

from load_tj import load_tj
from model import FEATURES, LEVEL_FEATURES, prepare
from model_xgb import PARAMS

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", None)
pd.set_option("display.width", 240)
pd.set_option("display.float_format", "{:.3f}".format)

CACHE = Path(__file__).resolve().parent / "cache"


def load_data() -> pd.DataFrame:
    fp = CACHE / "snapshots_full.parquet"
    df = pd.read_parquet(fp)
    df = prepare(df)
    # attach tj_number and global multi-TJ flag (from all-time TJ list, not just window)
    full = load_tj()
    multi_ever = set(full[full["is_multi_tj"]]["mlbamid_int"].dropna().astype(int))
    tjn = full[["mlbamid_int", "surgery_date", "tj_number"]].copy()
    tjn["mlbamid_int"] = tjn["mlbamid_int"].astype("Int64")
    df["mlbamid_i"] = df["mlbamid"].astype("Int64")
    df["anchor_ts"] = pd.to_datetime(df["anchor"])
    tjn["anchor_ts"] = pd.to_datetime(tjn["surgery_date"])
    df = df.merge(
        tjn[["mlbamid_int", "anchor_ts", "tj_number"]],
        left_on=["mlbamid_i", "anchor_ts"],
        right_on=["mlbamid_int", "anchor_ts"],
        how="left",
    )
    df["multi_tj_ever"] = df["mlbamid_i"].isin(multi_ever).astype(int)
    df["tj_number"] = df["tj_number"].fillna(0).astype(int)
    return df


# ============================================================
# Part 1 -- pre-TJ-1 prediction of future multi-TJ status
# ============================================================
def part1(df: pd.DataFrame) -> None:
    print("\n" + "="*70)
    print("PART 1 - PRE-TJ-1 PREDICTION OF FUTURE MULTI-TJ STATUS")
    print("="*70)
    tj_only = df[df["cohort"] == "TJ"].copy()
    tj1 = tj_only[tj_only["tj_number"] == 1].copy()
    tj1["target"] = tj1["multi_tj_ever"]
    pos = int(tj1["target"].sum())
    neg = int((tj1["target"] == 0).sum())
    print(f"\nsample: {len(tj1)} TJ-1 events  ({pos} future multi-TJ, {neg} single-TJ so far)")
    print(f"positive class rate: {pos / len(tj1):.1%}")
    print("\nCAVEAT: 10 positives is small. Treat coefficients as exploratory,")
    print("not as a production model. AUC will be noisy across folds.")

    print("\n--- mean feature comparison (multi-TJ vs single-TJ at TJ-1) ---")
    metrics = ["fb_velo_p95", "fb_velo_mean", "spin_rate_mean", "breaking_pct",
               "ivb_mean", "extension_mean", "arm_angle_median",
               "pitches_per_app", "fb_velo_mean_delta", "spin_rate_delta",
               "breaking_pct_delta", "age", "is_SP"]
    cmp_ = tj1.groupby("target")[metrics].mean().T
    cmp_.columns = ["single_TJ_so_far", "future_multi_TJ"]
    cmp_["diff"] = cmp_["future_multi_TJ"] - cmp_["single_TJ_so_far"]
    cmp_ = cmp_.reindex(metrics)
    print(cmp_.to_string())

    print("\n--- standardized logistic regression coefficients (pre-TJ-1 -> multi-TJ) ---")
    z = tj1.copy()
    means = z[FEATURES].mean()
    stds = z[FEATURES].std().replace(0, np.nan)
    z[FEATURES] = (z[FEATURES] - means) / stds
    X = sm.add_constant(z[FEATURES].astype(float))
    y = z["target"].astype(int)
    res = sm.Logit(y, X).fit(disp=False)
    ci = res.conf_int()
    ci.columns = ["ci_low", "ci_high"]
    tbl = pd.DataFrame({
        "z_coef": res.params,
        "p": res.pvalues,
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
    }).loc[FEATURES]
    tbl["abs_z"] = tbl["z_coef"].abs()
    tbl = tbl.sort_values("abs_z", ascending=False).drop(columns="abs_z")
    print(tbl.to_string())

    print("\n--- 5-fold CV AUC ---")
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    Xv = tj1[FEATURES].astype(float).values
    yv = tj1["target"].astype(int).values
    aucs = []
    for tr, te in skf.split(Xv, yv):
        Xtr = sm.add_constant(pd.DataFrame(Xv[tr], columns=FEATURES))
        Xte = sm.add_constant(pd.DataFrame(Xv[te], columns=FEATURES))
        try:
            r = sm.Logit(yv[tr], Xtr).fit(disp=False)
            p = r.predict(Xte)
            aucs.append(roc_auc_score(yv[te], p))
        except Exception as e:
            aucs.append(np.nan)
    print(f"per-fold AUC: {[f'{a:.3f}' if not np.isnan(a) else 'fail' for a in aucs]}")
    valid = [a for a in aucs if not np.isnan(a)]
    if valid:
        print(f"mean AUC: {np.mean(valid):.3f} +/- {np.std(valid):.3f}")


# ============================================================
# Part 2 -- pre-TJ-2 profile (descriptive)
# ============================================================
def part2(df: pd.DataFrame) -> None:
    print("\n" + "="*70)
    print("PART 2 - PRE-TJ-2 PROFILE (descriptive)")
    print("="*70)

    tj_only = df[df["cohort"] == "TJ"].copy()
    tj1_all = tj_only[tj_only["tj_number"] == 1]
    tj2_all = tj_only[tj_only["tj_number"] >= 2]
    print(f"\nTJ-1 snapshots (n={len(tj1_all)})")
    print(f"TJ-2+ snapshots (n={len(tj2_all)}) -- these features describe the 24mo BEFORE the second surgery,")
    print("which is mostly post-TJ-1 recovery + return pitching")

    metrics = ["fb_velo_p95", "fb_velo_mean", "spin_rate_mean", "breaking_pct",
               "ivb_mean", "extension_mean", "arm_angle_median",
               "pitches_per_app", "fb_velo_mean_delta", "spin_rate_delta",
               "breaking_pct_delta", "age", "is_SP"]
    cmp_ = pd.DataFrame({
        "pre_TJ1_mean": tj1_all[metrics].mean(),
        "pre_TJ2_mean": tj2_all[metrics].mean(),
        "diff": tj2_all[metrics].mean() - tj1_all[metrics].mean(),
    })
    print("\n--- mean feature comparison: pre-TJ-1 vs pre-TJ-2 ---")
    print(cmp_.to_string())

    # XGBoost-scored ranking of TJ-2 events
    print("\n--- XGBoost risk scores for the 31 TJ-2 events ---")
    print("(model was trained on these; their score = how the velocity-pathway")
    print(" model 'saw them' before TJ-2)")
    use_full = os.environ.get("TJ_FULL_COHORT") == "1" or True
    clf = xgb.XGBClassifier(**{**PARAMS, "n_estimators": 5})
    clf.fit(df[FEATURES].astype(float).values,
            df["target"].astype(int).values, verbose=False)
    df = df.copy()
    df["risk_score"] = clf.predict_proba(df[FEATURES].astype(float).values)[:, 1]
    tj2_scored = df[(df["cohort"]=="TJ") & (df["tj_number"]>=2)].sort_values("risk_score", ascending=False)
    print(tj2_scored[["player","anchor","role","age","fb_velo_p95",
                       "fb_velo_mean_delta","spin_rate_mean","risk_score"]].to_string(index=False))


# ============================================================
# Part 3 -- which currently-active TJ survivors look highest risk?
# ============================================================
def part3(df: pd.DataFrame) -> None:
    print("\n" + "="*70)
    print("PART 3 - TJ SURVIVORS BY XGBOOST RISK SCORE")
    print("="*70)

    use_full = True
    clf = xgb.XGBClassifier(**{**PARAMS, "n_estimators": 5})
    clf.fit(df[FEATURES].astype(float).values,
            df["target"].astype(int).values, verbose=False)
    df = df.copy()
    df["risk_score"] = clf.predict_proba(df[FEATURES].astype(float).values)[:, 1]

    # All TJ-1 events in our window, ranked by risk score (their pre-TJ-1 features)
    tj1_scored = df[(df["cohort"]=="TJ") & (df["tj_number"]==1)].copy()
    tj1_scored["already_re_tore"] = tj1_scored["multi_tj_ever"].astype(bool)
    print(f"\nAll {len(tj1_scored)} TJ-1 pitchers in our window, scored by velocity-pathway risk:")
    print("(if the score is high AND they already had one TJ, treat as re-tear watch)\n")

    # Top 20 highest-scored TJ-1 events, flagging which ones already became multi-TJ
    top20 = tj1_scored.nlargest(20, "risk_score")[
        ["player","anchor","role","age","fb_velo_p95",
         "fb_velo_mean_delta","spin_rate_mean","already_re_tore","risk_score"]
    ]
    print(top20.to_string(index=False))

    # Of the 10 known multi-TJ pitchers' TJ-1 events, where did the model rank them?
    multis_tj1 = tj1_scored[tj1_scored["already_re_tore"]].sort_values("risk_score", ascending=False)
    print(f"\nThe {len(multis_tj1)} known-multi-TJ pitchers' TJ-1 scores (ranking among 177 TJ-1 events):")
    tj1_scored = tj1_scored.sort_values("risk_score", ascending=False).reset_index(drop=True)
    tj1_scored["rank"] = tj1_scored.index + 1
    rank_lookup = tj1_scored.set_index(["player","anchor"])["rank"]
    multis_tj1 = multis_tj1.copy()
    multis_tj1["rank_of_177"] = multis_tj1.apply(
        lambda r: rank_lookup.get((r["player"], r["anchor"]), np.nan), axis=1
    )
    print(multis_tj1[["player","anchor","role","age","fb_velo_p95",
                       "risk_score","rank_of_177"]].to_string(index=False))

    # Mann-Whitney style: are multi-TJ TJ-1 scores stochastically higher?
    multi_scores = multis_tj1["risk_score"].values
    single_scores = tj1_scored[~tj1_scored["already_re_tore"].astype(bool)]["risk_score"].values
    from scipy.stats import mannwhitneyu
    u, p = mannwhitneyu(multi_scores, single_scores, alternative="greater")
    print(f"\nMann-Whitney U test (multi-TJ scores > single-TJ scores): U={u:.0f}, p={p:.3f}")
    print(f"median multi-TJ score: {np.median(multi_scores):.3f}")
    print(f"median single-TJ score: {np.median(single_scores):.3f}")


def main():
    df = load_data()
    print(f"loaded {len(df)} snapshots")
    print(f"  TJ rows: {(df['cohort']=='TJ').sum()}")
    print(f"  by tj_number among TJ rows: {df[df['cohort']=='TJ']['tj_number'].value_counts().sort_index().to_dict()}")
    print(f"  multi_tj_ever (any time) among TJ rows: {df[df['cohort']=='TJ']['multi_tj_ever'].sum()}")

    part1(df)
    part2(df)
    part3(df)


if __name__ == "__main__":
    main()
