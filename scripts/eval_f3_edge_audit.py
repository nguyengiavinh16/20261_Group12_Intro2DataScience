"""Score completed F3 manual edge audit against edge_audit_key.csv (stratum rates, CIs, Fisher, Kappa)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np
import pandas as pd
from scipy.stats import fisher_exact
from sklearn.metrics import cohen_kappa_score

POS_LABELS = {"uses", "extends"}
NEG_LABELS = {"background", "compare"}
UNSURE_LABELS = {"unsure"}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> Tuple[float, float, float]:
    if n <= 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)) / denom
    return float(p), max(0.0, float(center - half)), min(1.0, float(center + half))


def evaluate_audit(sample_df: pd.DataFrame, key_df: pd.DataFrame, label_col: str = "label", annotator2_col: str | None = None) -> Dict[str, Any]:
    merged = sample_df.merge(key_df, on="audit_id", how="inner")
    if len(merged) != len(key_df):
        raise ValueError(f"Expected {len(key_df)} matched rows, got {len(merged)}")

    raw_labels = merged[label_col].fillna("").astype(str).str.strip().str.lower()
    valid_set = POS_LABELS | NEG_LABELS | UNSURE_LABELS
    unknown = sorted(set(raw_labels) - valid_set)
    if unknown:
        raise ValueError(f"Invalid or blank labels found in '{label_col}': {unknown}")

    merged["bin"] = np.where(
        raw_labels.isin(POS_LABELS),
        1,
        np.where(raw_labels.isin(NEG_LABELS), 0, -1),
    )

    strata_res: Dict[str, Any] = {}
    counts_2x2: Dict[str, Tuple[int, int]] = {}
    for st in ("strong", "mid", "weak"):
        sub = merged[merged["stratum"] == st]
        n_total = len(sub)
        n_unsure = int((sub["bin"] == -1).sum())
        decided = sub[sub["bin"] >= 0]
        n_dec = len(decided)
        n_pos = int((decided["bin"] == 1).sum())
        n_neg = int((decided["bin"] == 0).sum())
        rate, lo, hi = wilson_ci(n_pos, n_dec)
        strata_res[st] = {
            "n_total": int(n_total),
            "n_unsure": n_unsure,
            "n_decided": int(n_dec),
            "n_positive": n_pos,
            "n_negative": n_neg,
            "positive_rate": rate,
            "wilson_ci95": [lo, hi],
        }
        counts_2x2[st] = (n_pos, n_neg)

    sp, sn = counts_2x2["strong"]
    wp, wn = counts_2x2["weak"]
    odds_ratio, p_two = fisher_exact([[sp, sn], [wp, wn]], alternative="two-sided")
    _, p_greater = fisher_exact([[sp, sn], [wp, wn]], alternative="greater")

    res: Dict[str, Any] = {
        "n_rows": int(len(merged)),
        "strata": strata_res,
        "fisher_strong_vs_weak": {
            "table": [[sp, sn], [wp, wn]],
            "odds_ratio": float(odds_ratio),
            "p_two_sided": float(p_two),
            "p_one_sided_greater": float(p_greater),
        },
        "note": "Unweighted overall Precision/Recall/F1 is intentionally omitted because the 70/70/70 sample is stratified.",
    }

    if annotator2_col and annotator2_col in merged.columns:
        l2 = merged[annotator2_col].fillna("").astype(str).str.strip().str.lower()
        res["cohens_kappa_5class"] = float(cohen_kappa_score(raw_labels, l2))
        b1 = merged["bin"].to_numpy()
        b2 = np.where(l2.isin(POS_LABELS), 1, np.where(l2.isin(NEG_LABELS), 0, -1))
        both = (b1 >= 0) & (b2 >= 0)
        res["cohens_kappa_binary_decided"] = float(cohen_kappa_score(b1[both], b2[both])) if both.any() else None

    return res


def main() -> None:
    parser = argparse.ArgumentParser(description="Score F3 manual 210-edge audit")
    parser.add_argument("--sample", required=True, help="Path to filled edge_audit_sample.csv")
    parser.add_argument("--key", required=True, help="Path to edge_audit_key.csv")
    parser.add_argument("--label-col", default="label")
    parser.add_argument("--annotator2-col", default=None)
    parser.add_argument("--out-json", default=None)
    args = parser.parse_args()

    res = evaluate_audit(
        pd.read_csv(args.sample),
        pd.read_csv(args.key),
        label_col=args.label_col,
        annotator2_col=args.annotator2_col,
    )
    print(json.dumps(res, indent=2, ensure_ascii=False))
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
