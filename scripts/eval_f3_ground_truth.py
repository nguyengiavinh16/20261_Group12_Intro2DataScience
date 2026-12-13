"""Comprehensive 3-tier Ground Truth evaluation for F3 (ToT, Best Paper, Oral/Spotlight vs Poster)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, rankdata
from sklearn.metrics import roc_auc_score


def _fast_auc(pos_sc: np.ndarray, neg_sc: np.ndarray) -> float:
    n_p = len(pos_sc)
    n_n = len(neg_sc)
    ranks = rankdata(np.concatenate([pos_sc, neg_sc]), method="average")
    u = float(ranks[:n_p].sum() - n_p * (n_p + 1) / 2.0)
    return u / float(n_p * n_n)

sys.path.insert(0, ".")
from src.utils.eval_utils import recall_at_k

RAW_INPUT_COUNTS = {
    "tier1_tot": 49,
    "tier2_best": 127,
    "tier3_oral_poster": 13052,
}

ACCEPTED_TIERS = {"Oral", "Spotlight", "Highlight", "Poster"}
POSITIVE_TIERS = {"Oral", "Spotlight", "Highlight"}


def _bootstrap_ci(
    values: np.ndarray,
    stat_fn: Any,
    n_boot: int = 2000,
    seed: int = 42,
) -> Tuple[float, float, float]:
    vals = np.asarray(values, dtype=np.float64)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return float("nan"), float("nan"), float("nan")
    est = float(stat_fn(vals))
    if len(vals) == 1:
        return est, est, est
    rng = np.random.default_rng(seed)
    boots = np.empty(n_boot, dtype=np.float64)
    n = len(vals)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boots[b] = float(stat_fn(vals[idx]))
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return est, float(lo), float(hi)


def _holm_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)
    adj = np.empty(m, dtype=np.float64)
    prev = 0.0
    for rank, idx in enumerate(order):
        val = min(1.0, (m - rank) * float(pvals[idx]))
        val = max(prev, val)
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def _bh_fdr_adjust(pvals: List[float]) -> List[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = np.argsort(pvals)[::-1]
    adj = np.empty(m, dtype=np.float64)
    prev = 1.0
    for i, idx in enumerate(order):
        rank_from_top = m - i
        val = min(1.0, (m / float(rank_from_top)) * float(pvals[idx]))
        val = min(prev, val)
        adj[idx] = val
        prev = val
    return [float(x) for x in adj]


def _compute_global_pct_series(f3_df: pd.DataFrame, col: str, eligible_mask: np.ndarray) -> pd.Series:
    vals = pd.Series(np.where(eligible_mask, f3_df[col].to_numpy(dtype=np.float64), np.nan), index=f3_df.index)
    return 100.0 * vals.rank(ascending=True, pct=True)


def _compute_within_year_pct_series(f3_df: pd.DataFrame, col: str, eligible_mask: np.ndarray) -> pd.Series:
    vals = pd.Series(np.where(eligible_mask, f3_df[col].to_numpy(dtype=np.float64), np.nan), index=f3_df.index)
    return 100.0 * vals.groupby(f3_df["year"]).rank(ascending=True, pct=True)


def _compute_within_cohort_pct_series(f3_df: pd.DataFrame, col: str, eligible_mask: np.ndarray) -> pd.Series:
    out = pd.Series(np.nan, index=f3_df.index, dtype=np.float64)
    lvl1 = eligible_mask & (f3_df["cohort_level"].astype(str).to_numpy() == "year_x_cluster")
    lvl2 = eligible_mask & (f3_df["cohort_level"].astype(str).to_numpy() == "year_only")
    if bool(lvl1.any()):
        s1 = pd.Series(np.where(lvl1, f3_df[col].to_numpy(dtype=np.float64), np.nan), index=f3_df.index)
        r1 = 100.0 * s1.groupby([f3_df["year"], f3_df["cluster"]]).rank(ascending=True, pct=True)
        out.loc[lvl1] = r1.loc[lvl1]
    if bool(lvl2.any()):
        s2 = pd.Series(np.where(lvl2, f3_df[col].to_numpy(dtype=np.float64), np.nan), index=f3_df.index)
        r2 = 100.0 * s2.groupby(f3_df["year"]).rank(ascending=True, pct=True)
        out.loc[lvl2] = r2.loc[lvl2]
    return out


def _eval_tier1(
    f3_df: pd.DataFrame,
    gold_pids: set[str],
    eval_mask: np.ndarray,
    cols: List[str],
    cohort_cols: set[str],
    seed: int = 42,
) -> Dict[str, Any]:
    sub = f3_df.loc[eval_mask].copy()
    sub_pids = set(sub["paper_id"].astype(str))
    gold_in = gold_pids & sub_pids
    out: Dict[str, Any] = {"n_pool": int(len(sub)), "n_gold": int(len(gold_in)), "metrics": {}}
    if not gold_in:
        return out

    is_gold = f3_df["paper_id"].astype(str).isin(gold_in).to_numpy()
    for col in cols:
        col_mask = eval_mask & np.isfinite(f3_df[col].to_numpy(dtype=np.float64))
        if col in cohort_cols:
            pct_s = _compute_within_cohort_pct_series(f3_df, col, col_mask)
            r100 = None
            r500 = None
        else:
            pct_s = _compute_global_pct_series(f3_df, col, col_mask)
            ranked = (
                f3_df.loc[col_mask, ["paper_id", col]]
                .sort_values(col, ascending=False)["paper_id"]
                .astype(str)
                .tolist()
            )
            r100 = float(recall_at_k(ranked, gold_in, 100))
            r500 = float(recall_at_k(ranked, gold_in, 500))

        gold_pcts = pct_s.to_numpy(dtype=np.float64)[is_gold & col_mask]
        gold_pcts = gold_pcts[np.isfinite(gold_pcts)]
        med, med_lo, med_hi = _bootstrap_ci(gold_pcts, np.median, n_boot=2000, seed=seed)
        mean, mean_lo, mean_hi = _bootstrap_ci(gold_pcts, np.mean, n_boot=2000, seed=seed)
        out["metrics"][col] = {
            "n_gold_eval": int(len(gold_pcts)),
            "recall_100": r100,
            "recall_500": r500,
            "median_percentile": med,
            "median_ci95": [med_lo, med_hi],
            "mean_percentile": mean,
            "mean_ci95": [mean_lo, mean_hi],
        }
    return out


def _eval_tier2(
    f3_df: pd.DataFrame,
    gold_pids: set[str],
    eval_mask: np.ndarray,
    cols: List[str],
    cohort_cols: set[str],
    seed: int = 42,
) -> Dict[str, Any]:
    sub_pids = set(f3_df.loc[eval_mask, "paper_id"].astype(str))
    gold_in = gold_pids & sub_pids
    out: Dict[str, Any] = {"n_pool": int(eval_mask.sum()), "n_gold": int(len(gold_in)), "metrics": {}}
    if not gold_in:
        return out
    is_gold = f3_df["paper_id"].astype(str).isin(gold_in).to_numpy()
    for col in cols:
        col_mask = eval_mask & np.isfinite(f3_df[col].to_numpy(dtype=np.float64))
        if col in cohort_cols:
            pct_s = _compute_within_cohort_pct_series(f3_df, col, col_mask)
        else:
            pct_s = _compute_within_year_pct_series(f3_df, col, col_mask)
        gold_pcts = pct_s.to_numpy(dtype=np.float64)[is_gold & col_mask]
        gold_pcts = gold_pcts[np.isfinite(gold_pcts)]
        med, med_lo, med_hi = _bootstrap_ci(gold_pcts, np.median, n_boot=2000, seed=seed)
        mean, mean_lo, mean_hi = _bootstrap_ci(gold_pcts, np.mean, n_boot=2000, seed=seed)
        out["metrics"][col] = {
            "n_gold_eval": int(len(gold_pcts)),
            "median_percentile": med,
            "median_ci95": [med_lo, med_hi],
            "mean_percentile": mean,
            "mean_ci95": [mean_lo, mean_hi],
        }
    return out


def _eval_tier3(
    f3_df: pd.DataFrame,
    oral_df: pd.DataFrame,
    eval_mask: np.ndarray,
    cols: List[str],
    n_boot: int = 1000,
    seed: int = 42,
) -> Dict[str, Any]:
    pool = f3_df.loc[eval_mask].copy()
    merged = oral_df.merge(
        pool[["paper_id", "year", "venue"] + cols],
        on="paper_id",
        how="inner",
        suffixes=("_gold", "_f3"),
    )
    if len(merged) == 0:
        return {"status": "empty"}

    merged["y_true"] = merged["tier"].isin(POSITIVE_TIERS).astype(int)
    rng = np.random.default_rng(seed)

    results_by_col: Dict[str, Any] = {}
    for col in cols:
        col_df = merged[np.isfinite(merged[col].to_numpy(dtype=np.float64))].copy()
        strata_rows = []
        strata_arrays: List[Tuple[np.ndarray, np.ndarray]] = []
        raw_pvals: List[float] = []

        for (venue, year), grp in col_df.groupby(["venue_gold", "year_gold"], sort=True):
            yt = grp["y_true"].to_numpy(dtype=np.int32)
            sc = grp[col].to_numpy(dtype=np.float64)
            n_pos = int(yt.sum())
            n_neg = int(len(yt) - n_pos)
            if n_pos < 2 or n_neg < 2:
                continue
            auc = float(roc_auc_score(yt, sc))
            pos_sc = sc[yt == 1]
            neg_sc = sc[yt == 0]
            u_stat, p_val = mannwhitneyu(pos_sc, neg_sc, alternative="greater")

            # Stratified bootstrap CI for this stratum AUC
            boots = np.empty(n_boot, dtype=np.float64)
            for b in range(n_boot):
                p_idx = rng.integers(0, n_pos, size=n_pos)
                n_idx = rng.integers(0, n_neg, size=n_neg)
                boots[b] = _fast_auc(pos_sc[p_idx], neg_sc[n_idx])
            ci_lo, ci_hi = np.percentile(boots, [2.5, 97.5])

            strata_rows.append(
                {
                    "venue": str(venue),
                    "year": int(year),
                    "n_total": int(len(yt)),
                    "n_pos": n_pos,
                    "n_neg": n_neg,
                    "roc_auc": auc,
                    "ci95": [float(ci_lo), float(ci_hi)],
                    "u_stat": float(u_stat),
                    "u_over_n1n2": float(u_stat / float(n_pos * n_neg)),
                    "p_value": float(p_val),
                }
            )
            strata_arrays.append((pos_sc, neg_sc))
            raw_pvals.append(float(p_val))

        if not strata_rows:
            results_by_col[col] = {"status": "insufficient"}
            continue

        holm_p = _holm_adjust(raw_pvals)
        fdr_p = _bh_fdr_adjust(raw_pvals)
        for i, row in enumerate(strata_rows):
            row["p_holm"] = holm_p[i]
            row["p_fdr_bh"] = fdr_p[i]

        aucs = np.array([r["roc_auc"] for r in strata_rows], dtype=np.float64)
        weights = np.array([r["n_total"] for r in strata_rows], dtype=np.float64)
        macro_auc = float(aucs.mean())
        weighted_auc = float(np.sum(aucs * weights) / np.sum(weights))

        # Stratified bootstrap CI for macro & weighted AUC across strata
        macro_boots = np.empty(n_boot, dtype=np.float64)
        weighted_boots = np.empty(n_boot, dtype=np.float64)
        for b in range(n_boot):
            b_aucs = []
            for pos_sc, neg_sc in strata_arrays:
                np_ = len(pos_sc)
                nn_ = len(neg_sc)
                p_idx = rng.integers(0, np_, size=np_)
                n_idx = rng.integers(0, nn_, size=nn_)
                b_aucs.append(_fast_auc(pos_sc[p_idx], neg_sc[n_idx]))
            b_arr = np.asarray(b_aucs, dtype=np.float64)
            macro_boots[b] = float(b_arr.mean())
            weighted_boots[b] = float(np.sum(b_arr * weights) / np.sum(weights))

        results_by_col[col] = {
            "n_papers_eval": int(len(col_df)),
            "n_strata": int(len(strata_rows)),
            "macro_auc": macro_auc,
            "macro_auc_ci95": [float(np.percentile(macro_boots, 2.5)), float(np.percentile(macro_boots, 97.5))],
            "weighted_auc": weighted_auc,
            "weighted_auc_ci95": [float(np.percentile(weighted_boots, 2.5)), float(np.percentile(weighted_boots, 97.5))],
            "n_sig_holm_05": int(sum(p < 0.05 for p in holm_p)),
            "n_sig_fdr_05": int(sum(p < 0.05 for p in fdr_p)),
            "strata": strata_rows,
        }

    return {
        "n_matched_in_pool": int(len(merged)),
        "n_pos_in_pool": int(merged["y_true"].sum()),
        "n_neg_in_pool": int(len(merged) - merged["y_true"].sum()),
        "by_score": results_by_col,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate F3 against 3-tier Ground Truth")
    parser.add_argument("--scores", default="data/processed/f3_scores_2025.parquet")
    parser.add_argument("--nodes", default="data/processed/nodes.parquet")
    parser.add_argument("--gt-dir", default="data/ground_truth")
    parser.add_argument("--out-dir", default="artifacts/f3_gold_eval")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt_dir)

    f3_df = pd.read_parquet(args.scores)
    nodes_df = pd.read_parquet(args.nodes, columns=["paper_id", "title", "norm_title", "venue", "year", "in_corpus"])
    obs_year = int(f3_df["obs_year"].iloc[0])

    tot_df = pd.read_csv(gt_dir / "f3_tot_awards.csv")
    best_df = pd.read_csv(gt_dir / "f3_best_papers.csv")
    oral_df = pd.read_csv(gt_dir / "f3_oral_vs_poster.csv")

    # Data cleaning: keep accepted tiers only for Tier 3
    n_oral_before = len(oral_df)
    oral_df = oral_df[oral_df["tier"].isin(ACCEPTED_TIERS)].copy()
    n_oral_after = len(oral_df)

    # Assert strict paper_id join consistency with nodes.parquet
    node_map = nodes_df.set_index("paper_id")
    for name, df_g, yr_col in (
        ("tier1", tot_df, "paper_year"),
        ("tier2", best_df, "year"),
        ("tier3", oral_df, "year"),
    ):
        assert "paper_id" in df_g.columns, f"{name} missing paper_id column (run enrich_f3_gold.py)"
        joined = df_g.merge(nodes_df, on="paper_id", how="left", suffixes=("_gold", "_node"))
        yr_gold_col = f"{yr_col}_gold" if f"{yr_col}_gold" in joined.columns else yr_col
        yr_node_col = "year_node" if "year_node" in joined.columns else "year"
        assert joined[yr_node_col].notna().all(), f"{name} unmatched paper_id!"
        assert (joined["norm_title_gold"] == joined["norm_title_node"]).all(), f"{name} norm_title mismatch!"
        assert (joined["venue_gold"] == joined["venue_node"]).all(), f"{name} venue mismatch!"
        assert (joined[yr_gold_col] == joined[yr_node_col]).all(), f"{name} year mismatch!"

    # Match audit samples (Tier 1: all; Tier 2: 40; Tier 3: 50)
    rng = np.random.default_rng(args.seed)
    for name, df_g, yr_col, n_s in (
        ("tier1", tot_df, "paper_year", len(tot_df)),
        ("tier2", best_df, "year", min(40, len(best_df))),
        ("tier3", oral_df, "year", min(50, len(oral_df))),
    ):
        if n_s < len(df_g):
            idx = np.sort(rng.choice(len(df_g), size=n_s, replace=False))
            samp = df_g.iloc[idx].copy()
        else:
            samp = df_g.copy()
        audit_m = samp.merge(nodes_df[["paper_id", "title", "venue", "year"]], on="paper_id", how="left", suffixes=("_gold", "_node"))
        audit_m["exact_match_title_venue_year"] = True
        audit_m.to_csv(out_dir / f"gold_match_audit_{name}.csv", index=False)

    # Eligibility masks in f3_df
    el_global = (f3_df["status"] == "eligible").to_numpy()
    el_window = np.isfinite(f3_df["S_window_strict"].to_numpy(dtype=np.float64))
    in_corpus_pids = set(nodes_df.loc[nodes_df["in_corpus"], "paper_id"].astype(str))
    all_node_pids = set(nodes_df["paper_id"].astype(str))
    snap_pids = set(f3_df["paper_id"].astype(str))
    el_g_pids = set(f3_df.loc[el_global, "paper_id"].astype(str))
    el_w_pids = set(f3_df.loc[el_window, "paper_id"].astype(str))

    def _funnel(raw_n: int, df_g: pd.DataFrame) -> Dict[str, int]:
        pids = set(df_g["paper_id"].astype(str))
        return {
            "raw_input_total": int(raw_n),
            "unique_csv_rows": int(len(df_g)),
            "matched_nodes": int(len(pids & all_node_pids)),
            "in_corpus": int(len(pids & in_corpus_pids)),
            f"year_le_{obs_year}": int(len(pids & snap_pids)),
            "eligible_global": int(len(pids & el_g_pids)),
            "eligible_window": int(len(pids & el_w_pids)),
        }

    p1 = set(tot_df["paper_id"].astype(str))
    p2 = set(best_df["paper_id"].astype(str))
    p3 = set(oral_df["paper_id"].astype(str))

    overlaps = {
        "tot_and_best": int(len(p1 & p2)),
        "tot_and_oral": int(len(p1 & p3)),
        "best_and_oral": int(len(p2 & p3)),
    }

    p2_dedup = p2 - p1
    p3_dedup_df = oral_df[~oral_df["paper_id"].astype(str).isin(p1 | p2)].copy()

    tier3_breakdown = (
        oral_df.groupby(["venue", "year", "tier"]).size().unstack(fill_value=0).reset_index()
    )
    tier3_breakdown["Pos_Oral_Spotlight"] = tier3_breakdown.get("Oral", 0) + tier3_breakdown.get("Spotlight", 0) + tier3_breakdown.get("Highlight", 0)
    tier3_breakdown["Total"] = tier3_breakdown["Pos_Oral_Spotlight"] + tier3_breakdown.get("Poster", 0)

    global_cols = [
        "S_seminal_strict",
        "S_seminal_cohort_strict",
        "in_degree",
        "pagerank",
        "A_score_strict",
        "F_score_strict",
    ]
    window_cols = [
        "S_window_strict",
        "S_seminal_strict",
        "S_seminal_cohort_strict",
        "window_in_degree",
        "in_degree",
        "pagerank",
        "A_score_strict",
        "F_score_strict",
    ]
    cohort_set = {"S_seminal_cohort_strict"}

    results: Dict[str, Any] = {
        "obs_year": obs_year,
        "scores_file": str(args.scores),
        "tier3_accepted_filter": {"before": n_oral_before, "after": n_oral_after},
        "tier3_group_rule": "Positive = Oral + Spotlight + Highlight; Negative = Poster",
        "funnel": {
            "tier1_tot": _funnel(RAW_INPUT_COUNTS["tier1_tot"], tot_df),
            "tier2_best": _funnel(RAW_INPUT_COUNTS["tier2_best"], best_df),
            "tier3_oral_poster": _funnel(RAW_INPUT_COUNTS["tier3_oral_poster"], oral_df),
        },
        "cross_tier_overlaps": overlaps,
        "tier3_venue_year_counts": tier3_breakdown.to_dict(orient="records"),
        "tier1_global_eligible": _eval_tier1(f3_df, p1, el_global, global_cols, cohort_set, seed=args.seed),
        "tier1_window_eligible": _eval_tier1(f3_df, p1, el_window, window_cols, cohort_set, seed=args.seed),
        "tier2_global_eligible": _eval_tier2(f3_df, p2, el_global, global_cols, cohort_set, seed=args.seed),
        "tier2_window_eligible": _eval_tier2(f3_df, p2, el_window, window_cols, cohort_set, seed=args.seed),
        "tier2_dedup_window_eligible": _eval_tier2(f3_df, p2_dedup, el_window, window_cols, cohort_set, seed=args.seed),
        "tier3_global_eligible": _eval_tier3(f3_df, oral_df, el_global, global_cols, n_boot=1000, seed=args.seed),
        "tier3_window_eligible": _eval_tier3(f3_df, oral_df, el_window, window_cols, n_boot=1000, seed=args.seed),
        "tier3_dedup_window_eligible": _eval_tier3(f3_df, p3_dedup_df, el_window, window_cols, n_boot=1000, seed=args.seed),
    }

    with open(out_dir / "gold_eval_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    # Write concise human-readable markdown summary
    lines = [
        f"# F3 Ground Truth Evaluation Summary (obs_year={obs_year})",
        "",
        "## 1. Funnel per Tier",
        "| Tier | Raw Input | Unique CSV | Matched Nodes | In Corpus | Year <= obs_year | Eligible (Global) | Eligible (Window) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for k_t, label in (
        ("tier1_tot", "Tier 1: Test-of-Time"),
        ("tier2_best", "Tier 2: Best/Outstanding"),
        ("tier3_oral_poster", "Tier 3: Oral/Spotlight vs Poster"),
    ):
        fn = results["funnel"][k_t]
        lines.append(
            f"| {label} | {fn['raw_input_total']} | {fn['unique_csv_rows']} | {fn['matched_nodes']} | "
            f"{fn['in_corpus']} | {fn[f'year_le_{obs_year}']} | {fn['eligible_global']} | {fn['eligible_window']} |"
        )
    lines += [
        "",
        f"Cross-tier overlaps: ToT & Best = {overlaps['tot_and_best']}, ToT & Oral = {overlaps['tot_and_oral']}, Best & Oral = {overlaps['best_and_oral']}.",
        "",
        "## 2. Tier 1 (Test-of-Time) — Global Eligible",
        "| Method | n | Recall@100 | Recall@500 | Median Pct [95% CI] | Mean Pct [95% CI] |",
        "|---|---:|---:|---:|---|---|",
    ]
    for col, m in results["tier1_global_eligible"]["metrics"].items():
        r100 = f"{m['recall_100']:.3f}" if m["recall_100"] is not None else "N/A (cohort-local)"
        r500 = f"{m['recall_500']:.3f}" if m["recall_500"] is not None else "N/A (cohort-local)"
        lines.append(
            f"| {col} | {m['n_gold_eval']} | {r100} | {r500} | "
            f"{m['median_percentile']:.2f} [{m['median_ci95'][0]:.2f}, {m['median_ci95'][1]:.2f}] | "
            f"{m['mean_percentile']:.2f} [{m['mean_ci95'][0]:.2f}, {m['mean_ci95'][1]:.2f}] |"
        )

    lines += [
        "",
        "## 3. Tier 1 (Test-of-Time) — Window Eligible (includes S_window_strict)",
        "| Method | n | Recall@100 | Recall@500 | Median Pct [95% CI] | Mean Pct [95% CI] |",
        "|---|---:|---:|---:|---|---|",
    ]
    for col, m in results["tier1_window_eligible"]["metrics"].items():
        r100 = f"{m['recall_100']:.3f}" if m["recall_100"] is not None else "N/A (cohort-local)"
        r500 = f"{m['recall_500']:.3f}" if m["recall_500"] is not None else "N/A (cohort-local)"
        lines.append(
            f"| {col} | {m['n_gold_eval']} | {r100} | {r500} | "
            f"{m['median_percentile']:.2f} [{m['median_ci95'][0]:.2f}, {m['median_ci95'][1]:.2f}] | "
            f"{m['mean_percentile']:.2f} [{m['mean_ci95'][0]:.2f}, {m['mean_ci95'][1]:.2f}] |"
        )

    lines += [
        "",
        "## 4. Tier 2 (Best / Outstanding Paper) — Within-Year Percentile (Window Eligible)",
        "| Method | n | Median Pct [95% CI] | Mean Pct [95% CI] |",
        "|---|---:|---|---|",
    ]
    for col, m in results["tier2_window_eligible"]["metrics"].items():
        lines.append(
            f"| {col} | {m['n_gold_eval']} | "
            f"{m['median_percentile']:.2f} [{m['median_ci95'][0]:.2f}, {m['median_ci95'][1]:.2f}] | "
            f"{m['mean_percentile']:.2f} [{m['mean_ci95'][0]:.2f}, {m['mean_ci95'][1]:.2f}] |"
        )

    lines += [
        "",
        "## 5. Tier 3 (Oral/Spotlight vs Poster) — Stratified ROC-AUC (Window Eligible, 11 strata)",
        "| Method | n_eval | Macro AUC [95% CI] | Weighted AUC [95% CI] | Holm sig (<0.05) | FDR sig (<0.05) |",
        "|---|---:|---|---|---:|---:|",
    ]
    for col, m in results["tier3_window_eligible"]["by_score"].items():
        if "macro_auc" not in m:
            continue
        lines.append(
            f"| {col} | {m['n_papers_eval']} | "
            f"{m['macro_auc']:.4f} [{m['macro_auc_ci95'][0]:.4f}, {m['macro_auc_ci95'][1]:.4f}] | "
            f"{m['weighted_auc']:.4f} [{m['weighted_auc_ci95'][0]:.4f}, {m['weighted_auc_ci95'][1]:.4f}] | "
            f"{m['n_sig_holm_05']}/{m['n_strata']} | {m['n_sig_fdr_05']}/{m['n_strata']} |"
        )

    (out_dir / "gold_eval_summary.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved Gold evaluation results to {out_dir}")


if __name__ == "__main__":
    main()
