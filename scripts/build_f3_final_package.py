"""Assemble the frozen F3 handover package (tables, 6 figures, gold, audit, logs, README, writing notes)."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


def _save_tables(
    tables_dir: Path,
    report: Dict[str, Any],
    f3_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
    gold_res: Dict[str, Any],
    sens_res: Dict[str, Any],
) -> None:
    tables_dir.mkdir(parents=True, exist_ok=True)
    diag = report["diagnostics"]
    cs = diag["corpus_stats"]
    edge_ev = report.get("edge_evidence_stats", {})

    f0_stats = json.loads(Path("artifacts/f0_stats.json").read_text(encoding="utf-8"))
    nodes_all = pd.read_parquet("data/processed/nodes.parquet", columns=["node_idx", "year", "in_corpus"])
    edges_cite_all = pd.read_parquet("data/processed/edges_cite.parquet", columns=["src_idx", "dst_idx"])
    edges_flow_all = pd.read_parquet("data/processed/edges_flow.parquet", columns=["src_idx", "dst_idx"])
    obs_y = int(diag["obs_year"])
    valid_2025 = set(nodes_all.loc[nodes_all["year"] <= obs_y, "node_idx"].to_numpy(dtype=np.int64))
    cite_2025_mask = edges_cite_all["src_idx"].isin(valid_2025) & edges_cite_all["dst_idx"].isin(valid_2025)
    flow_2025_mask = edges_flow_all["src_idx"].isin(valid_2025) & edges_flow_all["dst_idx"].isin(valid_2025)
    n_cite_dropped_2026 = int((~cite_2025_mask).sum())
    n_flow_dropped_2026 = int((~flow_2025_mask).sum())

    # Table 1b: Edge & node filtering funnel (F0 -> obs_year snapshot)
    t1b_rows = [
        {"stage": "Nodes (clean F0 corpus, 2010-2026)", "count": int(f0_stats["n_nodes"]), "delta": 0, "note": "All in_corpus=True (no external nodes)"},
        {"stage": f"Nodes excluded (year > {obs_y})", "count": int((nodes_all["year"] > obs_y).sum()), "delta": -int((nodes_all["year"] > obs_y).sum()), "note": "Incomplete year 2026 excluded"},
        {"stage": f"Snapshot nodes (year <= {obs_y})", "count": int(cs["n_nodes_snapshot"]), "delta": 0, "note": "Official snapshot"},
        {"stage": "G_cite clean F0 edges (all years)", "count": int(f0_stats["n_edges_cite"]), "delta": 0, "note": "Post-LSH dedup internal corpus edges"},
        {"stage": "Reverse-time edges dropped (src_year < dst_year)", "count": int(f0_stats["reverse_time_edges_dropped"]), "delta": -int(f0_stats["reverse_time_edges_dropped"]), "note": "Removed when building G_flow DAG"},
        {"stage": "Same-year cycle edges removed (Tarjan SCC)", "count": int(f0_stats["same_year_cycle_edges_removed"]), "delta": -int(f0_stats["same_year_cycle_edges_removed"]), "note": "Removed to ensure strict DAG"},
        {"stage": "G_flow DAG edges (all years)", "count": int(f0_stats["n_edges_flow_dag"]), "delta": 0, "note": "Clean all-year DAG"},
        {"stage": f"G_cite edges excluded (year > {obs_y})", "count": n_cite_dropped_2026, "delta": -n_cite_dropped_2026, "note": "Temporal cutoff"},
        {"stage": f"G_flow edges excluded (year > {obs_y})", "count": n_flow_dropped_2026, "delta": -n_flow_dropped_2026, "note": "Temporal cutoff"},
        {"stage": f"Snapshot G_cite edges (year <= {obs_y})", "count": int(cs["n_edges_cite_snapshot"]), "delta": 0, "note": "Matches cite_2025_mask"},
        {"stage": f"Snapshot G_flow edges (year <= {obs_y})", "count": int(cs["n_edges_flow_snapshot"]), "delta": 0, "note": "Matches flow_2025_mask"},
    ]
    pd.DataFrame(t1b_rows).to_csv(tables_dir / "table1b_edge_funnel.csv", index=False)

    # Table 1: Dataset & eligibility
    t1_rows = [
        {"item": "Snapshot obs_year", "value": diag["obs_year"]},
        {"item": "Total F0 clean nodes (2010-2026)", "value": int(f0_stats["n_nodes"])},
        {"item": "Total nodes in snapshot (<= 2025)", "value": cs["n_nodes_snapshot"]},
        {"item": "In-corpus papers (snapshot)", "value": cs["n_corpus"]},
        {"item": "Outside-corpus papers (snapshot)", "value": cs["n_outside"]},
        {"item": "Corpus with abstract >= 20 chars", "value": cs["n_corpus_has_abs_20"]},
        {"item": "Corpus with abstract >= 50 chars", "value": cs["n_corpus_has_abs_50"]},
        {"item": "Corpus with valid year", "value": cs["n_corpus_has_year"]},
        {"item": "Corpus with references", "value": cs["n_corpus_has_refs"]},
        {"item": "G_cite edges (all F0)", "value": int(f0_stats["n_edges_cite"])},
        {"item": "Reverse-time edges dropped (F0)", "value": int(f0_stats["reverse_time_edges_dropped"])},
        {"item": "Same-year cycle edges removed (F0)", "value": int(f0_stats["same_year_cycle_edges_removed"])},
        {"item": "G_cite edges (year <= obs_year)", "value": cs["n_edges_cite_snapshot"]},
        {"item": "G_flow DAG edges (year <= obs_year)", "value": cs["n_edges_flow_snapshot"]},
        {"item": "Eligible (global & cohort)", "value": cs["n_eligible_global"]},
        {"item": "Eligible (5-year window)", "value": cs["n_eligible_window"]},
        {"item": "Too recent (age < 2)", "value": diag["status_counts"].get("too_recent", 0)},
        {"item": "Low evidence (in_degree < 5)", "value": diag["status_counts"].get("low_evidence", 0)},
        {"item": "Max longevity (strictly after pub year)", "value": int(diag["max_longevity_all"])},
    ]
    pd.DataFrame(t1_rows).to_csv(tables_dir / "table1_dataset_and_eligibility.csv", index=False)

    # Table 2: Clusters + ARI + closest pairs
    clusters_df.to_csv(tables_dir / "table2_clusters_summary.csv", index=False)
    name_map = dict(zip(clusters_df["cluster"], clusters_df.get("final_name", clusters_df["suggested_name"])))
    pair_rows = []
    for p in sens_res["top10_closest_centroid_pairs"]:
        ca, cb = p["cluster_a"], p["cluster_b"]
        pair_rows.append(
            {
                "cluster_a": ca,
                "name_a": name_map.get(ca, f"C{ca}"),
                "cluster_b": cb,
                "name_b": name_map.get(cb, f"C{cb}"),
                "cosine_sim": p["cosine_sim"],
            }
        )
    pd.DataFrame(pair_rows).to_csv(tables_dir / "table2b_closest_centroids.csv", index=False)

    # Table 3: Edge evidence
    ev_rows = []
    sigs = edge_ev.get("signals", {})
    for s in ("s1", "s2", "s3"):
        if s in sigs:
            ev_rows.append(
                {
                    "metric": f"signal_{s}",
                    "count": sigs[s]["n_pos"],
                    "n_available": sigs[s]["n_avail"],
                    "coverage": sigs[s]["coverage"],
                    "rate_given_avail": sigs[s]["pos_rate_given_avail"],
                }
            )
    tot_e = max(1, edge_ev.get("n_edges_flow", 1))
    for k, cnt in edge_ev.get("n_pos_counts", {}).items():
        ev_rows.append({"metric": f"n_positive_signals_{k}", "count": cnt, "n_available": tot_e, "coverage": 1.0, "rate_given_avail": cnt / tot_e})
    for k, cnt in edge_ev.get("tier_counts", {}).items():
        ev_rows.append({"metric": f"tier_{k}", "count": cnt, "n_available": tot_e, "coverage": 1.0, "rate_given_avail": cnt / tot_e})
    pd.DataFrame(ev_rows).to_csv(tables_dir / "table3_edge_evidence.csv", index=False)
    sp_sig = edge_ev.get("spearman_signals", {})
    if sp_sig:
        pd.DataFrame(sp_sig).to_csv(tables_dir / "table3b_edge_signal_spearman.csv")

    # Table 4: Metric summary & rho(year) & Spearman matrix
    ms_rows = []
    rho_map = diag["age_bias_rho"]
    for col, st in diag["metric_summary"].items():
        ms_rows.append({"metric": col, **st, "rho_year": rho_map.get(col)})
    pd.DataFrame(ms_rows).to_csv(tables_dir / "table4_metrics_summary.csv", index=False)
    pd.DataFrame(diag["spearman_matrix"]).to_csv(tables_dir / "table4b_spearman_matrix.csv")

    # Table 5: Rankings (Top 10 per global/window score, Top 3 per cluster, cohort & quadrant counts)
    top10_rows = []
    for col in ("S_seminal_strict", "S_window_strict"):
        sub = f3_df.dropna(subset=[col]).sort_values([col, "in_degree"], ascending=[False, False]).head(10)
        for rank, row in enumerate(sub.itertuples(index=False), start=1):
            top10_rows.append(
                {
                    "score_col": col,
                    "rank": rank,
                    "paper_id": row.paper_id,
                    "year": int(row.year),
                    "venue": row.venue,
                    "cluster": int(row.cluster),
                    "cluster_name": getattr(row, "cluster_name", name_map.get(int(row.cluster), "")),
                    "in_degree": int(row.in_degree),
                    "score_value": float(getattr(row, col)),
                    "is_survey": bool(row.is_survey),
                    "title": row.title,
                }
            )
    pd.DataFrame(top10_rows).to_csv(tables_dir / "table5a_top10_per_score.csv", index=False)

    top3_cl_rows = []
    el_df = f3_df[f3_df["status"] == "eligible"].copy()
    for cl_id, grp in el_df.groupby("cluster", sort=True):
        top3 = grp.sort_values(
            ["S_seminal_cohort_strict", "S_seminal_strict", "in_degree"],
            ascending=[False, False, False],
        ).head(3)
        for rank, row in enumerate(top3.itertuples(index=False), start=1):
            top3_cl_rows.append(
                {
                    "cluster": int(cl_id),
                    "cluster_name": getattr(row, "cluster_name", name_map.get(int(cl_id), "")),
                    "rank": rank,
                    "paper_id": row.paper_id,
                    "year": int(row.year),
                    "venue": row.venue,
                    "in_degree": int(row.in_degree),
                    "S_seminal_cohort_strict": float(row.S_seminal_cohort_strict) if np.isfinite(row.S_seminal_cohort_strict) else None,
                    "S_seminal_strict": float(row.S_seminal_strict),
                    "title": row.title,
                }
            )
    pd.DataFrame(top3_cl_rows).to_csv(tables_dir / "table5b_top3_per_cluster.csv", index=False)

    cq_rows = [{"group": "cohort_level", "label": k, "count": v} for k, v in diag["cohort_level_counts"].items()]
    cq_rows += [{"group": "quadrant_0.90", "label": k, "count": v} for k, v in diag["quadrant_counts"].items()]
    pd.DataFrame(cq_rows).to_csv(tables_dir / "table5c_cohort_and_quadrant.csv", index=False)

    # Table 6: Gold matrix
    g_rows = []
    for col, m in gold_res["tier1_global_eligible"]["metrics"].items():
        g_rows.append({"tier": "Tier1_ToT_global", "method": col, "n": m["n_gold_eval"], "primary_metric": "median_pct", "value": m["median_percentile"], "ci_lo": m["median_ci95"][0], "ci_hi": m["median_ci95"][1], "recall_100": m["recall_100"], "recall_500": m["recall_500"]})
    for col, m in gold_res["tier1_window_eligible"]["metrics"].items():
        g_rows.append({"tier": "Tier1_ToT_window", "method": col, "n": m["n_gold_eval"], "primary_metric": "median_pct", "value": m["median_percentile"], "ci_lo": m["median_ci95"][0], "ci_hi": m["median_ci95"][1], "recall_100": m["recall_100"], "recall_500": m["recall_500"]})
    for col, m in gold_res["tier2_window_eligible"]["metrics"].items():
        g_rows.append({"tier": "Tier2_Best_window", "method": col, "n": m["n_gold_eval"], "primary_metric": "median_within_year_pct", "value": m["median_percentile"], "ci_lo": m["median_ci95"][0], "ci_hi": m["median_ci95"][1], "recall_100": None, "recall_500": None})
    for col, m in gold_res["tier3_window_eligible"]["by_score"].items():
        if "macro_auc" in m:
            g_rows.append({"tier": "Tier3_Oral_vs_Poster_window", "method": col, "n": m["n_papers_eval"], "primary_metric": "macro_roc_auc", "value": m["macro_auc"], "ci_lo": m["macro_auc_ci95"][0], "ci_hi": m["macro_auc_ci95"][1], "recall_100": None, "recall_500": None})
    pd.DataFrame(g_rows).to_csv(tables_dir / "table6_gold_eval_summary.csv", index=False)

    # Table 7: Sensitivity
    s_rows = []
    for r in sens_res["k_sensitivity"]:
        s_rows.append({"sweep": "k_clusters", "setting": f"k={r['k_init']} (final={r['k_final']})", **r})
    for r in sens_res["w_auth_sensitivity"]:
        s_rows.append({"sweep": "w_auth", "setting": f"w_auth={r['w_auth']}", **r})
    for r in sens_res["foundation_signal_ablation"]:
        s_rows.append({"sweep": "foundation_ablation", "setting": r["variant"], **r})
    pd.DataFrame(s_rows).to_csv(tables_dir / "table7_sensitivity_analysis.csv", index=False)

    # Write SUMMARY_TABLES.md summarizing all 7 table groups
    ari = sens_res["ari_stability"]
    cq = report["cluster_quality"]
    md: List[str] = [
        f"# F3 Summary Tables (obs_year={diag['obs_year']})",
        "",
        "## Table 1: Dataset & Eligibility (In-Corpus Snapshot)",
        "| Item | Value |",
        "|---|---:|",
    ]
    for r in t1_rows:
        md.append(f"| {r['item']} | {r['value']:,} |")

    md += [
        "",
        "## Table 1b: Node & Edge Filtering Funnel (F0 -> obs_year=2025)",
        "| Stage | Count | Delta | Note |",
        "|---|---:|---:|---|",
    ]
    for r in t1b_rows:
        d_str = f"{r['delta']:+,}" if r["delta"] != 0 else "0"
        md.append(f"| {r['stage']} | {r['count']:,} | {d_str} | {r['note']} |")

    md += [
        "",
        f"## Table 2: Clusters (k_final={cq.get('k_final')}, silhouette_cosine={cq.get('silhouette_cosine', 0):.4f}, DB={cq.get('davies_bouldin', 0):.3f}, multi-seed ARI mean={ari['mean_ari']:.4f} [{ari['min_ari']:.4f}, {ari['max_ari']:.4f}])",
        "| Cluster | Final Name | n_corpus | n_eligible | Year Med | Top Keywords |",
        "|---:|---|---:|---:|---:|---|",
    ]
    for r in clusters_df.itertuples(index=False):
        nm = getattr(r, "final_name", "") or r.suggested_name
        kws = ", ".join(str(r.keywords).split(", ")[:6])
        md.append(f"| {int(r.cluster)} | {nm} | {int(r.n_corpus):,} | {int(r.n_eligible):,} | {r.year_median:.0f} | {kws} |")

    md += [
        "",
        "## Table 3: Edge Evidence (G_flow)",
        "| Metric | Count | Available | Coverage | Rate \| Avail |",
        "|---|---:|---:|---:|---:|",
    ]
    for r in ev_rows:
        md.append(f"| {r['metric']} | {r['count']:,} | {r['n_available']:,} | {100*r['coverage']:.2f}% | {100*r['rate_given_avail']:.2f}% |")

    md += [
        "",
        "## Table 4: Metric Summary & Age Bias rho(year) on Eligible Corpus",
        "| Metric | n | Mean | Median | P90 | P99 | Max | rho(year) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in ms_rows:
        rho_s = f"{r['rho_year']:+.4f}" if r["rho_year"] is not None else "n/a"
        md.append(
            f"| {r['metric']} | {r['n']:,} | {r['mean']:.4f} | {r['median']:.4f} | {r['p90']:.4f} | {r['p99']:.4f} | {r['max']:.4f} | {rho_s} |"
        )

    md += [
        "",
        "## Table 5: Cohort Levels, Quadrants (>= 0.90) & Top-10 Global Scores",
        "| Group | Label | Count |",
        "|---|---|---:|",
    ]
    for r in cq_rows:
        md.append(f"| {r['group']} | {r['label']} | {r['count']:,} |")

    md += [
        "",
        "### Top-10 by S_seminal_strict & S_window_strict",
        "| Score | Rank | Year | Venue | InDeg | Value | Title |",
        "|---|---:|---:|---|---:|---:|---|",
    ]
    for r in top10_rows:
        if r["score_col"] in ("S_seminal_strict", "S_window_strict"):
            md.append(f"| {r['score_col']} | {r['rank']} | {r['year']} | {r['venue']} | {r['in_degree']:,} | {r['score_value']:.4f} | {r['title']} |")

    md += [
        "",
        "## Table 6: 3-Tier Gold Evaluation Summary",
        "| Tier | Method | n | Metric | Value | 95% CI | R@100 | R@500 |",
        "|---|---|---:|---|---:|---|---:|---:|",
    ]
    for r in g_rows:
        r100 = f"{r['recall_100']:.3f}" if r["recall_100"] is not None else "N/A"
        r500 = f"{r['recall_500']:.3f}" if r["recall_500"] is not None else "N/A"
        md.append(f"| {r['tier']} | {r['method']} | {r['n']} | {r['primary_metric']} | {r['value']:.4f} | [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] | {r100} | {r500} |")

    md += [
        "",
        "## Table 7: Sensitivity Analysis (k, w_auth, Foundation Signal Ablation)",
        "| Sweep | Setting | rho_year(cohort) | T1 Med Pct (cohort) | T2 Med Pct (win) | T3 Macro AUC (win) |",
        "|---|---|---:|---:|---:|---:|",
    ]
    for r in s_rows:
        md.append(
            f"| {r['sweep']} | {r['setting']} | {r['rho_year_cohort']:+.4f} | {r['t1_med_pct_cohort']:.2f} | {r['t2_med_pct_window']:.2f} | {r['t3_macro_auc_window']:.4f} |"
        )

    (tables_dir / "SUMMARY_TABLES.md").write_text("\n".join(md), encoding="utf-8")


def _save_figures(
    fig_dir: Path,
    report: Dict[str, Any],
    f3_df: pd.DataFrame,
    clusters_df: pd.DataFrame,
) -> None:
    fig_dir.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"font.size": 10, "figure.dpi": 150})
    diag = report["diagnostics"]
    el = f3_df[f3_df["status"] == "eligible"].copy()

    # Fig 1: In-degree log-log distribution
    ind = f3_df["in_degree"].to_numpy(dtype=np.int64)
    pos_ind = ind[ind > 0]
    vals, cnts = np.unique(pos_ind, return_counts=True)
    ccdf = 1.0 - (np.cumsum(cnts) - cnts) / float(len(pos_ind))
    fig, ax = plt.subplots(figsize=(6.2, 4.3))
    ax.loglog(vals, ccdf, ".", alpha=0.65, markersize=4, color="#1f4e78")
    ax.axvline(5, color="#c0392b", linestyle="--", linewidth=1.2, label="Eligibility threshold (in_degree = 5)")
    ax.set_xlabel("In-degree (corpus citations, obs_year=2025)")
    ax.set_ylabel("P(In-degree >= x)")
    ax.set_title("In-Degree Complementary CDF (Log-Log, obs_year=2025)")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_indegree_loglog.png")
    plt.close(fig)

    # Fig 2: Age bias rho(year)
    rho_items = [(k, v) for k, v in diag["age_bias_rho"].items() if v is not None]
    rho_items.sort(key=lambda x: x[1])
    labels = [x[0] for x in rho_items]
    rvals = [x[1] for x in rho_items]
    colors = ["#2980b9" if v < 0 else "#d35400" for v in rvals]
    fig, ax = plt.subplots(figsize=(7.2, 4.8))
    ax.barh(labels, rvals, color=colors, alpha=0.85)
    ax.axvline(0.0, color="black", linewidth=0.9)
    ax.set_xlabel("Spearman rho(publication_year, metric)")
    ax.set_title("Age Bias Diagnostic: Spearman rho(year) on Eligible Papers (obs_year=2025)")
    for i, v in enumerate(rvals):
        ax.text(v + (0.015 if v >= 0 else -0.015), i, f"{v:+.3f}", va="center", ha="left" if v >= 0 else "right", fontsize=8)
    ax.set_xlim(min(rvals) - 0.14, max(rvals) + 0.14)
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_age_bias_rho.png")
    plt.close(fig)

    # Fig 3: Top-100 year distribution per score
    fig, ax = plt.subplots(figsize=(7.2, 4.5))
    bins = np.arange(2010, 2025) - 0.5
    for col, lbl, clr in (
        ("S_seminal_strict", "S_seminal (global)", "#1f4e78"),
        ("S_seminal_cohort_strict", "S_seminal_cohort (year x cluster)", "#27ae60"),
        ("S_window_strict", "S_window (5-year window)", "#e67e22"),
    ):
        top100 = f3_df.dropna(subset=[col]).sort_values(col, ascending=False).head(100)
        yrs = top100["year"].to_numpy()
        ax.hist(yrs, bins=bins, histtype="step", linewidth=2.0, label=f"{lbl} (med={int(np.median(yrs))})", color=clr)
    ax.set_xlabel("Publication Year")
    ax.set_ylabel("Count in Top-100")
    ax.set_title("Publication Year Distribution of Top-100 Papers by Score (obs_year=2025)")
    ax.set_xticks(range(2010, 2024))
    ax.legend()
    ax.grid(axis="y", linestyle=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_top100_year_dist.png")
    plt.close(fig)

    # Fig 4: Spearman correlation heatmap
    mat_df = pd.DataFrame(diag["spearman_matrix"]).astype(float)
    fig, ax = plt.subplots(figsize=(9.2, 7.6))
    sns.heatmap(mat_df, annot=True, fmt=".2f", cmap="RdBu_r", center=0.0, vmin=-1.0, vmax=1.0, ax=ax, annot_kws={"size": 7.5})
    ax.set_title("Spearman Correlation Matrix of F3 Metrics & Scores (Eligible Papers, 2025)")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_metric_spearman_heatmap.png")
    plt.close(fig)

    # Fig 5: Cluster sizes
    cl_s = clusters_df.sort_values("n_corpus", ascending=True)
    y_lbls = [f"C{int(r.cluster)}: {r.final_name or r.suggested_name}" for r in cl_s.itertuples(index=False)]
    fig, ax = plt.subplots(figsize=(8.6, 6.2))
    y_pos = np.arange(len(cl_s))
    ax.barh(y_pos, cl_s["n_corpus"], color="#bdc3c7", label="All corpus papers (year <= 2025)")
    ax.barh(y_pos, cl_s["n_eligible"], color="#2c7fb8", label="Eligible papers")
    ax.set_yticks(y_pos)
    ax.set_yticklabels(y_lbls, fontsize=8.5)
    ax.set_xlabel("Number of Papers")
    ax.set_title("Topic Cluster Sizes (k=20, fit on corpus abstract >= 50 chars, obs_year=2025)")
    ax.legend()
    ax.grid(axis="x", linestyle=":", alpha=0.4)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig5_cluster_sizes.png")
    plt.close(fig)

    # Fig 6: Edge signals coverage/positive rate and signal count distribution
    ev = report.get("edge_evidence_stats", {})
    sigs = ev.get("signals", {})
    n_pos_counts = ev.get("n_pos_counts", {})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.2))
    s_names = ["s1 (semantic pct)", "s2 (bib coupling)", "s3 (term adoption)"]
    s_keys = ["s1", "s2", "s3"]
    covs = [100.0 * sigs[k]["coverage"] for k in s_keys]
    posr = [100.0 * sigs[k]["pos_rate_given_avail"] for k in s_keys]
    x = np.arange(len(s_keys))
    ax1.bar(x - 0.18, covs, width=0.35, label="Coverage (%)", color="#7f8c8d")
    ax1.bar(x + 0.18, posr, width=0.35, label="Positive rate | avail (%)", color="#2980b9")
    ax1.set_xticks(x)
    ax1.set_xticklabels(s_names, fontsize=8.5)
    ax1.set_ylabel("Percentage (%)")
    ax1.set_title("Edge Signal Coverage & Positive Rate")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", linestyle=":", alpha=0.4)

    ks = ["0", "1", "2", "3"]
    cnts_k = [n_pos_counts.get(k, 0) for k in ks]
    tot_e = max(1, sum(cnts_k))
    pcts_k = [100.0 * c / tot_e for c in cnts_k]
    bar_clrs = ["#95a5a6", "#f39c12", "#27ae60", "#1e8449"]
    bars = ax2.bar([f"{k} signals" for k in ks], pcts_k, color=bar_clrs)
    ax2.set_ylabel("Share of G_flow Edges (%)")
    ax2.set_title("Distribution of Positive Signals per Edge (Strong >= 2)")
    for b, c, p in zip(bars, cnts_k, pcts_k):
        ax2.text(b.get_x() + b.get_width() / 2, p + 0.8, f"{p:.1f}%\n({c:,})", ha="center", va="bottom", fontsize=7.5)
    ax2.set_ylim(0, max(pcts_k) * 1.22)
    ax2.grid(axis="y", linestyle=":", alpha=0.4)

    fig.tight_layout()
    fig.savefig(fig_dir / "fig6_edge_signals_dist.png")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build frozen F3 handover package")
    parser.add_argument("--out-dir", default="artifacts/f3_final_2026-12-13")
    parser.add_argument("--run-log", default="artifacts/f3_run_final.log")
    args = parser.parse_args()

    out = Path(args.out_dir)
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    report = json.loads(Path("artifacts/f3_eval_report.json").read_text(encoding="utf-8"))
    gold_res = json.loads(Path("artifacts/f3_gold_eval/gold_eval_results.json").read_text(encoding="utf-8"))
    sens_res = json.loads(Path("artifacts/f3_cluster_analysis/cluster_and_sensitivity.json").read_text(encoding="utf-8"))
    f3_df = pd.read_parquet("data/processed/f3_scores_2025.parquet")
    clusters_df = pd.read_csv("artifacts/f3_clusters.csv")

    # Core snapshots
    shutil.copy2(args.run_log, out / "f3_run.log")
    shutil.copy2("src/f3_foundational.py", out / "f3_foundational.py")
    shutil.copy2("configs/config.yaml", out / "config_used.yaml")
    shutil.copy2("artifacts/f3_eval_report.json", out / "f3_eval_report.json")
    shutil.copy2("artifacts/f3_clusters.csv", out / "f3_clusters.csv")
    shutil.copy2("artifacts/cluster_assignments.csv", out / "cluster_assignments.csv")
    f3_df.to_csv(out / "f3_scores.csv", index=False)

    # Gold folder
    gold_out = out / "gold"
    gold_out.mkdir(parents=True, exist_ok=True)
    for fn in ("f3_tot_awards.csv", "f3_best_papers.csv", "f3_oral_vs_poster.csv"):
        shutil.copy2(Path("data/ground_truth") / fn, gold_out / fn)
    for fn in (
        "gold_eval_results.json",
        "gold_eval_summary.md",
        "gold_match_audit_tier1.csv",
        "gold_match_audit_tier2.csv",
        "gold_match_audit_tier3.csv",
    ):
        shutil.copy2(Path("artifacts/f3_gold_eval") / fn, gold_out / fn)

    # Audit folder (frozen, unlabelled)
    audit_out = out / "audit"
    audit_out.mkdir(parents=True, exist_ok=True)
    shutil.copy2("artifacts/f3_audit/edge_audit_sample.csv", audit_out / "edge_audit_sample.csv")
    shutil.copy2("artifacts/f3_audit/edge_audit_key.csv", audit_out / "edge_audit_key.csv")
    shutil.copy2("scripts/eval_f3_edge_audit.py", audit_out / "eval_f3_edge_audit.py")
    (audit_out / "AUDIT_README.md").write_text(
        "# F3 Manual Edge Audit (FROZEN — CHƯA CHẤM THỦ CÔNG)\n\n"
        "- `edge_audit_sample.csv`: 210 cạnh trộn ngẫu nhiên (70 strong, 70 mid, 70 weak), cả 2 bài có `abstract > 200` ký tự và `E15_n_avail_signals >= 2`.\n"
        "- `edge_audit_key.csv`: khóa phân tầng & tín hiệu ẩn (KHÔNG đưa cho người chấm trước khi chấm xong).\n"
        "- Nhãn hợp lệ điền vào cột `label`: `uses`, `extends`, `background`, `compare`, `unsure`.\n"
        "- Sau khi chấm trên bản sao của `edge_audit_sample.csv`, chạy:\n"
        "  `python eval_f3_edge_audit.py --sample <filled.csv> --key edge_audit_key.csv`\n",
        encoding="utf-8",
    )

    # Cluster naming validation sheet
    shutil.copy2("artifacts/f3_cluster_analysis/cluster_name_validation_sample.csv", out / "cluster_name_validation_sample.csv")
    shutil.copy2("artifacts/f3_cluster_analysis/cluster_and_sensitivity.json", out / "cluster_and_sensitivity.json")

    # Tables & Figures
    _save_tables(out / "tables", report, f3_df, clusters_df, gold_res, sens_res)
    _save_figures(out / "figures", report, f3_df, clusters_df)

    (out / "figures" / "FIGURES_INDEX.md").write_text(
        "# F3 Figures Index (obs_year=2025)\n\n"
        "1. `fig1_indegree_loglog.png` — Phân phối bậc vào (log-log CCDF) của các bài có >= 1 trích dẫn trong corpus tại `obs_year=2025` (nguồn: `f3_scores.csv`).\n"
        "2. `fig2_age_bias_rho.png` — Hệ số tương quan Spearman `rho(year)` trên tập eligible cho từng chỉ số thành phần (gồm `breadth`) và 3 điểm tổng hợp (nguồn: `f3_eval_report.json`).\n"
        "3. `fig3_top100_year_dist.png` — Phân bố năm xuất bản của Top-100 bài theo `S_seminal_strict`, `S_seminal_cohort_strict`, và `S_window_strict` (nguồn: `f3_scores.csv`).\n"
        "4. `fig4_metric_spearman_heatmap.png` — Ma trận tương quan Spearman giữa các chỉ số Authority, Foundation và điểm F3 trên tập eligible (nguồn: `f3_eval_report.json`).\n"
        "5. `fig5_cluster_sizes.png` — Quy mô 20 cụm chủ đề (`n_corpus` và `n_eligible`) kèm tên cụm đề xuất (nguồn: `f3_clusters.csv`).\n"
        "6. `fig6_edge_signals_dist.png` — Độ phủ và tỷ lệ dương tính của từng tín hiệu `s1/s2/s3` cùng phân bố số tín hiệu dương trên các cạnh `G_flow` (nguồn: `f3_eval_report.json`).\n",
        encoding="utf-8",
    )

    diag = report["diagnostics"]
    cs = diag["corpus_stats"]
    ev = report["edge_evidence_stats"]
    ari = sens_res["ari_stability"]

    (out / "README.md").write_text(
        "# F3 Final Handover Package (`f3_final_2026-12-13`)\n\n"
        "> **BẢN CHÍNH THỨC (OFFICIAL RUN):** Mọi số liệu trong báo cáo cuối lấy từ gói này (`obs_year = 2025`, `k = 20`, `longevity` chỉ tính trích dẫn sau năm xuất bản `yr[citing] > yr[cited]`, KMeans fit trên bài corpus có `abstract >= 50` ký tự).\n"
        "> **CẢNH BÁO:** KHÔNG sử dụng bất kỳ con số nào từ các log/parquet cũ chạy ở `obs_year = 2026` (2026 chưa đủ năm, thiếu NeurIPS 2026, và log cũ tính longevity gồm trích dẫn cùng năm).\n\n"
        "## 1. Phạm vi Dữ liệu & Embedding Thực tế trên Hệ thống Thống nhất (`F0->F5`)\n"
        f"- Tổng số bài trong đồ thị `nodes.parquet` (toàn bộ `in_corpus = True`): **130,680** (2010–2026); lát cắt chính thức `year <= 2025`: **{cs['n_nodes_snapshot']:,}** bài.\n"
        "- Lưu ý khác biệt với pipeline rời: workspace hiện tại không có tập `outside_papers` riêng trong `data/raw/`, do đó toàn bộ 130,680 đỉnh đều thuộc corpus chính thức (`in_corpus = True`).\n"
        "- Embedding 128 chiều tái sử dụng từ `data/processed/embeddings_specter128.npy` (tạo bởi `tfidf_svd` fallback ở F0 do môi trường thiếu PyTorch CUDA/sentence-transformers; không lưu file `.npy`/`.npz` nặng vào gói bàn giao).\n\n"
        "## 2. Bảng Tham số Chính thức (`config_used.yaml`)\n"
        "| Tham số | Giá trị |\n|---|---|\n"
        "| `obs_year` (`T_obs`) | `2025` (các mốc phụ: `2021`, `2023`) |\n"
        "| `k` (`n_clusters`) | `20` (fit trên `110,390` bài corpus có `abstract >= 50` ký tự) |\n"
        "| `min_age` / `min_citers` / `min_cohort` | `2` / `5` / `30` |\n"
        "| `window_years` (`W`) | `5` |\n"
        "| `w_auth` | `0.50` |\n"
        "| `authority_weights` | `in_deg=0.20, pagerank=0.35, hits=0.35, kcore=0.10` |\n"
        "| `foundation_weights` | `breadth=0.30, longevity=0.30, desc_3hop=0.20, credit_evidence=0.20` |\n"
        "| `survey_penalty` | `0.50` (`P_survey >= 0.50` hoặc regex + `out_degree >= 15`) |\n\n"
        "## 3. Trạng thái Các Hạng mục Thủ công Còn lại\n"
        "- **Audit 210 cạnh (`audit/`):** ĐÃ ĐÓNG BĂNG mẫu mù 210 cạnh (`70 strong / 70 mid / 70 weak`), **CHƯA CHẤM THỦ CÔNG** (`label` đang để trống). Trong báo cáo ghi rõ: *luật strong edge chưa được kiểm chứng thủ công và nằm ở mục việc tiếp theo*.\n"
        "- **Tên cụm (`f3_clusters.csv` & `cluster_name_validation_sample.csv`):** Đã điền tên đề xuất dạng `Lĩnh vực: chủ đề con` (<= 5 từ) vào cột `final_name` dựa trên gói 20 từ khóa + bài mẫu, sẵn sàng cho 2 thành viên chốt và chấm kiểm tra 20 bài/cụm trong `cluster_name_validation_sample.csv`.\n"
        f"- **Kiểm tra nhanh các mốc khóa:** `max_longevity_all = {int(diag['max_longevity_all'])}` (từ 2010 tới 2025 strictly-after), `year_x_cluster = {diag['cohort_level_counts'].get('year_x_cluster', 0):,}/{diag['n_eligible']:,}` ({100.0 * diag['cohort_level_counts'].get('year_x_cluster', 0) / max(1, diag['n_eligible']):.1f}%), `ARI mean = {ari['mean_ari']:.4f}`.\n",
        encoding="utf-8",
    )

    (out / "WRITING_NOTES.md").write_text(
        "# Ghi chú Giải thích cho Người Viết Báo cáo F3 (obs_year=2025)\n\n"
        "## 1. Câu hỏi Nghiên cứu & Phạm vi\n"
        "- F3 xếp hạng các bài báo **trong corpus chính thức** (8 venue AI/ML/CV, 2010–2025, `n=111,844` bài tại `obs_year=2025`; `2026` bị loại khỏi bản chốt do thiếu dữ liệu cuối năm như NeurIPS 2026).\n"
        "- Kết quả F3 là **ứng viên bài nền tảng (candidate foundational papers)** tại thời điểm quan sát `T`, không phải dự đoán tuyệt đối ảnh hưởng tương lai.\n\n"
        "## 2. Các Quyết định Thiết kế & Lý do\n"
        f"- `k = 20`: Fit trên `110,390` bài corpus có `abstract >= 50` ký tự, đạt tỷ lệ gán cohort mức `year x cluster` là **{100.0 * diag['cohort_level_counts'].get('year_x_cluster', 0) / max(1, diag['n_eligible']):.1f}%** ({diag['cohort_level_counts'].get('year_x_cluster', 0):,}/{diag['n_eligible']:,}), ARI đa seed = **{ari['mean_ari']:.4f}**; phân tích độ nhạy `k in {{10, 20, 30, 40}}` cho thấy kết luận chính ổn định.\n"
        f"- Định nghĩa `strong edge`: dùng đồng thuận >= 2/3 tín hiệu (`s1`, `s2`, `s3`) thay vì cộng trọng số mềm nhằm giữ tính diễn giải và tránh 1 tín hiệu nhiễu chi phối (tổng cạnh strong trên `G_flow` tại 2025: **{ev.get('n_is_strong_edge', 0):,}** / **{ev.get('n_edges_flow', 0):,}**, chiếm **{100.0 * ev.get('is_strong_edge_rate', 0.0):.2f}%**).\n"
        "- Ba điểm bổ sung nhau: `S_seminal` (tích lũy toàn cục), `S_seminal_cohort` (cân bằng tuổi trong `year x cluster`), `S_window` (tác động 5 năm đầu đời công bằng giữa các thế hệ).\n\n"
        "## 3. Định nghĩa Chính xác\n"
        "- `eligible` (global/cohort): `in_corpus == True`, `year > 0`, `obs_year - year >= 2`, `in_degree >= 5`.\n"
        "- `cohort` (3 mức): `year_x_cluster` nếu cỡ nhóm eligible >= 30; fallback `year_only` nếu tổng eligible của năm >= 30; còn lại `insufficient_cohort`.\n"
        "- `S_window_strict`: chỉ xét bài `year + 5 <= obs_year` (tức `year <= 2020` tại `obs_year=2025`) và `window_in_degree >= 5`, dùng đúng 5 chỉ số cửa sổ (`window_in_degree`, `strong_indeg_W`, `breadth_W`, `longevity_W`, `desc_3hop_W`), không gồm PageRank/HITS/k-core.\n"
        "- `quadrant`: phân theo ngưỡng điểm tuyệt đối `>= 0.90` trên `S_seminal_strict` và `S_seminal_cohort_strict` (không phải top 10% theo hạng).\n"
        "- Điều kiện hiệu lực: `s2` chỉ khả dụng khi cả hai bài có `has_refs == True`; `s1` dùng ngưỡng phân vị cosine `0.75` trong reference list; `s3` dùng Jaccard keyphrases `>= 0.10`.\n\n"
        "## 4. Hạn chế Đã biết (Số liệu Thực đo từ Bản chạy 2025)\n"
        f"- `silhouette_cosine = {report['cluster_quality'].get('silhouette_cosine', 0):.4f}` (thấp do các chủ đề ML/CV giao thoa liên tục trong không gian embedding).\n"
        f"- `k-core` có `rho(year) = {diag['age_bias_rho'].get('k_core', 0):+.3f}` (dương, thiên về bài mới trong lõi dày đặc).\n"
        f"- `breadth` có `rho(year) = {diag['age_bias_rho'].get('breadth', 0):+.3f}`.\n"
        f"- `desc_3hop == 0` xuất hiện ở **{100.0 * diag['pct_eligible_desc_zero']:.2f}%** bài eligible.\n"
        f"- `rho(year)` của `S_seminal_cohort_strict` = **{diag['age_bias_rho'].get('S_seminal_cohort_strict', 0):+.4f}** (gần 0 do chuẩn hóa phân vị trong từng cohort).\n"
        "- Tương quan `spearman(A_score_strict, F_score_strict)` = "
        f"**{diag['spearman_A_F']:.3f}**.\n"
        "- `in_degree` chỉ đếm trích dẫn nội bộ trong corpus (`in_corpus`).\n"
        "- Tầng 1 (ToT) có `n_gold` nhỏ (`47` bài) và không hoàn toàn độc lập với citation count; Tầng 2 (Best Paper) phản ánh công nhận sớm lúc xuất bản; Tầng 3 (Oral/Spotlight vs Poster) chịu hiệu ứng phơi bày (visibility bias).\n"
        "- Luật `strong edge` chưa được kiểm chứng bằng chấm tay 210 cạnh (mẫu audit đã đóng băng để chấm tiếp).\n\n"
        "## 5. Phần Nhóm Cần Bổ sung Thủ công vào Báo cáo\n"
        "- Mô tả chi tiết quy trình thu thập dữ liệu gốc (API Semantic Scholar / OpenAlex, danh sách 8 venue, khoảng năm, thành viên phụ trách).\n"
        "- Danh sách tài liệu tham khảo (`.bib`) và diễn giải học thuật cho kết quả 3 tầng Gold & độ nhạy.\n",
        encoding="utf-8",
    )
    print(f"Built complete F3 final handover package at {out}")


if __name__ == "__main__":
    main()
