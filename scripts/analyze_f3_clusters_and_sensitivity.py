"""Cluster stability (ARI), sensitivity analysis (k, w_auth, desc_3hop vs credit_evidence), and naming packet."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score, roc_auc_score
from sklearn.preprocessing import normalize

sys.path.insert(0, ".")
from src.f3_foundational import (
    _cluster_snapshot,
    _name_clusters_ctfidf,
    _pct_global,
    _pct_group,
    _safe_spearman,
    _weighted_mean_pct,
)
from src.utils.eval_utils import recall_at_k


def _recompute_scores(
    df: pd.DataFrame,
    clusters: np.ndarray,
    w_auth: float = 0.50,
    found_w: Optional[Dict[str, float]] = None,
    min_cohort: int = 30,
) -> pd.DataFrame:
    if found_w is None:
        found_w = {"breadth": 0.30, "longevity": 0.30, "desc_3hop": 0.20, "credit_evidence": 0.20}
    m = len(df)
    years = df["year"].to_numpy(dtype=np.int32)
    in_corpus = df["in_corpus"].to_numpy(dtype=bool)
    base = (df["status"] == "eligible").to_numpy() & in_corpus
    base_w = np.isfinite(df["S_window_strict"].to_numpy(dtype=np.float64)) & in_corpus

    in_deg = df["in_degree"].to_numpy(dtype=np.float64)
    pr = df["pagerank"].to_numpy(dtype=np.float64)
    hits = df["hits_authority"].to_numpy(dtype=np.float64)
    kc = df["k_core"].to_numpy(dtype=np.float64)
    br = df["breadth"].to_numpy(dtype=np.float64)
    lo = df["longevity"].to_numpy(dtype=np.float64)
    d3 = df["desc_3hop"].to_numpy(dtype=np.float64)
    ce = df["credit_evidence"].to_numpy(dtype=np.float64)

    a_wts = [0.20, 0.35, 0.35, 0.10]
    f_wts = [found_w["breadth"], found_w["longevity"], found_w["desc_3hop"], found_w["credit_evidence"]]

    a_strict = _weighted_mean_pct([_pct_global(x, base) for x in (in_deg, pr, hits, kc)], a_wts)
    f_strict = _weighted_mean_pct([_pct_global(x, base) for x in (br, lo, d3, ce)], f_wts)
    s_sem = np.where(base, w_auth * a_strict + (1.0 - w_auth) * f_strict, np.nan)

    has_year = years > 0
    cdf = pd.DataFrame({"y": years, "c": clusters, "b": base.astype(np.int32)})
    csize = np.nan_to_num(cdf.groupby(["y", "c"])["b"].transform("sum").to_numpy(dtype=np.float64))
    ysize = np.nan_to_num(cdf.groupby("y")["b"].transform("sum").to_numpy(dtype=np.float64))
    lvl1 = base & has_year & (clusters >= 0) & (csize >= min_cohort)
    lvl2 = base & has_year & (~lvl1) & (ysize >= min_cohort)

    def _comp(cols: List[np.ndarray], wts: List[float]) -> np.ndarray:
        s1 = _weighted_mean_pct([_pct_group(x, [years, clusters], base) for x in cols], wts)
        s2 = _weighted_mean_pct([_pct_group(x, years, base) for x in cols], wts)
        return np.where(lvl1, s1, np.where(lvl2, s2, np.nan))

    a_coh = _comp([in_deg, pr, hits, kc], a_wts)
    f_coh = _comp([br, lo, d3, ce], f_wts)
    s_coh = np.where(lvl1 | lvl2, w_auth * a_coh + (1.0 - w_auth) * f_coh, np.nan)

    cohort_level = np.where(lvl1, "year_x_cluster", np.where(lvl2, "year_only", np.where(base, "insufficient_cohort", "not_ranked")))

    win_in = df["window_in_degree"].to_numpy(dtype=np.float64)
    sw_in = df["strong_indeg_W"].to_numpy(dtype=np.float64)
    bw = df["breadth_W"].to_numpy(dtype=np.float64)
    lw = df["longevity_W"].to_numpy(dtype=np.float64)
    dw = df["desc_3hop_W"].to_numpy(dtype=np.float64)
    aw = _weighted_mean_pct([_pct_global(win_in, base_w), _pct_global(sw_in, base_w)], [0.5, 0.5])
    fw = _weighted_mean_pct([_pct_global(bw, base_w), _pct_global(lw, base_w), _pct_global(dw, base_w)], [1/3, 1/3, 1/3])
    s_win = np.where(base_w, w_auth * aw + (1.0 - w_auth) * fw, np.nan)

    out = pd.DataFrame(
        {
            "paper_id": df["paper_id"].astype(str),
            "year": years,
            "venue": df["venue"].astype(str),
            "cluster": clusters.astype(np.int32),
            "cohort_level": cohort_level,
            "A_score_strict": a_strict,
            "F_score_strict": f_strict,
            "S_seminal_strict": s_sem,
            "S_seminal_cohort_strict": s_coh,
            "S_window_strict": s_win,
            "_base": base,
            "_base_w": base_w,
        }
    )
    # Cohort sizes for year_x_cluster
    yxc_sizes = cdf.loc[lvl1].groupby(["y", "c"])["b"].sum().to_numpy(dtype=np.int64) if lvl1.any() else np.array([])
    out.attrs["pct_yxc"] = float(lvl1.sum() / max(int(base.sum()), 1))
    out.attrs["median_cohort_size"] = float(np.median(yxc_sizes)) if len(yxc_sizes) else 0.0
    return out


def _quick_gold_eval(
    sc_df: pd.DataFrame,
    p1: set[str],
    p2: set[str],
    oral_df: pd.DataFrame,
) -> Dict[str, Any]:
    base = sc_df["_base"].to_numpy()
    base_w = sc_df["_base_w"].to_numpy()
    yrs = sc_df["year"].to_numpy(dtype=np.float64)
    rho_sem = _safe_spearman(yrs[base], sc_df["S_seminal_strict"].to_numpy()[base])
    rho_coh = _safe_spearman(yrs[base], sc_df["S_seminal_cohort_strict"].to_numpy()[base])
    rho_win = _safe_spearman(yrs[base_w], sc_df["S_window_strict"].to_numpy()[base_w])
    rho_af = _safe_spearman(sc_df["A_score_strict"].to_numpy()[base], sc_df["F_score_strict"].to_numpy()[base])

    # Tier 1 on global eligible
    is_t1 = sc_df["paper_id"].isin(p1).to_numpy()
    sem_pct = 100.0 * pd.Series(np.where(base, sc_df["S_seminal_strict"], np.nan)).rank(ascending=True, pct=True)
    ranked_sem = sc_df.loc[base, ["paper_id", "S_seminal_strict"]].sort_values("S_seminal_strict", ascending=False)["paper_id"].tolist()
    t1_r100_sem = recall_at_k(ranked_sem, p1 & set(sc_df.loc[base, "paper_id"]), 100)
    t1_med_sem = float(np.nanmedian(sem_pct.to_numpy()[is_t1 & base]))

    lvl1 = base & (sc_df["cohort_level"] == "year_x_cluster").to_numpy()
    lvl2 = base & (sc_df["cohort_level"] == "year_only").to_numpy()
    coh_pct = pd.Series(np.nan, index=sc_df.index, dtype=np.float64)
    if lvl1.any():
        coh_pct.loc[lvl1] = 100.0 * pd.Series(np.where(lvl1, sc_df["S_seminal_cohort_strict"], np.nan), index=sc_df.index).groupby([sc_df["year"], sc_df["cluster"]]).rank(ascending=True, pct=True).loc[lvl1]
    if lvl2.any():
        coh_pct.loc[lvl2] = 100.0 * pd.Series(np.where(lvl2, sc_df["S_seminal_cohort_strict"], np.nan), index=sc_df.index).groupby(sc_df["year"]).rank(ascending=True, pct=True).loc[lvl2]
    t1_med_coh = float(np.nanmedian(coh_pct.to_numpy()[is_t1 & base]))

    # Tier 2 within-year pct on window eligible
    is_t2 = sc_df["paper_id"].isin(p2).to_numpy()
    win_yr_pct = 100.0 * pd.Series(np.where(base_w, sc_df["S_window_strict"], np.nan)).groupby(sc_df["year"]).rank(ascending=True, pct=True)
    t2_med_win = float(np.nanmedian(win_yr_pct.to_numpy()[is_t2 & base_w]))

    # Tier 3 macro AUC on window eligible
    pool_w = sc_df.loc[base_w, ["paper_id", "S_seminal_cohort_strict", "S_window_strict"]]
    m3 = oral_df.merge(pool_w, on="paper_id", how="inner")
    m3["y"] = m3["tier"].isin(["Oral", "Spotlight", "Highlight"]).astype(int)
    aucs_coh, aucs_win = [], []
    for _, grp in m3.groupby(["venue", "year"]):
        yt = grp["y"].to_numpy()
        if yt.sum() < 2 or (len(yt) - yt.sum()) < 2:
            continue
        aucs_coh.append(float(roc_auc_score(yt, grp["S_seminal_cohort_strict"].to_numpy())))
        aucs_win.append(float(roc_auc_score(yt, grp["S_window_strict"].to_numpy())))

    return {
        "rho_year_seminal": rho_sem,
        "rho_year_cohort": rho_coh,
        "rho_year_window": rho_win,
        "spearman_A_F": rho_af,
        "t1_r100_seminal": float(t1_r100_sem),
        "t1_med_pct_seminal": t1_med_sem,
        "t1_med_pct_cohort": t1_med_coh,
        "t2_med_pct_window": t2_med_win,
        "t3_macro_auc_cohort": float(np.mean(aucs_coh)) if aucs_coh else None,
        "t3_macro_auc_window": float(np.mean(aucs_win)) if aucs_win else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze F3 cluster stability, sensitivity, and naming packet")
    parser.add_argument("--scores", default="data/processed/f3_scores_2025.parquet")
    parser.add_argument("--nodes", default="data/processed/nodes.parquet")
    parser.add_argument("--embs", default="data/processed/embeddings_specter128.npy")
    parser.add_argument("--gt-dir", default="data/ground_truth")
    parser.add_argument("--out-dir", default="artifacts/f3_cluster_analysis")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gt_dir = Path(args.gt_dir)

    f3_df = pd.read_parquet(args.scores)
    obs_year = int(f3_df["obs_year"].iloc[0])
    nodes_df = pd.read_parquet(args.nodes)
    sub_nodes = nodes_df[nodes_df["year"] <= obs_year].sort_values("node_idx").reset_index(drop=True)
    assert len(sub_nodes) == len(f3_df) and (sub_nodes["node_idx"].to_numpy() == f3_df["node_idx"].to_numpy()).all()

    embs = np.load(args.embs)
    sub_embs = embs[sub_nodes["node_idx"].to_numpy(dtype=np.int64)]

    tot_df = pd.read_csv(gt_dir / "f3_tot_awards.csv")
    best_df = pd.read_csv(gt_dir / "f3_best_papers.csv")
    oral_df = pd.read_csv(gt_dir / "f3_oral_vs_poster.csv")
    oral_df = oral_df[oral_df["tier"].isin(["Oral", "Spotlight", "Highlight", "Poster"])].copy()
    p1 = set(tot_df["paper_id"].astype(str))
    p2 = set(best_df["paper_id"].astype(str))

    # 1. Multi-seed ARI stability (k=20)
    seeds = [42, 0, 1, 2, 3]
    seed_labels: List[np.ndarray] = []
    seed_infos: List[Dict[str, Any]] = []
    for s in seeds:
        cl, info = _cluster_snapshot(sub_nodes, sub_embs, n_clusters=20, min_cluster_size=10, seed=s, min_abstract_len=50, obs_year=obs_year)
        seed_labels.append(cl)
        info["seed"] = s
        seed_infos.append(info)

    ari_pairs = []
    for i in range(len(seeds)):
        for j in range(i + 1, len(seeds)):
            ari = float(adjusted_rand_score(seed_labels[i], seed_labels[j]))
            ari_pairs.append({"seed_a": seeds[i], "seed_b": seeds[j], "ari": ari})
    ari_vals = [p["ari"] for p in ari_pairs]
    ari_summary = {
        "seeds": seeds,
        "pairs": ari_pairs,
        "mean_ari": float(np.mean(ari_vals)),
        "std_ari": float(np.std(ari_vals)),
        "min_ari": float(np.min(ari_vals)),
        "max_ari": float(np.max(ari_vals)),
        "per_seed_quality": seed_infos,
    }

    # 2. Closest centroid pairs on official clusters (seed=42)
    clusters_42 = f3_df["cluster"].to_numpy(dtype=np.int32)
    k_final = int(clusters_42.max()) + 1
    e_norm = normalize(np.nan_to_num(sub_embs.astype(np.float32), nan=0.0), norm="l2")
    centroids = []
    for c in range(k_final):
        m_c = clusters_42 == c
        cen = e_norm[m_c].mean(axis=0)
        cen /= float(np.linalg.norm(cen)) + 1e-12
        centroids.append(cen)
    cent_mat = np.vstack(centroids)
    sim_mat = cent_mat @ cent_mat.T
    pair_sims = []
    for i in range(k_final):
        for j in range(i + 1, k_final):
            pair_sims.append({"cluster_a": i, "cluster_b": j, "cosine_sim": float(sim_mat[i, j])})
    pair_sims.sort(key=lambda x: -x["cosine_sim"])

    # 3. Sensitivity: k in [10, 20, 30, 40]
    k_sens = []
    for k_val in (10, 20, 30, 40):
        cl_k = clusters_42 if k_val == 20 else _cluster_snapshot(sub_nodes, sub_embs, n_clusters=k_val, min_cluster_size=10, seed=42, min_abstract_len=50, obs_year=obs_year)[0]
        info_k = seed_infos[0] if k_val == 20 else _cluster_snapshot(sub_nodes, sub_embs, n_clusters=k_val, min_cluster_size=10, seed=42, min_abstract_len=50, obs_year=obs_year)[1]
        sc_k = _recompute_scores(f3_df, cl_k, w_auth=0.50)
        ev_k = _quick_gold_eval(sc_k, p1, p2, oral_df)
        k_sens.append(
            {
                "k_init": k_val,
                "k_final": int(cl_k.max()) + 1,
                "silhouette_cosine": info_k.get("silhouette_cosine"),
                "davies_bouldin": info_k.get("davies_bouldin"),
                "pct_year_x_cluster": sc_k.attrs["pct_yxc"],
                "median_cohort_size": sc_k.attrs["median_cohort_size"],
                **ev_k,
            }
        )

    # 4. Sensitivity: w_auth in [0.3, 0.5, 0.7]
    w_sens = []
    for wa in (0.30, 0.50, 0.70):
        sc_w = _recompute_scores(f3_df, clusters_42, w_auth=wa)
        ev_w = _quick_gold_eval(sc_w, p1, p2, oral_df)
        w_sens.append({"w_auth": wa, **ev_w})

    # 5. Foundation ablation: desc_3hop vs credit_evidence
    sig_sens = []
    for label, fw in (
        ("default (0.20 desc + 0.20 credit)", {"breadth": 0.30, "longevity": 0.30, "desc_3hop": 0.20, "credit_evidence": 0.20}),
        ("desc_3hop_only (0.40 desc + 0.00 credit)", {"breadth": 0.30, "longevity": 0.30, "desc_3hop": 0.40, "credit_evidence": 0.00}),
        ("credit_evidence_only (0.00 desc + 0.40 credit)", {"breadth": 0.30, "longevity": 0.30, "desc_3hop": 0.00, "credit_evidence": 0.40}),
    ):
        sc_s = _recompute_scores(f3_df, clusters_42, w_auth=0.50, found_w=fw)
        ev_s = _quick_gold_eval(sc_s, p1, p2, oral_df)
        sig_sens.append({"variant": label, **ev_s})

    sens_report = {
        "obs_year": obs_year,
        "ari_stability": ari_summary,
        "top10_closest_centroid_pairs": pair_sims[:10],
        "k_sensitivity": k_sens,
        "w_auth_sensitivity": w_sens,
        "foundation_signal_ablation": sig_sens,
    }
    (out_dir / "cluster_and_sensitivity.json").write_text(json.dumps(sens_report, indent=2, ensure_ascii=False), encoding="utf-8")

    # 6. Build cluster naming packet (20 keywords, 10 centroid, 10 random, 10 most-cited, venue/year)
    in_corpus = f3_df["in_corpus"].to_numpy(dtype=bool)
    el_mask = (f3_df["status"] == "eligible").to_numpy()
    cl_tab20 = _name_clusters_ctfidf(
        sub_nodes=sub_nodes,
        clusters=clusters_42,
        sub_embs=sub_embs,
        s_seminal_strict=f3_df["S_seminal_strict"].to_numpy(dtype=np.float64),
        top_terms=20,
        in_corpus=in_corpus,
        eligible_mask=el_mask,
    )
    kw_map = dict(zip(cl_tab20["cluster"], cl_tab20["keywords"]))

    packet = []
    md_lines = [f"# Cluster Naming Packet (obs_year={obs_year}, k_final={k_final})", ""]
    val_rows = []
    rng_rand = np.random.default_rng(42)
    rng_val = np.random.default_rng(123)

    for c in range(k_final):
        m_c = np.where(clusters_42 == c)[0]
        m_corp = np.where((clusters_42 == c) & in_corpus)[0]
        yrs = sub_nodes.loc[m_c, "year"].to_numpy(dtype=np.int32)
        q25, q50, q75 = np.percentile(yrs, [25, 50, 75])
        vc = sub_nodes.loc[m_c, "venue"].value_counts().head(5)
        top_venues = [{"venue": str(v), "count": int(cnt), "pct": float(100.0 * cnt / len(m_c))} for v, cnt in vc.items()]

        sims_c = e_norm[m_c] @ cent_mat[c]
        near_idx = m_c[np.argsort(-sims_c)[:10]]
        rand_idx = rng_rand.choice(m_corp, size=min(10, len(m_corp)), replace=False)
        cited_idx = m_c[np.argsort(-f3_df["in_degree"].to_numpy()[m_c])[:10]]

        def _fmt_rows(idxs: np.ndarray) -> List[Dict[str, Any]]:
            return [
                {
                    "paper_id": str(sub_nodes.at[i, "paper_id"]),
                    "year": int(sub_nodes.at[i, "year"]),
                    "venue": str(sub_nodes.at[i, "venue"]),
                    "in_degree": int(f3_df.at[i, "in_degree"]),
                    "title": str(sub_nodes.at[i, "title"]),
                }
                for i in idxs
            ]

        p_obj = {
            "cluster": c,
            "size": int(len(m_c)),
            "n_corpus": int(len(m_corp)),
            "n_eligible": int(el_mask[m_c].sum()),
            "year_median": float(q50),
            "year_iqr": [float(q25), float(q75)],
            "keywords_top20": str(kw_map.get(c, "")),
            "top5_venues": top_venues,
            "centroid_top10": _fmt_rows(near_idx),
            "random_10": _fmt_rows(rand_idx),
            "top_cited_10": _fmt_rows(cited_idx),
        }
        packet.append(p_obj)

        md_lines.append(f"## Cluster {c} (size={len(m_c)}, n_corpus={len(m_corp)}, n_eligible={int(el_mask[m_c].sum())}, year_med={q50:.0f} [{q25:.0f}-{q75:.0f}])")
        md_lines.append(f"- **Top 20 keywords:** {p_obj['keywords_top20']}")
        md_lines.append("- **Top venues:** " + ", ".join(f"{v['venue']} ({v['pct']:.1f}%)" for v in top_venues))
        md_lines.append("- **10 centroid-nearest:**")
        for r in p_obj["centroid_top10"]:
            md_lines.append(f"  - [{r['year']} {r['venue']}] {r['title']}")
        md_lines.append("- **10 random:**")
        for r in p_obj["random_10"]:
            md_lines.append(f"  - [{r['year']} {r['venue']}] {r['title']}")
        md_lines.append("- **10 most-cited:**")
        for r in p_obj["top_cited_10"]:
            md_lines.append(f"  - [{r['year']} {r['venue']}, indeg={r['in_degree']}] {r['title']}")
        md_lines.append("")

        # 20 random corpus papers per cluster for human name-accuracy validation
        val_idx = rng_val.choice(m_corp, size=min(20, len(m_corp)), replace=False)
        for i in val_idx:
            abs_txt = str(sub_nodes.at[i, "abstract"] or "").strip().replace("\n", " ")
            val_rows.append(
                {
                    "cluster": c,
                    "final_name": "",
                    "paper_id": str(sub_nodes.at[i, "paper_id"]),
                    "year": int(sub_nodes.at[i, "year"]),
                    "venue": str(sub_nodes.at[i, "venue"]),
                    "title": str(sub_nodes.at[i, "title"]),
                    "abstract_snippet": abs_txt[:240],
                    "matches_cluster_name": "",
                }
            )

    (out_dir / "cluster_naming_packet.json").write_text(json.dumps(packet, indent=2, ensure_ascii=False), encoding="utf-8")
    (out_dir / "cluster_naming_packet.md").write_text("\n".join(md_lines), encoding="utf-8")
    pd.DataFrame(val_rows).to_csv(out_dir / "cluster_name_validation_sample.csv", index=False)
    print(f"Saved cluster stability, sensitivity, naming packet, and validation sample to {out_dir}")
    print(f"ARI mean={ari_summary['mean_ari']:.4f} (min={ari_summary['min_ari']:.4f}, max={ari_summary['max_ari']:.4f})")


if __name__ == "__main__":
    main()
