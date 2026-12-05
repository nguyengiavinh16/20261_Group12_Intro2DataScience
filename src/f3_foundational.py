"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Thước đo công trình nền tảng & dự báo ảnh hưởng tương lai" (Giai đoạn F3).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Có những bài báo được nhắc tên rất nhiều chỉ vì nó mới ra hoặc dễ dùng,
    nhưng lại có những bài báo là "viên gạch nền móng" khai sinh cả một hướng
    nghiên cứu (ví dụ bài Transformer năm 2017). Làm sao phân biệt hai loại này?
    File này chấm điểm mọi bài báo theo 2 nhóm tiêu chí dễ hiểu:
    1. **Uy tín (Authority - `A_score`):** Bài này có được nhiều bài báo uy tín
       khác trích dẫn không? (dựa vào số lượt trích dẫn, PageRank, HITS, K-core).
    2. **Tính nền tảng (Foundation - `F_score`):**
       - *Độ lan tỏa (`breadth`):* Có nhiều hội nghị/lĩnh vực khác nhau trích dẫn không?
       - *Tuổi thọ (`longevity`):* Bài này sống bền nhiều năm sau khi ra mắt không?
       - *Con cháu trực hệ (`desc_3hop`):* Có bao nhiêu bài báo kế thừa nối tiếp
         trong 3 đời trên đồ thị cạnh mạnh `G_core`?
       - *Bằng chứng kế thừa (`credit_evidence`):* Tổng điểm `w_salience` từ F1
         (khắc phục lỗi 20.1% bài có `desc_3hop = 0`).

    ĐẶC BIỆT QUAN TRỌNG:
    - File này hỗ trợ tham số **mốc thời gian `obs_year = T`** (chạy riêng cho năm
      2021, 2023, 2026) để các tác vụ F4 và F5 không bao giờ nhìn trộm tương lai.
    - Cung cấp bộ kiểm định **Ground Truth 3 tầng**: Test-of-Time Awards (Tầng 1),
      Best Papers (Tầng 2), và Oral/Highlight vs. Poster bằng ROC-AUC + Mann-Whitney U
      (Tầng 3).
    - Bổ sung **nhánh Machine Learning dự báo tương lai (2021 -> 2024)** dùng
      LightGBM Huber Regressor và LambdaMART để đối chứng với công thức thủ công.

ĐẦU VÀO (Input):
    - `nodes.parquet`, `edges_cite.parquet`, `edges_flow.parquet` (từ F0).
    - `f1_node_oof.parquet`, `f1_edge_oof.parquet` (từ F1).
    - (Tùy chọn) `data/ground_truth/f3_tot_awards.csv`, `f3_best_papers.csv`,
      `f3_oral_vs_poster.csv`.

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Cắt lát đồ thị tại từng mốc năm `T` trong `[2021, 2023, 2026]`.
    2. Tính `Authority` và `Foundation`, quy đổi sang phân vị [0, 1], loại bỏ
       thiên lệch bài Survey nhờ `P_survey` từ F1.
    3. Xuất `S_seminal`, `S_seminal_cohort` (so trong cùng năm sinh), và `S_window`
       (ảnh hưởng sớm trong 5 năm đầu).
    4. Chạy kiểm định Ground Truth 3 tầng và huấn luyện nhánh ML dự báo 2021 -> 2024.

ĐẦU RA (Output) - Lưu tại `data/processed/`:
    - `f3_scores_2021.parquet`, `f3_scores_2023.parquet`, `f3_scores_2026.parquet`.
    - `artifacts/f3_eval_report.json`: kết quả kiểm định 3 tầng & so sánh ML.

CÁCH CHẠY NHANH:
    python src/f3_foundational.py --config configs/config.yaml
================================================================================
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict, deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.utils.config_loader import ensure_dirs, load_config, set_seed, setup_logging
from src.utils.eval_utils import (
    evaluate_roc_and_mannwhitney,
    mean_percentile_rank,
    mrr_score,
    ndcg_at_k,
    recall_at_k,
)
from src.utils.graph_utils import (
    build_csr_adjacency,
    compute_hits_authority_csr,
    compute_kcore_undirected,
    compute_pagerank_csr,
    filter_graph_by_year,
)
from src.utils.text_utils import is_survey_title_regex

LOGGER = setup_logging()


def _percentile_01(values: np.ndarray) -> np.ndarray:
    """Chuyển vector giá trị bất kỳ thành thứ hạng phân vị trong đoạn [0, 1]."""
    n = len(values)
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    if n == 1:
        return np.ones(1, dtype=np.float32)
    ranks = pd.Series(values).rank(method="average").to_numpy(dtype=np.float64)
    return ((ranks - 1.0) / float(n - 1)).astype(np.float32)


def _compute_descendants_3hop(n_nodes: int, core_src: np.ndarray, core_dst: np.ndarray) -> np.ndarray:
    """Đếm số lượng hậu duệ phân biệt trong phạm vi 3 bước trên đồ thị cạnh mạnh G_core."""
    adj: List[List[int]] = [[] for _ in range(n_nodes)]
    for u, v in zip(core_src, core_dst):
        adj[int(u)].append(int(v))

    counts = np.zeros(n_nodes, dtype=np.int32)
    for start in range(n_nodes):
        if not adj[start]:
            continue
        visited: set[int] = set()
        q: deque[Tuple[int, int]] = deque([(start, 0)])
        while q:
            curr, depth = q.popleft()
            if depth >= 3:
                continue
            for nxt in adj[curr]:
                if nxt != start and nxt not in visited:
                    visited.add(nxt)
                    q.append((nxt, depth + 1))
        counts[start] = len(visited)
    return counts


def compute_f3_scores(
    nodes_df: pd.DataFrame,
    edges_cite_df: pd.DataFrame,
    edges_flow_df: pd.DataFrame,
    f1_node_df: pd.DataFrame,
    f1_edge_df: pd.DataFrame,
    obs_year: int,
    cfg: Dict[str, Any],
    use_kcore_override: Optional[bool] = None,
) -> pd.DataFrame:
    """
    Tính toàn bộ chỉ số Authority + Foundation tại lát cắt thời gian `obs_year = T`.
    Đảm bảo KHÔNG sử dụng bất kỳ bài báo hoặc cạnh nào có `year > obs_year`.
    """
    f3_cfg = cfg["f3"]
    auth_w = f3_cfg["authority_weights"]
    found_w = f3_cfg["foundation_weights"]
    use_kcore = bool(f3_cfg.get("use_kcore", True)) if use_kcore_override is None else use_kcore_override
    window_years = int(f3_cfg.get("window_years", 5))
    survey_p_thresh = float(f3_cfg.get("survey_prob_thresh", 0.50))
    survey_min_out = int(f3_cfg.get("survey_min_out_deg", 15))

    sub_nodes, sub_cite = filter_graph_by_year(nodes_df, edges_cite_df, obs_year, "src_idx", "dst_idx", "node_idx")
    _, sub_flow = filter_graph_by_year(nodes_df, edges_flow_df, obs_year, "src_idx", "dst_idx", "node_idx")

    # Ánh xạ lại chỉ số cục bộ 0..M-1 để các phép tính ma trận thưa gọn nhẹ
    sub_nodes = sub_nodes.sort_values("node_idx").reset_index(drop=True)
    m = len(sub_nodes)
    orig_to_local = {int(orig): i for i, orig in enumerate(sub_nodes["node_idx"])}

    cite_src = sub_cite["src_idx"].map(orig_to_local).to_numpy(dtype=np.int64)
    cite_dst = sub_cite["dst_idx"].map(orig_to_local).to_numpy(dtype=np.int64)
    flow_src = sub_flow["src_idx"].map(orig_to_local).to_numpy(dtype=np.int64)
    flow_dst = sub_flow["dst_idx"].map(orig_to_local).to_numpy(dtype=np.int64)

    adj_cite = build_csr_adjacency(m, cite_src, cite_dst)
    in_degree = np.asarray(adj_cite.sum(axis=0)).ravel().astype(np.int32)
    out_degree_cite = np.asarray(adj_cite.sum(axis=1)).ravel().astype(np.int32)
    pagerank = compute_pagerank_csr(adj_cite, alpha=0.85, max_iter=50)
    hits_auth, _ = compute_hits_authority_csr(adj_cite, max_iter=30)
    k_core = compute_kcore_undirected(m, cite_src, cite_dst) if use_kcore else np.zeros(m, dtype=np.int32)

    # Nhóm Authority
    w_in = float(auth_w.get("in_deg", 0.20))
    w_pr = float(auth_w.get("pagerank", 0.35))
    w_hits = float(auth_w.get("hits", 0.35))
    w_kc = float(auth_w.get("kcore", 0.10)) if use_kcore else 0.0
    denom_a = max(1e-9, w_in + w_pr + w_hits + w_kc)
    a_score = (
        w_in * _percentile_01(np.log1p(in_degree))
        + w_pr * _percentile_01(pagerank)
        + w_hits * _percentile_01(hits_auth)
        + w_kc * _percentile_01(k_core)
    ) / denom_a

    # Nhóm Foundation: Breadth, Longevity, Desc_3hop, Credit_Evidence
    years_local = sub_nodes["year"].to_numpy(dtype=np.int32)
    venues_local = sub_nodes["venue"].astype(str).tolist()

    # Nối thông tin F1
    f1_node_map = f1_node_df.set_index("node_idx")["P_survey_oof"].to_dict()
    p_survey_local = np.array([float(f1_node_map.get(int(oid), 0.0)) for oid in sub_nodes["node_idx"]], dtype=np.float32)

    f1_edge_sub = sub_flow.merge(
        f1_edge_df[["src_idx", "dst_idx", "w_salience_oof", "is_strong_edge"]],
        on=["src_idx", "dst_idx"],
        how="left",
    )
    f1_edge_sub["w_salience_oof"] = f1_edge_sub["w_salience_oof"].fillna(0.20)
    f1_edge_sub["is_strong_edge"] = f1_edge_sub["is_strong_edge"].fillna(False)

    citing_venues: List[set[str]] = [set() for _ in range(m)]
    max_citing_year = years_local.copy()
    window_in_deg = np.zeros(m, dtype=np.int32)

    for s_loc, d_loc in zip(cite_src, cite_dst):
        # s_loc (bài mới) trích dẫn d_loc (bài cũ)
        citing_venues[d_loc].add(venues_local[s_loc])
        if years_local[s_loc] > max_citing_year[d_loc]:
            max_citing_year[d_loc] = years_local[s_loc]
        if years_local[s_loc] <= years_local[d_loc] + window_years:
            window_in_deg[d_loc] += 1

    breadth = np.array([len(v) for v in citing_venues], dtype=np.float32)
    longevity = np.maximum(0, max_citing_year - years_local).astype(np.float32)

    # Credit Evidence từ F1 (tổng w_salience_oof trên các cạnh đi ra từ bài cũ)
    credit_evidence = np.zeros(m, dtype=np.float32)
    for orig_u, w_val in zip(f1_edge_sub["src_idx"], f1_edge_sub["w_salience_oof"]):
        u_loc = orig_to_local.get(int(orig_u))
        if u_loc is not None:
            credit_evidence[u_loc] += float(w_val)

    # Desc_3hop trên đồ thị cạnh mạnh G_core
    core_mask = f1_edge_sub["is_strong_edge"].to_numpy(dtype=bool)
    core_src_local = f1_edge_sub.loc[core_mask, "src_idx"].map(orig_to_local).to_numpy(dtype=np.int64)
    core_dst_local = f1_edge_sub.loc[core_mask, "dst_idx"].map(orig_to_local).to_numpy(dtype=np.int64)
    desc_3hop = _compute_descendants_3hop(m, core_src_local, core_dst_local)

    w_br = float(found_w.get("breadth", 0.30))
    w_lo = float(found_w.get("longevity", 0.30))
    w_d3 = float(found_w.get("desc_3hop", 0.20))
    w_ce = float(found_w.get("credit_evidence", 0.20))
    denom_f = max(1e-9, w_br + w_lo + w_d3 + w_ce)
    f_score = (
        w_br * _percentile_01(breadth)
        + w_lo * _percentile_01(longevity)
        + w_d3 * _percentile_01(np.log1p(desc_3hop))
        + w_ce * _percentile_01(np.log1p(credit_evidence))
    ) / denom_f

    is_survey = np.array(
        [
            bool((p_survey_local[i] >= survey_p_thresh) or (is_survey_title_regex(t) and out_degree_cite[i] >= survey_min_out))
            for i, t in enumerate(sub_nodes["title"])
        ],
        dtype=bool,
    )

    s_seminal = (0.50 * a_score + 0.50 * f_score).astype(np.float32)
    # Phạt nhẹ bài Survey để không chiếm top đầu Seminal Research Papers
    s_seminal = np.where(is_survey, s_seminal * 0.50, s_seminal).astype(np.float32)

    out_df = pd.DataFrame(
        {
            "node_idx": sub_nodes["node_idx"].to_numpy(dtype=np.int64),
            "paper_id": sub_nodes["paper_id"].astype(str),
            "title": sub_nodes["title"].astype(str),
            "norm_title": sub_nodes["norm_title"].astype(str),
            "year": years_local,
            "venue": venues_local,
            "obs_year": int(obs_year),
            "is_survey": is_survey,
            "in_degree": in_degree,
            "out_degree": out_degree_cite,
            "window_in_degree": window_in_deg,
            "pagerank": pagerank,
            "hits_authority": hits_auth,
            "k_core": k_core,
            "breadth": breadth,
            "longevity": longevity,
            "desc_3hop": desc_3hop,
            "credit_evidence": credit_evidence,
            "A_score": a_score,
            "F_score": f_score,
            "S_seminal": s_seminal,
        }
    )

    # Chuẩn hóa S_seminal_cohort trong từng nhóm năm xuất bản (Cohort)
    out_df["S_seminal_cohort"] = (
        out_df.groupby("year")["S_seminal"]
        .transform(lambda s: pd.Series(_percentile_01(s.to_numpy(dtype=np.float32)), index=s.index))
        .astype(np.float32)
    )
    # S_window: 5-year early impact kết hợp chất lượng nội tại A+F trong cùng năm sinh
    win_raw = 0.60 * _percentile_01(np.log1p(window_in_deg)) + 0.40 * out_df["S_seminal_cohort"].to_numpy(dtype=np.float32)
    out_df["S_window"] = np.where(is_survey, win_raw * 0.50, win_raw).astype(np.float32)
    return out_df


def evaluate_tier1_tot(f3_df: pd.DataFrame, tot_df: pd.DataFrame) -> Dict[str, Any]:
    """Đánh giá Ground Truth Tầng 1: Test-of-Time Awards (Recall@K, MRR, Mean Percentile)."""
    if len(tot_df) == 0:
        return {"status": "empty_template"}
    matched = tot_df.merge(f3_df[["norm_title", "paper_id"]], on="norm_title", how="inner")
    gold_ids = set(matched["paper_id"].astype(str).tolist())
    if not gold_ids:
        return {"status": "no_matches"}

    out: Dict[str, Any] = {"status": "evaluated", "n_gold_matched": len(gold_ids)}
    for col in ("S_seminal", "S_seminal_cohort", "in_degree", "pagerank"):
        ranked = f3_df.sort_values(col, ascending=False)["paper_id"].astype(str).tolist()
        mask = f3_df["paper_id"].astype(str).isin(gold_ids).to_numpy()
        out[col] = {
            "recall_100": recall_at_k(ranked, gold_ids, 100),
            "recall_500": recall_at_k(ranked, gold_ids, 500),
            "mrr": mrr_score(ranked, gold_ids),
            "mean_percentile": mean_percentile_rank(f3_df[col].to_numpy(dtype=np.float64), mask),
        }
    return out


def evaluate_tier2_best_papers(f3_df: pd.DataFrame, best_df: pd.DataFrame) -> Dict[str, Any]:
    """Đánh giá Ground Truth Tầng 2: Best/Outstanding Papers trên S_window."""
    if len(best_df) == 0:
        return {"status": "empty_template"}
    matched = best_df.merge(f3_df[["norm_title", "paper_id", "year"]], on=["norm_title", "year"], how="inner")
    gold_ids = set(matched["paper_id"].astype(str).tolist())
    if not gold_ids:
        return {"status": "no_matches"}

    rel_map = {pid: 1.0 for pid in gold_ids}
    out: Dict[str, Any] = {"status": "evaluated", "n_gold_matched": len(gold_ids)}
    for col in ("S_window", "in_degree", "pagerank"):
        ranked = f3_df.sort_values(col, ascending=False)["paper_id"].astype(str).tolist()
        mask = f3_df["paper_id"].astype(str).isin(gold_ids).to_numpy()
        out[col] = {
            "ndcg_20": ndcg_at_k(ranked, rel_map, 20),
            "recall_50": recall_at_k(ranked, gold_ids, 50),
            "mean_percentile": mean_percentile_rank(f3_df[col].to_numpy(dtype=np.float64), mask),
        }
    return out


def evaluate_tier3_oral_vs_poster(
    f3_df: pd.DataFrame,
    oral_poster_df: pd.DataFrame,
    score_col: str = "S_window",
) -> Dict[str, Any]:
    """
    Đánh giá Ground Truth Tầng 3: Oral/Highlight/Spotlight vs. Poster theo từng (venue, year).
    KHÔNG dùng Precision@K toàn cục; dùng ROC-AUC và Mann-Whitney U test.
    """
    if len(oral_poster_df) == 0:
        return {"status": "empty_template"}
    merged = oral_poster_df.merge(
        f3_df[["norm_title", "year", score_col, "in_degree", "pagerank"]],
        on=["norm_title", "year"],
        how="inner",
    )
    if len(merged) == 0:
        return {"status": "no_matches"}

    rows = []
    for (venue, year), grp in merged.groupby(["venue", "year"]):
        y_true = grp["tier"].isin(["Oral", "Highlight", "Spotlight"]).astype(int).to_numpy()
        if y_true.sum() < 2 or (len(y_true) - y_true.sum()) < 2:
            continue
        m_f3 = evaluate_roc_and_mannwhitney(y_true, grp[score_col].to_numpy())
        m_in = evaluate_roc_and_mannwhitney(y_true, grp["in_degree"].to_numpy())
        m_pr = evaluate_roc_and_mannwhitney(y_true, grp["pagerank"].to_numpy())
        rows.append(
            {
                "venue": str(venue),
                "year": int(year),
                "n_oral": int(y_true.sum()),
                "n_poster": int(len(y_true) - y_true.sum()),
                "auc_F3": m_f3["roc_auc"],
                "p_value_F3": m_f3["p_value"],
                "auc_InDeg": m_in["roc_auc"],
                "auc_PageRank": m_pr["roc_auc"],
            }
        )
    if not rows:
        return {"status": "insufficient_group_samples"}
    return {"status": "evaluated", "groups": rows}


def train_future_growth_models(
    f3_base_df: pd.DataFrame,
    edges_cite_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    base_year: int,
    target_year: int,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Nhánh Machine Learning dự báo tăng trưởng trích dẫn tương lai (`T -> T+3`):
    - LightGBM Huber Regressor dự đoán `log(1 + Cit_target) - log(1 + Cit_base)`
    - LightGBM LambdaMART xếp hạng Top-5% bài báo đột phá tại `target_year`.
    """
    if len(f3_base_df) < 15:
        return {"status": "insufficient_samples"}

    valid_target_nodes = set(nodes_df.loc[nodes_df["year"] <= target_year, "node_idx"].tolist())
    sub_cite_t = edges_cite_df[
        edges_cite_df["src_idx"].isin(valid_target_nodes) & edges_cite_df["dst_idx"].isin(valid_target_nodes)
    ]
    cit_target_map = sub_cite_t["dst_idx"].value_counts().to_dict()

    df = f3_base_df.copy()
    df["cit_base"] = df["in_degree"].astype(np.float32)
    df["cit_target"] = df["node_idx"].map(cit_target_map).fillna(0).astype(np.float32)
    df["y_growth"] = np.log1p(df["cit_target"]) - np.log1p(df["cit_base"])

    # Vận tốc trích dẫn 1 năm gần nhất tại base_year
    src_year_map = dict(zip(nodes_df["node_idx"], nodes_df["year"]))
    recent_cite = edges_cite_df[edges_cite_df["src_idx"].map(src_year_map) == base_year]
    vel_map = recent_cite["dst_idx"].value_counts().to_dict()
    df["cit_vel_1y"] = df["node_idx"].map(vel_map).fillna(0).astype(np.float32)
    df["age_at_base"] = (base_year - df["year"]).astype(np.float32)

    feat_cols = [
        "in_degree", "pagerank", "hits_authority", "k_core",
        "breadth", "longevity", "desc_3hop", "credit_evidence",
        "A_score", "F_score", "cit_vel_1y", "age_at_base",
    ]
    # Chia Train/Test theo năm xuất bản để đánh giá khách quan (cohort mới hơn ở cuối)
    split_year = int(df["year"].median())
    tr_mask = (df["year"] <= split_year).to_numpy()
    te_mask = ~tr_mask
    if int(tr_mask.sum()) < 5 or int(te_mask.sum()) < 5:
        idx = np.arange(len(df))
        rng = np.random.default_rng(seed)
        rng.shuffle(idx)
        cut = max(2, len(df) // 2)
        tr_mask = np.zeros(len(df), dtype=bool)
        tr_mask[idx[:cut]] = True
        te_mask = ~tr_mask

    x_tr = df.loc[tr_mask, feat_cols].to_numpy(dtype=np.float32)
    y_tr = df.loc[tr_mask, "y_growth"].to_numpy(dtype=np.float32)
    x_te = df.loc[te_mask, feat_cols].to_numpy(dtype=np.float32)

    reg = lgb.LGBMRegressor(
        objective="huber",
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=5,
        random_state=seed,
        verbose=-1,
    )
    reg.fit(x_tr, y_tr)
    pred_growth = reg.predict(x_te)

    # Nhãn đột phá Top-10% (hoặc Top-5%) cho LambdaMART
    thresh_tr = float(np.quantile(y_tr, 0.90))
    y_rank_tr = (y_tr >= thresh_tr).astype(np.int32)
    if len(np.unique(y_rank_tr)) >= 2:
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            random_state=seed,
            verbose=-1,
        )
        ranker.fit(x_tr, y_rank_tr, group=[len(x_tr)])
        pred_rank = ranker.predict(x_te)
    else:
        pred_rank = pred_growth

    te_df = df.loc[te_mask].copy()
    te_df["pred_huber"] = pred_growth
    te_df["pred_lambdarank"] = pred_rank
    thresh_te = float(np.quantile(te_df["y_growth"], 0.90))
    rel_map = {
        str(pid): float(g >= thresh_te)
        for pid, g in zip(te_df["paper_id"], te_df["y_growth"])
    }

    ndcg_huber = ndcg_at_k(te_df.sort_values("pred_huber", ascending=False)["paper_id"].tolist(), rel_map, 20)
    ndcg_ranker = ndcg_at_k(te_df.sort_values("pred_lambdarank", ascending=False)["paper_id"].tolist(), rel_map, 20)
    ndcg_manual = ndcg_at_k(te_df.sort_values("S_seminal_cohort", ascending=False)["paper_id"].tolist(), rel_map, 20)

    return {
        "status": "evaluated",
        "base_year": int(base_year),
        "target_year": int(target_year),
        "n_train": int(tr_mask.sum()),
        "n_test": int(te_mask.sum()),
        "ndcg20_huber_ml": float(ndcg_huber),
        "ndcg20_lambdarank_ml": float(ndcg_ranker),
        "ndcg20_manual_f3": float(ndcg_manual),
    }


def run_f3_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy F3 tại các mốc T, chạy kiểm chứng Ground Truth 3 tầng và nhánh ML."""
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))

    rpaths = cfg["resolved_paths"]
    processed_dir = Path(rpaths["processed_dir"])
    artifacts_dir = Path(rpaths["artifacts_dir"])
    gt_dir = Path(rpaths["ground_truth_dir"])

    nodes_df = pd.read_parquet(processed_dir / "nodes.parquet")
    edges_cite_df = pd.read_parquet(processed_dir / "edges_cite.parquet")
    edges_flow_df = pd.read_parquet(processed_dir / "edges_flow.parquet")
    f1_node_df = pd.read_parquet(processed_dir / "f1_node_oof.parquet")
    f1_edge_df = pd.read_parquet(processed_dir / "f1_edge_oof.parquet")

    eval_years = [int(y) for y in cfg["temporal"].get("f3_eval_years", [2021, 2023, 2026])]
    scores_by_year: Dict[int, pd.DataFrame] = {}

    for obs_y in eval_years:
        f3_df = compute_f3_scores(
            nodes_df=nodes_df,
            edges_cite_df=edges_cite_df,
            edges_flow_df=edges_flow_df,
            f1_node_df=f1_node_df,
            f1_edge_df=f1_edge_df,
            obs_year=obs_y,
            cfg=cfg,
        )
        out_path = processed_dir / f"f3_scores_{obs_y}.parquet"
        f3_df.to_parquet(out_path, index=False)
        scores_by_year[obs_y] = f3_df
        LOGGER.info("F3: Đã lưu %s (%d bài báo).", out_path.name, len(f3_df))

    latest_year = max(eval_years)
    latest_df = scores_by_year[latest_year]

    tot_path = gt_dir / "f3_tot_awards.csv"
    best_path = gt_dir / "f3_best_papers.csv"
    oral_path = gt_dir / "f3_oral_vs_poster.csv"

    tier1 = evaluate_tier1_tot(latest_df, pd.read_csv(tot_path)) if tot_path.exists() else {"status": "missing"}
    tier2 = evaluate_tier2_best_papers(latest_df, pd.read_csv(best_path)) if best_path.exists() else {"status": "missing"}
    tier3 = evaluate_tier3_oral_vs_poster(latest_df, pd.read_csv(oral_path)) if oral_path.exists() else {"status": "missing"}

    ml_base = int(cfg["f3"].get("ml_base_year", 2021))
    ml_target = int(cfg["f3"].get("ml_target_year", 2024))
    base_df = scores_by_year.get(ml_base)
    if base_df is None:
        base_df = compute_f3_scores(nodes_df, edges_cite_df, edges_flow_df, f1_node_df, f1_edge_df, ml_base, cfg)
    ml_res = train_future_growth_models(base_df, edges_cite_df, nodes_df, ml_base, ml_target, seed=int(cfg.get("seed", 42)))

    report = {
        "eval_years": eval_years,
        "latest_n_nodes": int(len(latest_df)),
        "latest_n_surveys": int(latest_df["is_survey"].sum()),
        "tier1_test_of_time": tier1,
        "tier2_best_papers": tier2,
        "tier3_oral_vs_poster": tier3,
        "ml_future_growth": ml_res,
    }
    with open(artifacts_dir / "f3_eval_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    LOGGER.info("F3 hoàn tất: %s", report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="F3: Chấm điểm bài báo nền tảng & Ground Truth 3 tầng")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn tới file config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_f3_pipeline(cfg)


if __name__ == "__main__":
    main()
