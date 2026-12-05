"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Trợ lý gợi ý tài liệu tham khảo cho bản nháp mới" (Giai đoạn F4 - Cold-Start).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Hãy tưởng tượng bạn vừa viết xong trang đầu tiên của một bài báo khoa học
    mới tinh (chỉ có Tiêu đề + Tóm tắt, chưa có bất kỳ mũi tên trích dẫn nào
    trong mạng lưới — gọi là bài toán "Khởi động lạnh / Cold-Start"). Bạn muốn
    hệ thống gợi ý ra 10 bài báo quan trọng nhất cần trích dẫn.
    File này giải quyết vấn đề bằng quy trình 2 bước thông minh:
    1. **Bước 1 — Sàng lọc nhanh Top-200 ứng viên (< 50ms/truy vấn):**
       - *Kênh 1 (Ngữ nghĩa):* Tìm 100 bài có chữ và ý nghĩa gần bản nháp nhất
         bằng BM25 + Vector Cosine (RRF). Chọn 10 bài đầu làm "người đại diện" (`K_anchor`).
       - *Kênh 2 (Mạng lưới cục bộ):* Xem những người đại diện đó hay trích dẫn ai,
         rồi chạy thuật toán `Local Ego-PPR` trên vùng hàng xóm 2 bước (bằng ma trận
         thưa CSR) để kéo thêm 100 bài liên quan sâu về cấu trúc.
    2. **Bước 2 — Chấm điểm 16 đặc trưng & Xếp hạng LambdaMART + Đa dạng hóa:**
       - Chống thiên kiến "bài đại trà" (những bài quá phổ thông ai cũng trích)
         bằng cách nhân trọng số IDF ngược `1 / log(2 + in_deg)` vào tín hiệu
         từ `K_anchor`.
       - Đọc đúng chỉ số `S_window(T)` và `S_seminal_cohort(T)` từ F3 tại mốc
         thời gian quá khứ `T` để không bị rò rỉ dữ liệu tương lai.
       - Cuối cùng lọc bằng thuật toán tham lam Submodular để Top-10 gợi ý có đủ:
         bài nền tảng (Seminal) + bài phương pháp mới (SOTA) + bài tổng quan (Survey).

ĐẦU VÀO (Input):
    - `nodes.parquet`, `edges_cite.parquet`, `embeddings_specter128.npy` (từ F0).
    - `f1_node_oof.parquet`, `f1_edge_oof.parquet` (từ F1).
    - `f3_scores_{T}.parquet` theo từng mốc năm 2021, 2023 (từ F3).

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Cô lập hoàn toàn các bài nháp kiểm thử (Cold-Start).
    2. Trên tập Train (<= T_train), tạo mẫu âm 3 tầng theo tỷ lệ `3:4:2`
       (3 Semi-Hard BM25, 4 Hard 2-hop/co-citation, 2 Random).
    3. Trích xuất 16 đặc trưng `c1..c16`, huấn luyện `LGBMRanker(objective='lambdarank')`.
    4. Đánh giá Recall@10, Recall@20, NDCG@10, MRR và xuất kết quả đa dạng hóa.

ĐẦU RA (Output):
    - `artifacts/f4_recommend_metrics.json`: điểm đánh giá và ví dụ gợi ý cho bản nháp.

CÁCH CHẠY NHANH:
    python src/f4_draft_recommend.py --config configs/config.yaml
================================================================================
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from src.utils.config_loader import ensure_dirs, load_config, set_seed, setup_logging
from src.utils.eval_utils import mrr_score, ndcg_at_k, recall_at_k
from src.utils.graph_utils import build_csr_adjacency, local_ego_ppr
from src.utils.text_utils import (
    DenseVectorIndex,
    SimpleBM25,
    extract_keyphrases,
    jaccard_set,
    reciprocal_rank_fusion,
    safe_cosine,
)

LOGGER = setup_logging()

F4_FEATURE_COLS = [
    "c1_bm25_score",
    "c2_cos_sim",
    "c3_rrf_score",
    "c4_keyphrase_jacc",
    "c5_ego_ppr",
    "c6_anchor_ref_support",
    "c7_anchor_cocite_support",
    "c8_idf_proxy_ref_freq",
    "c9_year_gap",
    "c10_same_venue",
    "c11_in_deg_log",
    "c12_f3_s_window",
    "c13_f3_s_seminal_cohort",
    "c14_f1_p_survey",
    "c15_f1_mean_salience",
    "c16_has_abstract",
]


def _pick_f3_snapshot(f3_snapshots: Dict[int, pd.DataFrame], cutoff_year: int) -> pd.DataFrame:
    """Chọn bản F3 có obs_year <= cutoff_year gần nhất để chống rò rỉ tương lai."""
    available = sorted(f3_snapshots.keys())
    eligible = [y for y in available if y <= cutoff_year]
    chosen = eligible[-1] if eligible else available[0]
    return f3_snapshots[chosen]


def retrieve_candidates_for_draft(
    query_text: str,
    query_vec: np.ndarray,
    draft_idx: Optional[int],
    cutoff_year: int,
    years: np.ndarray,
    bm25_index: SimpleBM25,
    dense_index: DenseVectorIndex,
    adj_undirected_csr: csr_matrix,
    refs_of_node: Dict[int, set[int]],
    channel1_k: int = 100,
    channel2_k: int = 100,
    n_anchors: int = 10,
    ppr_alpha: float = 0.50,
    ppr_iter: int = 15,
) -> Tuple[List[int], Dict[str, Any]]:
    """
    Giai đoạn 1: Tìm Top-200 ứng viên cho bản nháp Cold-Start qua 2 kênh:
    - Kênh 1: RRF(BM25, SPECTER Cosine) -> lấy Top-10 làm `K_anchor`.
    - Kênh 2: Tài liệu tham khảo của `K_anchor` + Local Ego-Graph PPR.
    """
    allowed = years <= cutoff_year
    if draft_idx is not None and 0 <= draft_idx < len(allowed):
        allowed = allowed.copy()
        allowed[draft_idx] = False

    bm_res = bm25_index.search(query_text, top_k=channel1_k, allowed_mask=allowed)
    vec_res = dense_index.search(query_vec, top_k=channel1_k, allowed_mask=allowed)

    bm_map = dict(bm_res)
    vec_map = dict(vec_res)
    fused = reciprocal_rank_fusion([[i for i, _ in bm_res], [i for i, _ in vec_res]], k=60)
    rrf_map = dict(fused)

    ch1_ids = [nid for nid, _ in fused[:channel1_k]]
    anchors = ch1_ids[:n_anchors]
    anchor_weights = [rrf_map[a] for a in anchors]

    ppr_scores = local_ego_ppr(
        adj_csr=adj_undirected_csr,
        anchor_ids=anchors,
        anchor_weights=anchor_weights,
        alpha=ppr_alpha,
        n_iter=ppr_iter,
    )

    anchor_ref_counts: Dict[int, float] = defaultdict(float)
    for rank_i, a in enumerate(anchors):
        w_a = 1.0 / float(rank_i + 1)
        for r in refs_of_node.get(a, ()):
            if allowed[r]:
                anchor_ref_counts[r] += w_a

    # Hợp nhất điểm kênh 2 từ PPR và tài liệu tham khảo của K_anchor
    ch2_score: Dict[int, float] = defaultdict(float)
    for nid, sc in ppr_scores.items():
        if allowed[nid]:
            ch2_score[nid] += sc
    for nid, sc in anchor_ref_counts.items():
        ch2_score[nid] += 0.25 * sc

    ch2_ids = [nid for nid, _ in sorted(ch2_score.items(), key=lambda x: x[1], reverse=True)[:channel2_k]]

    seen: set[int] = set()
    candidates: List[int] = []
    for nid in ch1_ids + ch2_ids:
        if nid not in seen and allowed[nid]:
            seen.add(nid)
            candidates.append(nid)

    aux = {
        "bm_map": bm_map,
        "vec_map": vec_map,
        "rrf_map": rrf_map,
        "ppr_scores": ppr_scores,
        "anchors": anchors,
        "anchor_ref_counts": anchor_ref_counts,
    }
    return candidates, aux


def extract_pair_features_f4(
    query_text: str,
    query_vec: np.ndarray,
    query_year: int,
    query_venue: str,
    candidate_ids: Sequence[int],
    aux: Dict[str, Any],
    nodes_df: pd.DataFrame,
    embs: np.ndarray,
    f1_node_df: pd.DataFrame,
    f3_snapshot_df: pd.DataFrame,
    node_keyphrases: List[set[str]],
    refs_of_node: Dict[int, set[int]],
    node_mean_salience: np.ndarray,
) -> pd.DataFrame:
    """Trích xuất 16 đặc trưng `c1..c16` cho cặp (Bản nháp q, Bài ứng viên v)."""
    q_kp = set(extract_keyphrases(query_text, top_n=12))
    bm_map = aux["bm_map"]
    vec_map = aux["vec_map"]
    rrf_map = aux["rrf_map"]
    ppr_scores = aux["ppr_scores"]
    anchors = aux["anchors"]
    anchor_ref_counts = aux["anchor_ref_counts"]

    f3_in_deg = dict(zip(f3_snapshot_df["node_idx"], f3_snapshot_df["in_degree"]))
    f3_swin = dict(zip(f3_snapshot_df["node_idx"], f3_snapshot_df["S_window"]))
    f3_scoh = dict(zip(f3_snapshot_df["node_idx"], f3_snapshot_df["S_seminal_cohort"]))
    p_survey_arr = f1_node_df["P_survey_oof"].to_numpy(dtype=np.float32)

    anchor_ref_sets = [refs_of_node.get(a, set()) for a in anchors]
    years = nodes_df["year"].to_numpy(dtype=np.int32)
    venues = nodes_df["venue"].astype(str).tolist()
    has_abs = nodes_df["has_abstract"].to_numpy(dtype=bool)

    rows = []
    for vid in candidate_ids:
        v = int(vid)
        in_d = float(f3_in_deg.get(v, 0.0))
        # IDF ngược tránh thiên kiến bài quá đại trà (ResNet, Adam...)
        inv_idf = 1.0 / math.log(2.0 + max(0.0, in_d))
        raw_proxy = float(anchor_ref_counts.get(v, 0.0))
        idf_proxy = raw_proxy * inv_idf

        cocite = sum(1.0 for aset in anchor_ref_sets if v in aset)
        cos_v = vec_map.get(v, safe_cosine(query_vec, embs[v]))

        rows.append(
            {
                "candidate_idx": v,
                "c1_bm25_score": float(bm_map.get(v, 0.0)),
                "c2_cos_sim": float(cos_v),
                "c3_rrf_score": float(rrf_map.get(v, 0.0)),
                "c4_keyphrase_jacc": float(jaccard_set(q_kp, node_keyphrases[v])),
                "c5_ego_ppr": float(ppr_scores.get(v, 0.0)),
                "c6_anchor_ref_support": raw_proxy,
                "c7_anchor_cocite_support": float(cocite),
                "c8_idf_proxy_ref_freq": float(idf_proxy),
                "c9_year_gap": float(max(0, query_year - int(years[v]))),
                "c10_same_venue": float(int(venues[v] == query_venue)),
                "c11_in_deg_log": float(math.log1p(in_d)),
                "c12_f3_s_window": float(f3_swin.get(v, 0.0)),
                "c13_f3_s_seminal_cohort": float(f3_scoh.get(v, 0.0)),
                "c14_f1_p_survey": float(p_survey_arr[v]),
                "c15_f1_mean_salience": float(node_mean_salience[v]),
                "c16_has_abstract": float(int(has_abs[v])),
            }
        )
    return pd.DataFrame(rows)


def submodular_diversify(
    candidate_ids: Sequence[int],
    scores: Sequence[float],
    embs: np.ndarray,
    years: np.ndarray,
    query_year: int,
    f3_s_seminal: np.ndarray,
    f1_p_survey: np.ndarray,
    k: int = 10,
    lambda_red: float = 0.20,
    lambda_cov: float = 0.15,
) -> List[int]:
    """
    Hậu xử lý Submodular Greedy Diversification:
    Cân bằng Top-K giữa bài liên quan cao, chống trùng lặp ý nghĩa (`lambda_red`),
    và đảm bảo phủ đủ 3 nhóm vai trò (`Seminal`, `Recent_SOTA`, `Survey`).
    """
    if len(candidate_ids) <= k:
        order = np.argsort(-np.asarray(scores, dtype=np.float64))
        return [int(candidate_ids[i]) for i in order]

    sc = np.asarray(scores, dtype=np.float64)
    sc_min, sc_max = float(sc.min()), float(sc.max())
    norm_sc = (sc - sc_min) / max(1e-9, sc_max - sc_min)

    def _bucket(nid: int) -> str:
        if f1_p_survey[nid] >= 0.5:
            return "Survey"
        if f3_s_seminal[nid] >= 0.7:
            return "Seminal"
        if query_year - int(years[nid]) <= 2:
            return "Recent"
        return "Method"

    selected: List[int] = []
    selected_pos: set[int] = set()
    covered_buckets: set[str] = set()

    for _ in range(min(k, len(candidate_ids))):
        best_pos = -1
        best_gain = -np.inf
        for pos, nid in enumerate(candidate_ids):
            if pos in selected_pos:
                continue
            max_sim = (
                max(float(np.dot(embs[nid], embs[s])) for s in selected) if selected else 0.0
            )
            cov_bonus = 1.0 if _bucket(int(nid)) not in covered_buckets else 0.0
            gain = norm_sc[pos] - lambda_red * max(0.0, max_sim) + lambda_cov * cov_bonus
            if gain > best_gain:
                best_gain = gain
                best_pos = pos
        if best_pos < 0:
            break
        chosen = int(candidate_ids[best_pos])
        selected.append(chosen)
        selected_pos.add(best_pos)
        covered_buckets.add(_bucket(chosen))
    return selected


def run_f4_pipeline(cfg: Dict[str, Any], max_queries_eval: int = 200) -> Dict[str, Any]:
    """Chạy F4: tạo mẫu âm 3 tầng trên Train, huấn luyện LambdaMART và đánh giá Cold-Start."""
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))
    rng = np.random.default_rng(int(cfg.get("seed", 42)))

    rpaths = cfg["resolved_paths"]
    processed_dir = Path(rpaths["processed_dir"])
    artifacts_dir = Path(rpaths["artifacts_dir"])
    f4_cfg = cfg["f4"]

    nodes_df = pd.read_parquet(processed_dir / "nodes.parquet")
    edges_cite_df = pd.read_parquet(processed_dir / "edges_cite.parquet")
    f1_node_df = pd.read_parquet(processed_dir / "f1_node_oof.parquet")
    f1_edge_df = pd.read_parquet(processed_dir / "f1_edge_oof.parquet")
    embs = np.load(processed_dir / "embeddings_specter128.npy")

    f3_snapshots: Dict[int, pd.DataFrame] = {}
    for p in sorted(processed_dir.glob("f3_scores_*.parquet")):
        yr = int(p.stem.split("_")[-1])
        f3_snapshots[yr] = pd.read_parquet(p)
    if not f3_snapshots:
        raise FileNotFoundError("Chưa có f3_scores_*.parquet. Hãy chạy F3 trước F4!")

    n = len(nodes_df)
    years = nodes_df["year"].to_numpy(dtype=np.int32)
    venues = nodes_df["venue"].astype(str).tolist()
    has_abs = nodes_df["has_abstract"].to_numpy(dtype=bool)

    corpus_texts = [
        f"{t} {a}" if ha else t
        for t, a, ha in zip(nodes_df["title"], nodes_df["abstract"], has_abs)
    ]
    bm25_index = SimpleBM25(corpus_texts)
    dense_index = DenseVectorIndex(embs)
    node_keyphrases = [set(extract_keyphrases(txt, top_n=12)) for txt in corpus_texts]

    refs_of_node: Dict[int, set[int]] = defaultdict(set)
    for src_new, dst_old in zip(edges_cite_df["src_idx"], edges_cite_df["dst_idx"]):
        refs_of_node[int(src_new)].add(int(dst_old))

    # Độ mạnh cạnh trung bình của mỗi bài cũ từ F1
    sal_sum = np.zeros(n, dtype=np.float32)
    sal_cnt = np.zeros(n, dtype=np.int32)
    for u, w in zip(f1_edge_df["src_idx"], f1_edge_df["w_salience_oof"]):
        sal_sum[int(u)] += float(w)
        sal_cnt[int(u)] += 1
    node_mean_salience = np.where(sal_cnt > 0, sal_sum / np.maximum(1, sal_cnt), 0.20).astype(np.float32)

    t_train = int(cfg["temporal"]["T_train"])
    test_min_year = int(f4_cfg.get("test_min_year", 2024))
    test_min_refs = int(f4_cfg.get("test_min_refs", 5))

    # Đồ thị quá khứ cho Train (<= T_train) và Test (<= test_min_year - 1)
    def _build_undir_csr(max_year: int) -> csr_matrix:
        valid = edges_cite_df[
            (edges_cite_df["src_idx"].map(lambda i: years[int(i)] <= max_year))
            & (edges_cite_df["dst_idx"].map(lambda i: years[int(i)] <= max_year))
        ]
        s = valid["src_idx"].to_numpy(dtype=np.int64)
        d = valid["dst_idx"].to_numpy(dtype=np.int64)
        all_s = np.concatenate([s, d])
        all_d = np.concatenate([d, s])
        return build_csr_adjacency(n, all_s, all_d)

    adj_train = _build_undir_csr(t_train)
    adj_eval = _build_undir_csr(max(t_train, test_min_year - 1))

    # Tập truy vấn Train (<= T_train, có >= 2 refs in-corpus)
    train_queries = [
        i for i in range(n) if years[i] <= t_train and len(refs_of_node[i]) >= 2
    ][:max_queries_eval]
    if not train_queries:
        train_queries = [i for i in range(n) if len(refs_of_node[i]) >= 1][:max_queries_eval]

    # Tập truy vấn Test Cold-Start (>= test_min_year, >= test_min_refs)
    test_queries = [
        i for i in range(n) if years[i] >= test_min_year and len(refs_of_node[i]) >= test_min_refs
    ][:max_queries_eval]
    if not test_queries:
        # Fallback mềm nếu dữ liệu mẫu nhỏ
        max_y = int(years.max()) if n > 0 else t_train
        test_queries = [
            i for i in range(n) if years[i] >= max(t_train + 1, max_y - 1) and len(refs_of_node[i]) >= 2
        ][:max_queries_eval]

    neg_ratio = f4_cfg.get("neg_ratio", [3, 4, 2])
    n_lex, n_hard, n_rand = int(neg_ratio[0]), int(neg_ratio[1]), int(neg_ratio[2])

    # Xây tập dữ liệu huấn luyện LambdaMART với lấy mẫu âm 3 tầng
    train_dfs: List[pd.DataFrame] = []
    train_groups: List[int] = []
    f3_train_snap = _pick_f3_snapshot(f3_snapshots, t_train)

    for q_idx in train_queries:
        gold_refs = {r for r in refs_of_node[q_idx] if years[r] <= years[q_idx]}
        if not gold_refs:
            continue
        cands, aux = retrieve_candidates_for_draft(
            query_text=corpus_texts[q_idx],
            query_vec=embs[q_idx],
            draft_idx=q_idx,
            cutoff_year=int(years[q_idx]),
            years=years,
            bm25_index=bm25_index,
            dense_index=dense_index,
            adj_undirected_csr=adj_train,
            refs_of_node=refs_of_node,
            channel1_k=int(f4_cfg.get("channel1_k", 100)),
            channel2_k=int(f4_cfg.get("channel2_k", 100)),
            n_anchors=int(f4_cfg.get("n_anchors", 10)),
            ppr_alpha=float(f4_cfg.get("ppr_alpha", 0.50)),
            ppr_iter=int(f4_cfg.get("ppr_iter", 15)),
        )
        # Lấy mẫu âm 3 tầng cho mỗi cặp dương (3:4:2)
        neg_pool_lex = [c for c in cands if c not in gold_refs and aux["bm_map"].get(c, 0) > 0]
        neg_pool_hard = [c for c in cands if c not in gold_refs and aux["ppr_scores"].get(c, 0) > 0]
        all_eligible = [i for i in range(n) if i != q_idx and years[i] <= years[q_idx] and i not in gold_refs]

        sampled_negs: set[int] = set()
        for _ in gold_refs:
            sampled_negs.update(neg_pool_lex[:n_lex])
            sampled_negs.update(neg_pool_hard[:n_hard])
            if all_eligible:
                pick_r = rng.choice(all_eligible, size=min(n_rand, len(all_eligible)), replace=False)
                sampled_negs.update(int(x) for x in pick_r)

        selected_cands = list(gold_refs) + list(sampled_negs)[: max(15, 9 * len(gold_refs))]
        if len(selected_cands) < 2:
            continue
        feat_df = extract_pair_features_f4(
            query_text=corpus_texts[q_idx],
            query_vec=embs[q_idx],
            query_year=int(years[q_idx]),
            query_venue=venues[q_idx],
            candidate_ids=selected_cands,
            aux=aux,
            nodes_df=nodes_df,
            embs=embs,
            f1_node_df=f1_node_df,
            f3_snapshot_df=f3_train_snap,
            node_keyphrases=node_keyphrases,
            refs_of_node=refs_of_node,
            node_mean_salience=node_mean_salience,
        )
        feat_df["label"] = [1 if c in gold_refs else 0 for c in selected_cands]
        if feat_df["label"].sum() == 0 or feat_df["label"].sum() == len(feat_df):
            continue
        train_dfs.append(feat_df)
        train_groups.append(len(feat_df))

    ranker: Optional[lgb.LGBMRanker] = None
    if train_dfs:
        full_tr = pd.concat(train_dfs, ignore_index=True)
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            random_state=int(cfg.get("seed", 42)),
            verbose=-1,
        )
        ranker.fit(full_tr[F4_FEATURE_COLS], full_tr["label"], group=train_groups)

    # Đánh giá trên tập Cold-Start Test
    top_k_rec = int(f4_cfg.get("top_k_recommend", 10))
    lam_red = float(f4_cfg.get("lambda_red", 0.20))
    lam_cov = float(f4_cfg.get("lambda_cov", 0.15))

    rec10_list, rec20_list, ndcg10_list, mrr_list, base_rec10_list = [], [], [], [], []
    sample_recs: List[Dict[str, Any]] = []
    f1_p_survey = f1_node_df["P_survey_oof"].to_numpy(dtype=np.float32)

    for q_idx in test_queries:
        gold_refs = set(refs_of_node[q_idx])
        cutoff_y = int(years[q_idx]) - 1
        f3_snap = _pick_f3_snapshot(f3_snapshots, cutoff_y)
        s_sem_map = dict(zip(f3_snap["node_idx"], f3_snap["S_seminal_cohort"]))
        s_sem_arr = np.array([float(s_sem_map.get(i, 0.0)) for i in range(n)], dtype=np.float32)

        cands, aux = retrieve_candidates_for_draft(
            query_text=corpus_texts[q_idx],
            query_vec=embs[q_idx],
            draft_idx=q_idx,
            cutoff_year=cutoff_y,
            years=years,
            bm25_index=bm25_index,
            dense_index=dense_index,
            adj_undirected_csr=adj_eval,
            refs_of_node=refs_of_node,
            channel1_k=int(f4_cfg.get("channel1_k", 100)),
            channel2_k=int(f4_cfg.get("channel2_k", 100)),
            n_anchors=int(f4_cfg.get("n_anchors", 10)),
            ppr_alpha=float(f4_cfg.get("ppr_alpha", 0.50)),
            ppr_iter=int(f4_cfg.get("ppr_iter", 15)),
        )
        if not cands:
            continue
        feat_df = extract_pair_features_f4(
            query_text=corpus_texts[q_idx],
            query_vec=embs[q_idx],
            query_year=int(years[q_idx]),
            query_venue=venues[q_idx],
            candidate_ids=cands,
            aux=aux,
            nodes_df=nodes_df,
            embs=embs,
            f1_node_df=f1_node_df,
            f3_snapshot_df=f3_snap,
            node_keyphrases=node_keyphrases,
            refs_of_node=refs_of_node,
            node_mean_salience=node_mean_salience,
        )
        scores = (
            ranker.predict(feat_df[F4_FEATURE_COLS])
            if ranker is not None
            else feat_df["c3_rrf_score"].to_numpy(dtype=np.float64)
        )
        order = np.argsort(-scores)
        ranked_raw = [int(cands[i]) for i in order]
        diversified = submodular_diversify(
            candidate_ids=cands,
            scores=scores,
            embs=embs,
            years=years,
            query_year=int(years[q_idx]),
            f3_s_seminal=s_sem_arr,
            f1_p_survey=f1_p_survey,
            k=top_k_rec,
            lambda_red=lam_red,
            lambda_cov=lam_cov,
        )

        # Baseline RRF thuần (không có đồ thị + LambdaMART)
        rrf_only = [c for c, _ in sorted(((c, aux["rrf_map"].get(c, 0.0)) for c in cands), key=lambda x: x[1], reverse=True)]
        rel_map = {g: 1.0 for g in gold_refs}

        rec10_list.append(recall_at_k(ranked_raw, gold_refs, 10))
        rec20_list.append(recall_at_k(ranked_raw, gold_refs, 20))
        ndcg10_list.append(ndcg_at_k(ranked_raw, rel_map, 10))
        mrr_list.append(mrr_score(ranked_raw, gold_refs))
        base_rec10_list.append(recall_at_k(rrf_only, gold_refs, 10))

        if len(sample_recs) < 5:
            sample_recs.append(
                {
                    "draft_paper_id": str(nodes_df.at[q_idx, "paper_id"]),
                    "draft_title": str(nodes_df.at[q_idx, "title"]),
                    "top_k_diversified": [
                        {
                            "paper_id": str(nodes_df.at[cid, "paper_id"]),
                            "year": int(nodes_df.at[cid, "year"]),
                            "title": str(nodes_df.at[cid, "title"]),
                            "is_gold_ref": cid in gold_refs,
                        }
                        for cid in diversified
                    ],
                }
            )

    metrics = {
        "n_train_queries": len(train_groups),
        "n_test_queries": len(rec10_list),
        "recall_10": float(np.mean(rec10_list)) if rec10_list else 0.0,
        "recall_20": float(np.mean(rec20_list)) if rec20_list else 0.0,
        "ndcg_10": float(np.mean(ndcg10_list)) if ndcg10_list else 0.0,
        "mrr": float(np.mean(mrr_list)) if mrr_list else 0.0,
        "baseline_rrf_recall_10": float(np.mean(base_rec10_list)) if base_rec10_list else 0.0,
        "sample_recommendations": sample_recs,
    }
    with open(artifacts_dir / "f4_recommend_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    LOGGER.info("F4 hoàn tất: %s", {k: v for k, v in metrics.items() if k != "sample_recommendations"})
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="F4: Gợi ý trích dẫn cho bản nháp mới (Cold-Start)")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn tới file config.yaml")
    parser.add_argument("--max-queries", type=int, default=200, help="Số lượng truy vấn tối đa khi đánh giá")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_f4_pipeline(cfg, max_queries_eval=args.max_queries)


if __name__ == "__main__":
    main()
