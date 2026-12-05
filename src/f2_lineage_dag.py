"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Người vẽ bản đồ tiến hóa tri thức" (Giai đoạn F2 - Đường đi Tiến hóa trên DAG).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Giả sử bạn gõ một chủ đề như "Vision Transformer" và muốn biết: từ bài báo
    gốc ban đầu, công nghệ này đã tiến hóa qua những bài báo cột mốc nào theo
    từng năm (Bài 1 -> Bài 2 -> Bài 3 -> ...)?
    File này giải bài toán đó như đi tìm "tuyến xe buýt lịch sử" tốt nhất:
    1. **Không gian chỉ đi tiến (DAG):** Chỉ đi từ bài báo cũ sang bài báo mới hơn.
    2. **Chống gian lận Survey:** Khi thử nghiệm bằng cách lấy câu trả lời mẫu từ
       một bài tổng quan (Survey), ta BẮT BUỘC phải xóa bài Survey đó ra khỏi
       bản đồ để thuật toán tự đi tìm đường, không được "nhìn bài giải".
    3. **Nối cầu nếu bị đứt đoạn:** Nếu đồ thị con bị rời rạc, tự động tìm thêm
       cầu nối 2 bước đi qua các cạnh mạnh (`G_core`) từ F1.
    4. **Tìm tuyến đường hay nhất (DAG-Viterbi) & nhánh song song:** Kết hợp độ
       mạnh kế thừa `w_salience` (F1), độ uy tín `S_window` (F3), và mật độ đường
       đi `Log-SPC` để chọn chuỗi 4–10 bài báo hợp lý nhất; sau đó phạt nhẹ các
       bài đã chọn để tìm thêm nhánh tiến hóa song song thứ 2 (Top-K Diverse).

ĐẦU VÀO (Input):
    - `nodes.parquet`, `edges_flow.parquet`, `embeddings_specter128.npy` (từ F0).
    - `f1_node_oof.parquet`, `f1_edge_oof.parquet` (từ F1).
    - `f3_scores_{T_obs}.parquet` (từ F3).

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Trích xuất 30–50 chủ đề benchmark từ các bài Survey uy tín (>= 15 refs).
    2. Tìm Top-250 bài liên quan bằng RRF (BM25 + Dense Cosine), mở rộng cầu nối
       1-hop và cầu nối 2-hop trên `G_core` nếu đồ thị còn rời rạc.
    3. Tính Log-SPC theo thứ tự topo để chống tràn số.
    4. Huấn luyện 7 trọng số bằng `AveragedStructuredPerceptron` (chống overfit),
       rồi chạy quy hoạch động `DAG-Viterbi` xuất Top-K nhánh tiến hóa đa dạng.

ĐẦU RA (Output):
    - `artifacts/f2_lineage_results.json`: đường đi tiến hóa mẫu, trọng số học được,
      và kết quả đánh giá trên các chủ đề Survey (Recall/F1 cột mốc).

CÁCH CHẠY NHANH:
    python src/f2_lineage_dag.py --config configs/config.yaml
================================================================================
"""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import networkx as nx
import numpy as np
import pandas as pd

from src.utils.config_loader import ensure_dirs, load_config, set_seed, setup_logging
from src.utils.text_utils import (
    DenseVectorIndex,
    SimpleBM25,
    is_survey_title_regex,
    reciprocal_rank_fusion,
    safe_cosine,
)

LOGGER = setup_logging()

_SURVEY_PREFIX_RE = re.compile(
    r"^(a\s+)?(comprehensive\s+|systematic\s+)?(survey|review|overview|tutorial)\s+(of|on|for|about)\s+",
    flags=re.IGNORECASE,
)


def extract_topic_query_from_survey(title: str) -> str:
    """Biến tiêu đề bài Survey (VD: 'A Survey of Vision Transformers') thành truy vấn chủ đề."""
    q = _SURVEY_PREFIX_RE.sub("", title.strip())
    q = re.sub(r"[:\-]+$", "", q).strip()
    return q if q else title.strip()


def compute_log_spc(sub_dag: nx.DiGraph) -> Dict[Tuple[int, int], float]:
    """
    Tính Search Path Count (SPC) trong không gian log theo thứ tự topo để không tràn số,
    chuẩn hóa về đoạn [0, 1] (`Norm_SPC(u, v)`).
    """
    if sub_dag.number_of_edges() == 0:
        return {}
    topo = list(nx.topological_sort(sub_dag))
    sources = [n for n in topo if sub_dag.in_degree(n) == 0]
    sinks = [n for n in topo if sub_dag.out_degree(n) == 0]

    log_minus: Dict[int, float] = {n: -np.inf for n in topo}
    for s in sources:
        log_minus[s] = 0.0
    for u in topo:
        if not np.isfinite(log_minus[u]):
            continue
        for v in sub_dag.successors(u):
            log_minus[v] = float(np.logaddexp(log_minus[v], log_minus[u]))

    log_plus: Dict[int, float] = {n: -np.inf for n in topo}
    for t in sinks:
        log_plus[t] = 0.0
    for v in reversed(topo):
        if not np.isfinite(log_plus[v]):
            continue
        for u in sub_dag.predecessors(v):
            log_plus[u] = float(np.logaddexp(log_plus[u], log_plus[v]))

    raw_log_spc: Dict[Tuple[int, int], float] = {}
    max_val = -np.inf
    for u, v in sub_dag.edges():
        val = log_minus[u] + log_plus[v]
        raw_log_spc[(u, v)] = val
        if np.isfinite(val) and val > max_val:
            max_val = val

    if not np.isfinite(max_val):
        return {e: 0.0 for e in sub_dag.edges()}

    # Chuẩn hóa bằng tỷ lệ tuyến tính theo max log-SPC (ổn định & phân biệt rõ trục chính)
    min_val = min((v for v in raw_log_spc.values() if np.isfinite(v)), default=0.0)
    span = max(1e-6, max_val - min_val)
    return {
        e: float(np.clip((val - min_val) / span, 0.0, 1.0)) if np.isfinite(val) else 0.0
        for e, val in raw_log_spc.items()
    }


def _longest_dag_path_len(dag: nx.DiGraph) -> int:
    """Tính độ dài đường đi dài nhất trên DAG (theo số đỉnh)."""
    if dag.number_of_nodes() == 0:
        return 0
    if dag.number_of_edges() == 0:
        return 1
    return int(nx.dag_longest_path_length(dag)) + 1


def build_topic_subgraph(
    query: str,
    query_vec: np.ndarray,
    bm25_index: SimpleBM25,
    dense_index: DenseVectorIndex,
    full_dag: nx.DiGraph,
    core_adj: Dict[int, List[int]],
    masked_node_idx: Optional[int] = None,
    top_k: int = 250,
    min_path_len: int = 4,
) -> Tuple[nx.DiGraph, Dict[int, float]]:
    """
    Trích xuất đồ thị con chủ đề liên thông:
    1. Lấy Top-K từ RRF (BM25 + Dense Cosine), bỏ qua `masked_node_idx` (bài Survey).
    2. Bổ sung nút cầu nối 1-hop trên `full_dag`.
    3. Nếu đường đi dài nhất < `min_path_len`, mở rộng cầu nối 2-hop trên `G_core`.
    """
    n_docs = bm25_index.n_docs
    allowed = np.ones(n_docs, dtype=bool)
    if masked_node_idx is not None and 0 <= masked_node_idx < n_docs:
        allowed[masked_node_idx] = False

    bm_res = [doc_id for doc_id, _ in bm25_index.search(query, top_k=top_k, allowed_mask=allowed)]
    vec_res = [doc_id for doc_id, _ in dense_index.search(query_vec, top_k=top_k, allowed_mask=allowed)]
    fused = reciprocal_rank_fusion([bm_res, vec_res], k=60)[:top_k]

    rel_map: Dict[int, float] = {}
    if fused:
        max_rrf = fused[0][1]
        for nid, sc in fused:
            rel_map[int(nid)] = float(sc / max(1e-9, max_rrf))

    seed_set = set(rel_map.keys())
    sub_nodes = set(seed_set)

    # Cầu nối 1-hop: đỉnh z sao cho u -> z -> v với u, v thuộc seed_set
    for u in seed_set:
        if u not in full_dag:
            continue
        for z in full_dag.successors(u):
            if z == masked_node_idx:
                continue
            if any(v in seed_set for v in full_dag.successors(z)):
                sub_nodes.add(z)

    sub_dag = full_dag.subgraph(sub_nodes).copy()

    # Cải tiến chống đứt gãy: cầu nối 2-hop qua G_core nếu đồ thị còn rời rạc
    if _longest_dag_path_len(sub_dag) < min_path_len:
        for u in seed_set:
            for z1 in core_adj.get(u, []):
                if z1 == masked_node_idx:
                    continue
                if z1 in seed_set:
                    continue
                for z2 in core_adj.get(z1, []):
                    if z2 == masked_node_idx:
                        continue
                    if z2 in seed_set:
                        sub_nodes.add(z1)
                    elif any(v in seed_set for v in core_adj.get(z2, [])):
                        sub_nodes.add(z1)
                        sub_nodes.add(z2)
        sub_dag = full_dag.subgraph(sub_nodes).copy()

    return sub_dag, rel_map


def compute_potentials(
    sub_dag: nx.DiGraph,
    rel_map: Dict[int, float],
    query_vec: np.ndarray,
    embs: np.ndarray,
    years: np.ndarray,
    p_survey: np.ndarray,
    s_window: np.ndarray,
    edge_salience_map: Dict[Tuple[int, int], float],
    norm_spc_map: Dict[Tuple[int, int], float],
) -> Tuple[Dict[int, np.ndarray], Dict[Tuple[int, int], np.ndarray]]:
    """
    Tính 7 đặc trưng thế năng:
    - Đỉnh (3): `[rel_rrf, s_window, -p_survey]`
    - Cạnh (4): `[w_salience, norm_spc, cosine_uv, year_gap_score]`
    """
    node_feats: Dict[int, np.ndarray] = {}
    for v in sub_dag.nodes():
        rel = rel_map.get(v, 0.25 * max(0.0, safe_cosine(embs[v], query_vec)))
        node_feats[v] = np.array(
            [rel, float(s_window[v]), -float(p_survey[v])],
            dtype=np.float32,
        )

    edge_feats: Dict[Tuple[int, int], np.ndarray] = {}
    for u, v in sub_dag.edges():
        w_sal = float(edge_salience_map.get((u, v), 0.20))
        n_spc = float(norm_spc_map.get((u, v), 0.0))
        cos_uv = max(0.0, safe_cosine(embs[u], embs[v]))
        dt = max(0, int(years[v] - years[u]))
        gap_score = 1.0 if 1 <= dt <= 4 else (0.5 if dt == 0 else 1.0 / (1.0 + abs(dt - 2)))
        edge_feats[(u, v)] = np.array([w_sal, n_spc, cos_uv, gap_score], dtype=np.float32)

    return node_feats, edge_feats


def dag_viterbi(
    sub_dag: nx.DiGraph,
    node_scores: Dict[int, float],
    edge_scores: Dict[Tuple[int, int], float],
    min_len: int = 4,
    max_len: int = 10,
    len_alpha: float = 0.70,
) -> List[int]:
    """
    Quy hoạch động `DAG-Viterbi`: tìm chuỗi tiến hóa v_1 -> ... -> v_l tối đa hóa
    `Score(path) / (l ** len_alpha)` với `min_len <= l <= max_len`.
    """
    if sub_dag.number_of_nodes() == 0:
        return []
    topo = list(nx.topological_sort(sub_dag))
    eff_min = min(min_len, max(1, _longest_dag_path_len(sub_dag)))

    # dp[v][l] = tổng điểm tốt nhất kết thúc tại v với độ dài l (số đỉnh)
    dp: Dict[int, Dict[int, float]] = {v: {1: float(node_scores.get(v, 0.0))} for v in topo}
    back: Dict[Tuple[int, int], Optional[int]] = {(v, 1): None for v in topo}

    for u in topo:
        for l, val_u in list(dp[u].items()):
            if l >= max_len:
                continue
            for v in sub_dag.successors(u):
                cand_val = val_u + float(edge_scores.get((u, v), 0.0)) + float(node_scores.get(v, 0.0))
                nl = l + 1
                if cand_val > dp[v].get(nl, -np.inf):
                    dp[v][nl] = cand_val
                    back[(v, nl)] = u

    best_score = -np.inf
    best_end: Optional[Tuple[int, int]] = None
    for v in topo:
        for l, val in dp[v].items():
            if l < eff_min:
                continue
            norm_val = val / float(l**len_alpha)
            if norm_val > best_score:
                best_score = norm_val
                best_end = (v, l)

    if best_end is None:
        return [max(topo, key=lambda n: node_scores.get(n, 0.0))]

    path: List[int] = []
    curr_v, curr_l = best_end
    while curr_v is not None and curr_l >= 1:
        path.append(int(curr_v))
        prev_v = back.get((curr_v, curr_l))
        curr_v = prev_v  # type: ignore[assignment]
        curr_l -= 1
    path.reverse()
    return path


class AveragedStructuredPerceptron:
    """
    Học 7 trọng số cho DAG-Viterbi bằng Averaged Structured Perceptron + L2 regularization.
    Lấy trung bình trọng số qua tất cả các bước cập nhật giúp không bị dao động mạnh
    khi số lượng chủ đề Survey huấn luyện chỉ khoảng 30–50.
    """

    def __init__(self, n_node_feats: int = 3, n_edge_feats: int = 4, lr: float = 0.05, l2: float = 0.01):
        self.w_node = np.ones(n_node_feats, dtype=np.float64) / n_node_feats
        self.w_edge = np.ones(n_edge_feats, dtype=np.float64) / n_edge_feats
        self.lr = lr
        self.l2 = l2

    def _path_features(
        self,
        path: Sequence[int],
        node_feats: Dict[int, np.ndarray],
        edge_feats: Dict[Tuple[int, int], np.ndarray],
    ) -> Tuple[np.ndarray, np.ndarray]:
        nf = np.zeros_like(self.w_node)
        ef = np.zeros_like(self.w_edge)
        for v in path:
            if v in node_feats:
                nf += node_feats[v]
        for i in range(len(path) - 1):
            e = (path[i], path[i + 1])
            if e in edge_feats:
                ef += edge_feats[e]
        return nf, ef

    def fit(
        self,
        episodes: List[Dict[str, Any]],
        epochs: int = 15,
        min_len: int = 4,
        max_len: int = 10,
        len_alpha: float = 0.70,
    ) -> None:
        if not episodes:
            return
        acc_wn = np.zeros_like(self.w_node)
        acc_we = np.zeros_like(self.w_edge)
        steps = 0

        for _ in range(epochs):
            for ep in episodes:
                sub_dag = ep["sub_dag"]
                nf = ep["node_feats"]
                ef = ep["edge_feats"]
                gold_path = ep["gold_path"]
                if len(gold_path) < 2:
                    continue

                n_scores = {v: float(np.dot(self.w_node, feat)) for v, feat in nf.items()}
                e_scores = {e: float(np.dot(self.w_edge, feat)) for e, feat in ef.items()}
                pred_path = dag_viterbi(sub_dag, n_scores, e_scores, min_len, max_len, len_alpha)

                if list(pred_path) != list(gold_path):
                    gn, ge = self._path_features(gold_path, nf, ef)
                    pn, pe = self._path_features(pred_path, nf, ef)
                    self.w_node = (1.0 - self.lr * self.l2) * self.w_node + self.lr * (gn - pn)
                    self.w_edge = (1.0 - self.lr * self.l2) * self.w_edge + self.lr * (ge - pe)
                    self.w_node = np.maximum(self.w_node, 0.05)
                    self.w_edge = np.maximum(self.w_edge, 0.05)

                acc_wn += self.w_node
                acc_we += self.w_edge
                steps += 1

        if steps > 0:
            self.w_node = acc_wn / steps
            self.w_edge = acc_we / steps


def extract_top_k_diverse_paths(
    sub_dag: nx.DiGraph,
    node_feats: Dict[int, np.ndarray],
    edge_feats: Dict[Tuple[int, int], np.ndarray],
    w_node: np.ndarray,
    w_edge: np.ndarray,
    k: int = 2,
    node_penalty: float = 0.70,
    min_len: int = 4,
    max_len: int = 10,
    len_alpha: float = 0.70,
) -> List[List[int]]:
    """
    Xuất Top-K nhánh tiến hóa đa dạng (VD: nhánh BERT vs. nhánh GPT) bằng cách nhân
    hệ số phạt `node_penalty` lên các đỉnh trung gian đã đi qua ở đường đi trước.
    """
    n_scores = {v: float(np.dot(w_node, feat)) for v, feat in node_feats.items()}
    e_scores = {e: float(np.dot(w_edge, feat)) for e, feat in edge_feats.items()}
    paths: List[List[int]] = []
    seen_tuples: set[Tuple[int, ...]] = set()

    for _ in range(k):
        p = dag_viterbi(sub_dag, n_scores, e_scores, min_len, max_len, len_alpha)
        if not p:
            break
        tp = tuple(p)
        if tp in seen_tuples:
            break
        seen_tuples.add(tp)
        paths.append(p)
        for mid in p[1:-1]:
            if mid in n_scores:
                n_scores[mid] *= node_penalty
    return paths


def _build_survey_benchmark_episodes(
    nodes_df: pd.DataFrame,
    full_dag: nx.DiGraph,
    core_adj: Dict[int, List[int]],
    bm25_index: SimpleBM25,
    dense_index: DenseVectorIndex,
    embs: np.ndarray,
    years: np.ndarray,
    p_survey: np.ndarray,
    s_window: np.ndarray,
    edge_salience_map: Dict[Tuple[int, int], float],
    cfg: Dict[str, Any],
    max_topics: int = 50,
) -> List[Dict[str, Any]]:
    """Tạo các tập benchmark từ bài Survey thật (xóa bài Survey khỏi đồ thị trước khi tìm)."""
    f2_cfg = cfg["f2"]
    min_refs = int(f2_cfg.get("min_survey_refs", 15))
    top_k = int(f2_cfg.get("top_k_retrieval", 250))
    min_len = int(f2_cfg.get("min_path_len", 4))
    max_len = int(f2_cfg.get("max_path_len", 10))
    len_alpha = float(f2_cfg.get("length_penalty_alpha", 0.70))

    # Chọn bài Survey có số tài liệu tham khảo in-corpus lớn
    survey_candidates = [
        (int(idx), full_dag.in_degree(int(idx)))
        for idx, t, ps in zip(nodes_df["node_idx"], nodes_df["title"], p_survey)
        if (ps >= 0.5 or is_survey_title_regex(str(t))) and int(idx) in full_dag
    ]
    # Nếu tập nhỏ (như smoke test), hạ ngưỡng min_refs xuống linh hoạt nếu cần
    qualified = [nid for nid, deg in survey_candidates if deg >= min_refs]
    if not qualified:
        qualified = [nid for nid, deg in sorted(survey_candidates, key=lambda x: x[1], reverse=True) if deg >= 4]

    episodes: List[Dict[str, Any]] = []
    for s_idx in qualified[:max_topics]:
        title = str(nodes_df.at[s_idx, "title"])
        query = extract_topic_query_from_survey(title)
        q_vec = embs[s_idx]

        # BẮT BUỘC XÓA BÀI SURVEY S_i KHỎI ĐỒ THỊ CON
        sub_dag, rel_map = build_topic_subgraph(
            query=query,
            query_vec=q_vec,
            bm25_index=bm25_index,
            dense_index=dense_index,
            full_dag=full_dag,
            core_adj=core_adj,
            masked_node_idx=s_idx,
            top_k=top_k,
            min_path_len=min_len,
        )
        if sub_dag.number_of_nodes() < 2 or sub_dag.number_of_edges() == 0:
            continue

        norm_spc = compute_log_spc(sub_dag)
        nf, ef = compute_potentials(
            sub_dag, rel_map, q_vec, embs, years, p_survey, s_window, edge_salience_map, norm_spc
        )

        # Tạo Gold Path tham chiếu từ các bài mà Survey trích dẫn nằm trong sub_dag
        cited_by_survey = set(full_dag.predecessors(s_idx)) & set(sub_dag.nodes())
        if len(cited_by_survey) < 2:
            continue
        gold_sub = sub_dag.subgraph(cited_by_survey).copy()
        n_sc_gold = {v: float(s_window[v] + rel_map.get(v, 0.0)) for v in gold_sub.nodes()}
        e_sc_gold = {e: float(edge_salience_map.get(e, 0.2)) for e in gold_sub.edges()}
        gold_path = dag_viterbi(gold_sub, n_sc_gold, e_sc_gold, min_len=2, max_len=max_len, len_alpha=len_alpha)
        if len(gold_path) < 2:
            continue

        episodes.append(
            {
                "survey_idx": s_idx,
                "survey_paper_id": str(nodes_df.at[s_idx, "paper_id"]),
                "query": query,
                "sub_dag": sub_dag,
                "node_feats": nf,
                "edge_feats": ef,
                "gold_path": gold_path,
                "gold_milestones": cited_by_survey,
            }
        )
    return episodes


def run_f2_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy F2: trích xuất chủ đề Survey, học Averaged Perceptron và giải DAG-Viterbi."""
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))

    rpaths = cfg["resolved_paths"]
    processed_dir = Path(rpaths["processed_dir"])
    artifacts_dir = Path(rpaths["artifacts_dir"])

    nodes_df = pd.read_parquet(processed_dir / "nodes.parquet")
    edges_flow_df = pd.read_parquet(processed_dir / "edges_flow.parquet")
    f1_node_df = pd.read_parquet(processed_dir / "f1_node_oof.parquet")
    f1_edge_df = pd.read_parquet(processed_dir / "f1_edge_oof.parquet")
    embs = np.load(processed_dir / "embeddings_specter128.npy")

    t_obs = int(cfg["temporal"]["T_obs"])
    f3_path = processed_dir / f"f3_scores_{t_obs}.parquet"
    if not f3_path.exists():
        f3_files = sorted(processed_dir.glob("f3_scores_*.parquet"))
        if not f3_files:
            raise FileNotFoundError("Chưa có file f3_scores_*.parquet. Hãy chạy F3 trước F2!")
        f3_path = f3_files[-1]
    f3_df = pd.read_parquet(f3_path)

    n = len(nodes_df)
    years = nodes_df["year"].to_numpy(dtype=np.int32)
    p_survey = f1_node_df["P_survey_oof"].to_numpy(dtype=np.float32)

    s_win_map = dict(zip(f3_df["node_idx"], f3_df["S_window"]))
    s_window = np.array([float(s_win_map.get(i, 0.0)) for i in range(n)], dtype=np.float32)

    full_dag = nx.DiGraph()
    full_dag.add_nodes_from(range(n))
    edge_salience_map: Dict[Tuple[int, int], float] = {}
    core_adj: Dict[int, List[int]] = defaultdict(list)

    for u, v, w, is_str in zip(
        f1_edge_df["src_idx"],
        f1_edge_df["dst_idx"],
        f1_edge_df["w_salience_oof"],
        f1_edge_df["is_strong_edge"],
    ):
        ui, vi = int(u), int(v)
        full_dag.add_edge(ui, vi)
        edge_salience_map[(ui, vi)] = float(w)
        if bool(is_str):
            core_adj[ui].append(vi)

    corpus_texts = [
        f"{t} {a}" if ha else t
        for t, a, ha in zip(nodes_df["title"], nodes_df["abstract"], nodes_df["has_abstract"])
    ]
    bm25_index = SimpleBM25(corpus_texts)
    dense_index = DenseVectorIndex(embs)

    episodes = _build_survey_benchmark_episodes(
        nodes_df=nodes_df,
        full_dag=full_dag,
        core_adj=core_adj,
        bm25_index=bm25_index,
        dense_index=dense_index,
        embs=embs,
        years=years,
        p_survey=p_survey,
        s_window=s_window,
        edge_salience_map=edge_salience_map,
        cfg=cfg,
    )

    f2_cfg = cfg["f2"]
    min_len = int(f2_cfg.get("min_path_len", 4))
    max_len = int(f2_cfg.get("max_path_len", 10))
    len_alpha = float(f2_cfg.get("length_penalty_alpha", 0.70))
    div_k = int(f2_cfg.get("diverse_top_k", 2))
    div_pen = float(f2_cfg.get("diverse_node_penalty", 0.70))

    perceptron = AveragedStructuredPerceptron(
        lr=float(f2_cfg.get("perceptron_lr", 0.05)),
        l2=float(f2_cfg.get("perceptron_l2", 0.01)),
    )
    if len(episodes) >= 2:
        split = max(1, int(0.7 * len(episodes)))
        train_eps, test_eps = episodes[:split], episodes[split:]
    else:
        train_eps, test_eps = episodes, episodes

    perceptron.fit(
        train_eps,
        epochs=int(f2_cfg.get("perceptron_epochs", 15)),
        min_len=min_len,
        max_len=max_len,
        len_alpha=len_alpha,
    )

    sample_paths: List[Dict[str, Any]] = []
    recalls: List[float] = []
    for ep in test_eps:
        paths = extract_top_k_diverse_paths(
            sub_dag=ep["sub_dag"],
            node_feats=ep["node_feats"],
            edge_feats=ep["edge_feats"],
            w_node=perceptron.w_node,
            w_edge=perceptron.w_edge,
            k=div_k,
            node_penalty=div_pen,
            min_len=min_len,
            max_len=max_len,
            len_alpha=len_alpha,
        )
        primary = paths[0] if paths else []
        gold_m = ep["gold_milestones"]
        rec = float(len(set(primary) & gold_m)) / float(len(gold_m)) if gold_m else 0.0
        recalls.append(rec)
        sample_paths.append(
            {
                "query": ep["query"],
                "masked_survey_id": ep["survey_paper_id"],
                "milestone_recall": rec,
                "paths": [
                    [
                        {
                            "paper_id": str(nodes_df.at[nid, "paper_id"]),
                            "year": int(nodes_df.at[nid, "year"]),
                            "title": str(nodes_df.at[nid, "title"]),
                        }
                        for nid in p
                    ]
                    for p in paths
                ],
            }
        )

    out = {
        "n_episodes_total": len(episodes),
        "n_train_episodes": len(train_eps),
        "n_test_episodes": len(test_eps),
        "learned_w_node": perceptron.w_node.tolist(),
        "learned_w_edge": perceptron.w_edge.tolist(),
        "mean_milestone_recall": float(np.mean(recalls)) if recalls else 0.0,
        "sample_lineages": sample_paths[:10],
    }
    with open(artifacts_dir / "f2_lineage_results.json", "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    LOGGER.info("F2 hoàn tất: %d chủ đề, mean_milestone_recall=%.4f", len(episodes), out["mean_milestone_recall"])
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="F2: Tìm đường đi tiến hóa tri thức trên DAG")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn tới file config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_f2_pipeline(cfg)


if __name__ == "__main__":
    main()
