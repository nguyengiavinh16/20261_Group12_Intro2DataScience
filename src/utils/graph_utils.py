"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Xưởng xử lý đồ thị tốc độ cao" (Graph Engine) dùng chung cho F1, F2, F3, F4, F5.

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Đồ thị trích dẫn của chúng ta có hàng trăm nghìn bài báo (đỉnh) và hàng triệu
    mũi tên trích dẫn (cạnh). Nếu dùng cách lưu trữ thông thường thì máy tính sẽ
    rất chậm hoặc hết bộ nhớ RAM. File này cung cấp các công cụ thông minh:
    1. Biến danh sách cạnh thành "ma trận thưa CSR" (Compressed Sparse Row) — chỉ
       lưu chỗ nào có mũi tên, bỏ qua chỗ trống, giúp tính toán nhanh gấp hàng chục lần.
    2. Cắt lát đồ thị theo năm (`year <= T`): đảm bảo khi luyện mô hình ở quá khứ
       (ví dụ năm 2021), hệ thống tuyệt đối KHÔNG nhìn thấy bài báo của tương lai
       (năm 2024), gọi là chống rò rỉ dữ liệu (Data Leakage).
    3. Chạy thuật toán Local Ego-Graph PPR (< 40ms/truy vấn): chỉ cắt lấy "vùng
       hàng xóm 2 bước" quanh các bài báo neo (anchor) để lan truyền điểm uy tín,
       thay vì chạy trên cả đồ thị khổng lồ 400k bài.
    4. Tính nhanh PageRank và HITS Authority trên ma trận thưa cho F3.

ĐẦU VÀO (Input):
    - Bảng đỉnh (`nodes_df`), bảng cạnh (`edges_df`), danh sách nút neo (`anchor_ids`).

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Ánh xạ chỉ số bài báo (0..N-1) vào ma trận CSR của SciPy.
    2. Thực hiện phép nhân ma trận thưa lặp đi lặp lại (Power Iteration) cho PageRank,
       HITS và Local Ego-PPR.

ĐẦU RA (Output):
    - Ma trận CSR, từ điển điểm PPR cục bộ, vector PageRank và HITS Authority.
================================================================================
"""

from __future__ import annotations

from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


def build_csr_adjacency(
    num_nodes: int,
    src_idx: Sequence[int] | np.ndarray,
    dst_idx: Sequence[int] | np.ndarray,
    weights: Optional[Sequence[float] | np.ndarray] = None,
) -> csr_matrix:
    """Xây dựng ma trận kề thưa CSR kích thước (num_nodes, num_nodes)."""
    src = np.asarray(src_idx, dtype=np.int64)
    dst = np.asarray(dst_idx, dtype=np.int64)
    if len(src) == 0:
        return csr_matrix((num_nodes, num_nodes), dtype=np.float32)
    w = np.ones(len(src), dtype=np.float32) if weights is None else np.asarray(weights, dtype=np.float32)
    mat = csr_matrix((w, (src, dst)), shape=(num_nodes, num_nodes), dtype=np.float32)
    mat.sum_duplicates()
    return mat


def filter_graph_by_year(
    nodes_df: pd.DataFrame,
    edges_df: pd.DataFrame,
    obs_year: int,
    src_col: str = "src_idx",
    dst_col: str = "dst_idx",
    node_idx_col: str = "node_idx",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Cắt lát đồ thị nghiêm ngặt tại mốc `obs_year`:
    Chỉ giữ bài báo có `year <= obs_year` và cạnh có CẢ HAI đầu mút `<= obs_year`.
    """
    valid_nodes = nodes_df[nodes_df["year"] <= obs_year].copy()
    valid_ids = set(valid_nodes[node_idx_col].tolist())
    mask = edges_df[src_col].isin(valid_ids) & edges_df[dst_col].isin(valid_ids)
    valid_edges = edges_df[mask].copy()
    return valid_nodes, valid_edges


def local_ego_ppr(
    adj_csr: csr_matrix,
    anchor_ids: Sequence[int],
    anchor_weights: Optional[Sequence[float]] = None,
    alpha: float = 0.50,
    n_iter: int = 15,
) -> Dict[int, float]:
    """
    Thuật toán Local 2-Hop CSR Ego-Graph Personalized PageRank (< 40ms/query).
    Chỉ trích xuất đồ thị con 2-hop quanh `anchor_ids` trước khi chạy Power Iteration.
    """
    if len(anchor_ids) == 0 or adj_csr.shape[0] == 0:
        return {}
    anchors = np.asarray(anchor_ids, dtype=np.int64)
    anchors = anchors[(anchors >= 0) & (anchors < adj_csr.shape[0])]
    if len(anchors) == 0:
        return {}

    if anchor_weights is None:
        weights = np.ones(len(anchors), dtype=np.float32)
    else:
        weights = np.asarray(anchor_weights, dtype=np.float32)[: len(anchors)]

    hop1 = adj_csr[anchors].indices
    hop2 = adj_csr[np.unique(hop1)].indices if len(hop1) > 0 else np.array([], dtype=np.int64)
    sub_nodes = np.unique(np.concatenate([anchors, hop1, hop2]))
    if len(sub_nodes) == 0:
        return {}

    sub_adj = adj_csr[sub_nodes, :][:, sub_nodes]
    row_sums = np.asarray(sub_adj.sum(axis=1)).ravel()
    row_sums[row_sums == 0] = 1.0
    inv_row = 1.0 / row_sums
    p_trans = sub_adj.multiply(inv_row[:, None]).T.tocsr()

    local_idx = {int(nid): i for i, nid in enumerate(sub_nodes)}
    p0 = np.zeros(len(sub_nodes), dtype=np.float32)
    for nid, w in zip(anchors, weights):
        idx = local_idx.get(int(nid))
        if idx is not None and w > 0:
            p0[idx] += float(w)
    total = float(p0.sum())
    if total <= 0:
        return {}
    p0 /= total

    pi = p0.copy()
    for _ in range(n_iter):
        pi = (1.0 - alpha) * (p_trans @ pi) + alpha * p0

    return {int(nid): float(score) for nid, score in zip(sub_nodes, pi) if score > 0}


def compute_pagerank_csr(
    adj_csr: csr_matrix,
    alpha: float = 0.85,
    max_iter: int = 300,
    tol: float = 1e-10,
) -> np.ndarray:
    """Tính PageRank toàn đồ thị bằng ma trận thưa CSR (hội tụ nhanh trên 5M cạnh)."""
    n = adj_csr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32)
    out_deg = np.asarray(adj_csr.sum(axis=1)).ravel()
    dangling = out_deg == 0
    inv_deg = np.where(out_deg > 0, 1.0 / np.maximum(out_deg, 1e-12), 0.0)
    trans_t = adj_csr.multiply(inv_deg[:, None]).T.tocsr()

    pr = np.full(n, 1.0 / n, dtype=np.float64)
    teleport = (1.0 - alpha) / n
    for _ in range(max_iter):
        dangling_mass = alpha * float(pr[dangling].sum()) / n
        pr_next = alpha * (trans_t @ pr) + dangling_mass + teleport
        err = float(np.abs(pr_next - pr).sum())
        pr = pr_next
        if err < tol:
            break
    s = float(pr.sum())
    if s > 0:
        pr /= s
    return pr.astype(np.float32)


def compute_hits_authority_csr(
    adj_csr: csr_matrix,
    max_iter: int = 500,
    tol: float = 1e-10,
) -> Tuple[np.ndarray, np.ndarray]:
    """Tính cặp điểm HITS (Authority, Hub) trên đồ thị trích dẫn G_cite (mới -> cũ)."""
    n = adj_csr.shape[0]
    if n == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    adj_t = adj_csr.T.tocsr()
    hub = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)
    auth = np.full(n, 1.0 / np.sqrt(n), dtype=np.float64)

    for _ in range(max_iter):
        auth_next = adj_t @ hub
        norm_a = float(np.linalg.norm(auth_next))
        if norm_a > 0:
            auth_next /= norm_a
        hub_next = adj_csr @ auth_next
        norm_h = float(np.linalg.norm(hub_next))
        if norm_h > 0:
            hub_next /= norm_h
        if float(np.abs(auth_next - auth).sum()) < tol:
            auth, hub = auth_next, hub_next
            break
        auth, hub = auth_next, hub_next

    return auth.astype(np.float32), hub.astype(np.float32)


def compute_kcore_undirected(num_nodes: int, src_idx: np.ndarray, dst_idx: np.ndarray) -> np.ndarray:
    """Tính chỉ số K-core O(m) bằng thuật toán Batagelj-Zaversnik trực tiếp trên ma trận CSR đối xứng."""
    if num_nodes <= 0:
        return np.zeros(0, dtype=np.int32)
    src = np.asarray(src_idx, dtype=np.int64)
    dst = np.asarray(dst_idx, dtype=np.int64)
    if len(src) == 0:
        return np.zeros(num_nodes, dtype=np.int32)

    valid = (src >= 0) & (src < num_nodes) & (dst >= 0) & (dst < num_nodes) & (src != dst)
    src, dst = src[valid], dst[valid]
    if len(src) == 0:
        return np.zeros(num_nodes, dtype=np.int32)

    adj = csr_matrix((np.ones(len(src), dtype=np.int8), (src, dst)), shape=(num_nodes, num_nodes), dtype=np.int8)
    sym = ((adj + adj.T) > 0).astype(np.int8).tocsr()
    sym.setdiag(0)
    sym.eliminate_zeros()

    indptr = sym.indptr.tolist()
    indices = sym.indices.tolist()
    deg = np.diff(sym.indptr).astype(np.int64)
    max_deg = int(deg.max()) if num_nodes > 0 else 0

    order = np.argsort(deg, kind="stable")
    vert = order.tolist()
    pos = np.empty(num_nodes, dtype=np.int64)
    pos[order] = np.arange(num_nodes, dtype=np.int64)
    pos_list = pos.tolist()

    cnt = np.bincount(deg, minlength=max_deg + 1)
    bin_start = np.concatenate([[0], np.cumsum(cnt)[:-1]]).tolist()
    deg_list = deg.tolist()

    for i in range(num_nodes):
        v = vert[i]
        dv = deg_list[v]
        for u in indices[indptr[v] : indptr[v + 1]]:
            du = deg_list[u]
            if du > dv:
                pu = pos_list[u]
                pw = bin_start[du]
                w = vert[pw]
                if u != w:
                    pos_list[u] = pw
                    pos_list[w] = pu
                    vert[pu] = w
                    vert[pw] = u
                bin_start[du] += 1
                deg_list[u] = du - 1

    return np.asarray(deg_list, dtype=np.int32)
