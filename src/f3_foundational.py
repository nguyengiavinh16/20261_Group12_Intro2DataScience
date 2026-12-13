"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Thước đo công trình nền tảng & dự báo ảnh hưởng tương lai" (Giai đoạn F3).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Có những bài báo được nhắc tên rất nhiều chỉ vì nó mới ra hoặc dễ dùng,
    nhưng lại có những bài báo là "viên gạch nền móng" khai sinh cả một hướng
    nghiên cứu (ví dụ bài Transformer năm 2017). Làm sao phân biệt hai loại này?
    File này chấm điểm mọi bài báo theo 2 nhóm tiêu chí kết hợp:
    1. **Uy tín (Authority - `A_score`):** Bài này có được nhiều bài báo uy tín
       khác trích dẫn không? (dựa vào `in_degree`, `PageRank`, `HITS`, `K-core` CSR).
    2. **Tính nền tảng (Foundation - `F_score`):**
       - *Độ lan tỏa ngữ nghĩa (`breadth`):* Độ phân tán embedding của các bài
         trích dẫn (Empirical Bayes shrinkage), kèm `breadth_venue` và phân bố cụm.
       - *Tuổi thọ (`longevity`):* Số năm phân biệt bài này tiếp tục được trích dẫn.
       - *Con cháu trực hệ (`desc_3hop`):* Số hậu duệ phân biệt trong H bước trên
         đồ thị cạnh mạnh `G_core` (nhân ma trận thưa theo chunk).
       - *Bằng chứng kế thừa (`credit_evidence`):* Lan truyền tín dụng đa bước có
         chuẩn hóa theo từng bài trích dẫn từ `w_salience_oof` (F1).

    ĐẶC BIỆT QUAN TRỌNG:
    - Cắt lát đồ thị nghiêm ngặt tại **mốc thời gian `obs_year = T`** (2021, 2023,
      2026) để F4 và F5 không bao giờ nhìn trộm tương lai.
    - Xếp hạng phân vị chuẩn chỉ tính trên nhóm bài đủ điều kiện (`eligible`:
      đủ tuổi & đủ bằng chứng trích dẫn) để không bị dồn đáy bởi bài 0 trích dẫn.
    - Xuất `S_seminal`, `S_seminal_cohort` (trong cohort `năm × cụm` có fallback
      về `năm`), và `S_window` (chỉ xét đúng cửa sổ W năm đầu đời, công bằng tuổi),
      cùng các cột `*_strict` giữ `NaN` ngoài tập đủ điều kiện để chẩn đoán.
    - Chẩn đoán thiên kiến tuổi `rho(year)`, độ bão hòa descendants, góc phần tư
      (`quadrant`), đặt tên cụm bằng `c-TF-IDF`, kiểm định Ground Truth 3 tầng và
      nhánh ML dự báo tăng trưởng (`LGBMRegressor` + `LGBMRanker` chia query
      <= 2000 dòng để tránh giới hạn 10,000 của LightGBM).

ĐẦU VÀO (Input):
    - `nodes.parquet`, `edges_cite.parquet`, `edges_flow.parquet`,
      `embeddings_specter128.npy` (từ F0).
    - `f1_node_oof.parquet`, `f1_edge_oof.parquet` (từ F1).
    - (Tùy chọn) `data/ground_truth/f3_tot_awards.csv`, `f3_best_papers.csv`,
      `f3_oral_vs_poster.csv`.

ĐẦU RA (Output) - Lưu tại `data/processed/` và `artifacts/`:
    - `f3_scores_2021.parquet`, `f3_scores_2023.parquet`, `f3_scores_2026.parquet`.
    - `artifacts/f3_eval_report.json`: kiểm định 3 tầng, chẩn đoán & ML.
    - `artifacts/f3_clusters.csv`: mô tả các cụm chủ đề (c-TF-IDF + đại diện).

CÁCH CHẠY NHANH:
    python src/f3_foundational.py --config configs/config.yaml
================================================================================
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.stats import spearmanr
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer
from sklearn.metrics import davies_bouldin_score, silhouette_score
from sklearn.preprocessing import normalize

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

NAME_STOP = set(ENGLISH_STOP_WORDS) | {
    "paper", "propose", "proposed", "method", "methods", "approach", "approaches",
    "novel", "new", "using", "based", "result", "results", "show", "shows",
    "demonstrate", "demonstrates", "present", "presents", "work", "task", "tasks",
    "existing", "experiments", "extensive", "however", "recent", "problem",
    "performance", "state", "art", "outperforms", "achieves", "achieve",
    "significantly", "effectiveness", "introduce", "introduced", "address",
    "challenging", "various", "well", "also", "different", "specific", "use",
    "used", "able", "http", "https", "www", "code", "available", "benchmark",
    "benchmarks", "dataset", "datasets", "mathbf", "mathcal", "mathrm", "mathbb",
    "textbf", "usepackage", "frac", "begin", "sep", "cite", "et", "al", "ref",
    "fig", "figure", "table", "arxiv", "preprint", "abstract", "pdf", "github", "com",
    "model", "models", "data", "learning", "network", "networks", "neural", "deep",
    "algorithm", "algorithms", "training", "information", "features", "feature",
    "representation", "representations", "framework", "system", "systems", "study",
    "analysis", "high", "large", "small", "real", "world", "time", "multi", "end",
    "scale", "level", "driven", "aware", "guided", "via", "towards",
}


def _pct_global(values: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    """Tính thứ hạng phân vị trong (0, 1] chỉ trên tập `mask` (ngoài mask trả về NaN)."""
    s = pd.Series(values, dtype=np.float64)
    if mask is not None:
        s = s.where(mask)
    return s.rank(pct=True).to_numpy(dtype=np.float64)


def _pct_group(values: np.ndarray, keys: Any, mask: np.ndarray) -> np.ndarray:
    """Tính thứ hạng phân vị trong (0, 1] theo từng nhóm trên tập `mask`."""
    arr = np.where(mask, np.asarray(values, dtype=np.float64), np.nan)
    return pd.Series(arr, dtype=np.float64).groupby(keys).rank(pct=True).to_numpy(dtype=np.float64)


def _weighted_mean_pct(pct_cols: List[np.ndarray], weights: List[float]) -> np.ndarray:
    """Trung bình có trọng số các phân vị, bỏ qua NaN và tự chuẩn hóa tổng trọng số hợp lệ."""
    if not pct_cols:
        return np.zeros(0, dtype=np.float64)
    arr = np.vstack([np.asarray(c, dtype=np.float64) for c in pct_cols])
    w = np.asarray(weights, dtype=np.float64)[:, None]
    valid = ~np.isnan(arr)
    w_mat = np.where(valid, w, 0.0)
    w_sum = w_mat.sum(axis=0)
    num = np.where(valid, arr * w, 0.0).sum(axis=0)
    out = np.full(arr.shape[1], np.nan, dtype=np.float64)
    ok = w_sum > 0.0
    out[ok] = num[ok] / w_sum[ok]
    return out


def _semantic_dispersion_csr(
    flow_mat: csr_matrix,
    embs: Optional[np.ndarray],
    has_emb: np.ndarray,
    shrink_m: float = 5.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    Đo độ phân tán ngữ nghĩa (1 - cosine trung bình giữa các cặp bài trích dẫn)
    kèm Empirical Bayes shrinkage hướng về prior toàn cục.
    flow_mat[u, v] = 1 nghĩa là bài mới v trích dẫn bài cũ u.
    """
    n = flow_mat.shape[0]
    if n == 0 or embs is None or not bool(np.any(has_emb)):
        return np.zeros(n, dtype=np.float64), np.full(n, np.nan, dtype=np.float64), 0.0

    e_norm = np.zeros_like(embs, dtype=np.float32)
    valid_rows = has_emb.astype(bool)
    e_norm[valid_rows] = normalize(embs[valid_rows].astype(np.float32), norm="l2")

    he = valid_rows.astype(np.float32)
    s_vec = flow_mat @ e_norm
    ne = np.asarray(flow_mat @ he).ravel().astype(np.float64)
    sq = np.einsum("ij,ij->i", s_vec, s_vec).astype(np.float64)

    ok = ne >= 2.0
    disp = np.full(n, np.nan, dtype=np.float64)
    disp[ok] = np.clip(1.0 - (sq[ok] - ne[ok]) / (ne[ok] * (ne[ok] - 1.0)), 0.0, 2.0)

    if not bool(ok.any()):
        return np.zeros(n, dtype=np.float64), disp, 0.0

    prior = float(np.nansum(disp[ok] * ne[ok]) / max(float(ne[ok].sum()), 1.0))
    w = np.where(ok, ne, 0.0)
    shrunk = (w * np.nan_to_num(disp, nan=prior) + float(shrink_m) * prior) / (w + float(shrink_m))
    return shrunk, disp, prior


def _reach_counts_csr(
    flow_mat: csr_matrix,
    hops: int,
    years: np.ndarray,
    window: Optional[int] = None,
    chunk: int = 20000,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Đếm số hậu duệ phân biệt tối đa `hops` bước bằng nhân ma trận thưa theo chunk.
    flow_mat[u, v] = 1 nếu v trích dẫn u. Nếu có `window`, đếm thêm số hậu duệ trong (0, window].
    """
    n = flow_mat.shape[0]
    cnt = np.zeros(n, dtype=np.int32)
    cnt_w = np.zeros(n, dtype=np.int32)
    if n == 0 or flow_mat.nnz == 0 or hops <= 0:
        return cnt, cnt_w

    fb = flow_mat.tocsr().astype(np.float32)
    fb.setdiag(0)
    fb.eliminate_zeros()
    if fb.nnz == 0:
        return cnt, cnt_w
    fb.data[:] = 1.0

    for s in range(0, n, chunk):
        r_mat = fb[s : s + chunk].tocsr()
        cur = r_mat
        reach = r_mat.copy()
        for _ in range(2, hops + 1):
            cur = cur @ fb
            if cur.nnz == 0:
                break
            cur.data[:] = 1.0
            reach = reach + cur
            reach.data[:] = 1.0

        coo = reach.tocoo()
        u_glob = coo.row + s
        z_glob = coo.col
        non_self = u_glob != z_glob
        if bool(non_self.any()):
            u_valid = u_glob[non_self]
            z_valid = z_glob[non_self]
            cnt += np.bincount(u_valid, minlength=n).astype(np.int32)
            if window is not None:
                diff = years[z_valid] - years[u_valid]
                msk = (diff >= 1) & (diff <= window)
                if bool(msk.any()):
                    cnt_w += np.bincount(u_valid[msk], minlength=n).astype(np.int32)

    return cnt, cnt_w


def _per_citing_normalize(
    citing: np.ndarray,
    edge_weights: np.ndarray,
    n_nodes: int,
    floor: float = 1e-3,
) -> np.ndarray:
    """Chuẩn hóa trọng số cạnh sao cho mỗi bài trích dẫn phân bổ tổng 1 đơn vị cho các tài liệu tham khảo."""
    if len(citing) == 0:
        return np.zeros(0, dtype=np.float64)
    w = np.maximum(np.asarray(edge_weights, dtype=np.float64), floor)
    tot = np.bincount(citing, weights=w, minlength=n_nodes)
    return w / np.maximum(tot[citing], 1e-12)


def _credit_flow_csr(
    n_nodes: int,
    cited: np.ndarray,
    citing: np.ndarray,
    weights: np.ndarray,
    gamma: float = 0.50,
    tol: float = 1e-9,
    max_iter: int = 200,
) -> np.ndarray:
    """Lan truyền tín dụng đa bước: f(u) = sum_{v cites u} w(v->u) * (1 + gamma * f(v))."""
    if n_nodes == 0 or len(cited) == 0:
        return np.zeros(n_nodes, dtype=np.float64)
    mat = csr_matrix((weights, (cited, citing)), shape=(n_nodes, n_nodes), dtype=np.float64)
    f = np.zeros(n_nodes, dtype=np.float64)
    for _ in range(max_iter):
        fn = mat @ (1.0 + float(gamma) * f)
        err = float(np.abs(fn - f).max())
        f = fn
        if err < tol:
            break
    return f


def _cluster_snapshot(
    sub_nodes: pd.DataFrame,
    sub_embs: Optional[np.ndarray],
    n_clusters: Optional[int],
    min_cluster_size: int,
    seed: int,
    min_abstract_len: int = 50,
    obs_year: Optional[int] = None,
) -> Tuple[np.ndarray, Dict[str, Any]]:
    """
    Phân cụm chủ đề bằng KMeans/MiniBatchKMeans trên lát cắt `year <= obs_year` (không leakage).
    Chỉ fit tâm cụm trên bài trong corpus (`in_corpus`) có độ dài abstract >= `min_abstract_len`,
    sau đó gán tất cả node có embedding hợp lệ vào tâm gần nhất.
    Trả về nhãn cụm (-1 nếu không có embedding hợp lệ) và thống kê chất lượng cụm.
    """
    n = len(sub_nodes)
    if n == 0 or sub_embs is None or len(sub_embs) != n:
        return np.full(n, -1, dtype=np.int32), {"status": "no_embeddings"}

    norms = np.linalg.norm(sub_embs, axis=1)
    has_emb = np.isfinite(norms) & (norms > 1e-8) & np.all(np.isfinite(sub_embs), axis=1)
    idx = np.where(has_emb)[0]
    if len(idx) < 10:
        return np.full(n, -1, dtype=np.int32), {"status": "insufficient_embeddings", "n_valid": int(len(idx))}

    z = normalize(sub_embs[idx].astype(np.float32), norm="l2")
    if "in_corpus" in sub_nodes.columns:
        in_corpus_idx = sub_nodes["in_corpus"].to_numpy(dtype=bool)[idx]
    else:
        in_corpus_idx = np.ones(len(idx), dtype=bool)

    if "abstract" in sub_nodes.columns:
        abs_len_all = sub_nodes["abstract"].fillna("").astype(str).str.strip().str.len().to_numpy()
        has_abs = (abs_len_all >= int(min_abstract_len))[idx]
    elif "has_abstract" in sub_nodes.columns:
        has_abs = sub_nodes["has_abstract"].to_numpy(dtype=bool)[idx]
    else:
        has_abs = np.ones(len(idx), dtype=bool)

    fit_cand = has_abs & in_corpus_idx

    if n_clusters is None:
        n_fit_est = int(fit_cand.sum()) if int(fit_cand.sum()) >= 30 else len(z)
        k_min = 6
        k_max = min(40, max(k_min + 1, n_fit_est // 15))
        if n_fit_est < 50 or k_max <= k_min:
            k = max(2, min(4, n_fit_est // 5))
        else:
            ks = list(range(k_min, k_max + 1, 2))
            z_sel = z[fit_cand] if int(fit_cand.sum()) >= 30 else (z[in_corpus_idx] if int(in_corpus_idx.sum()) >= 30 else z)
            rng = np.random.RandomState(seed)
            sidx = rng.choice(len(z_sel), size=min(len(z_sel), 8000), replace=False)
            res = []
            for kc in ks:
                km_c = (
                    MiniBatchKMeans(n_clusters=kc, n_init=3, batch_size=8192, random_state=seed)
                    if len(z_sel) > 50000
                    else KMeans(n_clusters=kc, n_init=3, random_state=seed)
                )
                lab_c = km_c.fit_predict(z_sel)
                ls = lab_c[sidx]
                if len(np.unique(ls)) < 2:
                    continue
                sil = float(silhouette_score(z_sel[sidx], ls, metric="cosine"))
                res.append((kc, sil))
            if res:
                best_sil = max(r[1] for r in res)
                k = min(r[0] for r in res if r[1] >= best_sil - 0.003)
            else:
                k = max(2, min(4, n_fit_est // 5))
    else:
        k = int(n_clusters)

    k_init = int(k)
    fit_m = fit_cand.copy()
    k = min(k, max(2, len(z) // 5))
    if int(fit_m.sum()) < max(30, 3 * k):
        if int(in_corpus_idx.sum()) >= max(30, 3 * k):
            fit_m = in_corpus_idx.copy()
        else:
            fit_m[:] = True
    z_fit = z[fit_m]
    k = min(k, max(2, len(z_fit) // 5))

    if k < 2 or len(z_fit) < 4:
        cluster = np.full(n, -1, dtype=np.int32)
        cluster[idx] = 0
        return cluster, {"status": "single_cluster", "k": 1, "n_valid": int(len(idx))}

    km = (
        MiniBatchKMeans(n_clusters=k, n_init=5, batch_size=8192, random_state=seed)
        if len(z_fit) > 50000
        else KMeans(n_clusters=k, n_init=10, random_state=seed)
    )
    km.fit(z_fit)
    lab = km.predict(z)

    # Gộp các cụm quá nhỏ khi tập đủ lớn
    if len(z) >= 200:
        tiny_thresh = max(int(min_cluster_size), int(0.003 * len(z)))
        for _ in range(5):
            sizes = np.bincount(lab, minlength=int(lab.max()) + 1)
            tiny = np.where(sizes < tiny_thresh)[0]
            if len(tiny) == 0 or len(tiny) == len(sizes):
                break
            cent = normalize(
                np.vstack([z[lab == j].mean(0) if sizes[j] else np.zeros(z.shape[1], dtype=np.float32) for j in range(len(sizes))])
            )
            keep = np.setdiff1d(np.arange(len(sizes)), tiny)
            for j in tiny:
                msk = lab == j
                lab[msk] = keep[np.argmax(z[msk] @ cent[keep].T, axis=1)]
            _, lab = np.unique(lab, return_inverse=True)

    k_final = int(lab.max()) + 1
    cluster = np.full(n, -1, dtype=np.int32)
    cluster[idx] = lab.astype(np.int32)

    LOGGER.info(
        "F3 Cluster (T=%s): fit KMeans trên %d node corpus có abstract >= %d ký tự (tổng %d node hợp lệ, k_init=%d -> k_final=%d)",
        str(obs_year) if obs_year is not None else "?",
        int(len(z_fit)),
        int(min_abstract_len),
        int(len(idx)),
        int(k_init),
        int(k_final),
    )

    info: Dict[str, Any] = {
        "status": "clustered",
        "k": k_final,
        "k_init": k_init,
        "k_final": k_final,
        "n_valid": int(len(idx)),
        "n_fit": int(len(z_fit)),
        "n_corpus_fit": int(len(z_fit)),
        "min_abstract_len": int(min_abstract_len),
    }
    if k_final >= 2 and len(z) >= 20:
        rng = np.random.RandomState(seed)
        ss = rng.choice(len(z), size=min(len(z), 8000), replace=False)
        if len(np.unique(lab[ss])) >= 2:
            info["silhouette_cosine"] = float(silhouette_score(z[ss], lab[ss], metric="cosine"))
            info["davies_bouldin"] = float(davies_bouldin_score(z[ss], lab[ss]))
    return cluster, info


def _name_clusters_ctfidf(
    sub_nodes: pd.DataFrame,
    clusters: np.ndarray,
    sub_embs: Optional[np.ndarray],
    s_seminal_strict: np.ndarray,
    top_terms: int = 15,
    in_corpus: Optional[np.ndarray] = None,
    eligible_mask: Optional[np.ndarray] = None,
    cluster_names_map: Optional[Dict[int, str]] = None,
) -> pd.DataFrame:
    """Đặt tên cụm tự động bằng c-TF-IDF (title + abstract) kèm 3 bài đại diện gần tâm cụm."""
    if len(clusters) == 0 or int(clusters.max()) < 0 or sub_embs is None:
        return pd.DataFrame()

    k = int(clusters.max()) + 1
    titles = sub_nodes["title"].fillna("").astype(str).to_numpy()
    if "abstract" in sub_nodes.columns:
        abstracts = sub_nodes["abstract"].fillna("").astype(str).to_numpy()
    else:
        abstracts = np.full(len(sub_nodes), "", dtype=object)
    texts_all = np.array([(t + ". " + a).strip().lower() for t, a in zip(titles, abstracts)], dtype=object)
    docs = [" ".join(texts_all[clusters == j]) for j in range(k)]

    has_vocab = True
    try:
        cv = CountVectorizer(
            ngram_range=(1, 2),
            stop_words=list(NAME_STOP),
            max_features=150000,
            token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z0-9\-]{2,}\b",
        )
        x_mat = cv.fit_transform(docs).astype(np.float64)
        vocab = np.array(cv.get_feature_names_out())
        tf = normalize(x_mat, norm="l1")
        tot = np.asarray(x_mat.sum(0)).ravel()
        idf = np.log(1.0 + x_mat.sum() / max(k, 1) / np.maximum(tot, 1.0))
        score = tf.multiply(idf).tocsr()
    except ValueError:
        has_vocab = False
        vocab = np.array([])
        score = None

    years = sub_nodes["year"].to_numpy(dtype=np.float64)
    e_norm = normalize(np.nan_to_num(sub_embs.astype(np.float32), nan=0.0), norm="l2")
    rows = []
    for j in range(k):
        m_idx = np.where(clusters == j)[0]
        if len(m_idx) == 0:
            continue
        terms: List[str] = []
        if has_vocab and score is not None:
            r = score.getrow(j)
            order = np.argsort(-r.data)
            for t in vocab[r.indices[order]]:
                if any(t in s or s in t for s in terms):
                    continue
                terms.append(str(t))
                if len(terms) == top_terms:
                    break
        cen = e_norm[m_idx].mean(axis=0)
        cen /= float(np.linalg.norm(cen)) + 1e-12
        top = m_idx[np.argsort(-(e_norm[m_idx] @ cen))[:3]]
        rep_titles = " || ".join((titles[i][:89] + "…") if len(titles[i]) > 90 else titles[i] for i in top)
        s_vals = s_seminal_strict[m_idx]
        mean_s = float(np.nanmean(s_vals)) if np.isfinite(s_vals).any() else float("nan")
        n_corp = int(in_corpus[m_idx].sum()) if in_corpus is not None else int(len(m_idx))
        n_elig = int(eligible_mask[m_idx].sum()) if eligible_mask is not None else int(np.isfinite(s_vals).sum())
        rows.append(
            {
                "cluster": int(j),
                "size": int(len(m_idx)),
                "n_corpus": n_corp,
                "n_eligible": n_elig,
                "year_median": float(np.nanmedian(years[m_idx])) if np.isfinite(years[m_idx]).any() else float("nan"),
                "suggested_name": " / ".join(terms[:3]) if terms else f"Cluster {j}",
                "final_name": str(cluster_names_map.get(int(j), "")) if cluster_names_map else "",
                "keywords": ", ".join(terms),
                "representative_titles": rep_titles,
                "mean_S_seminal": mean_s,
            }
        )
    return pd.DataFrame(rows)


def _safe_spearman(x: np.ndarray, y: np.ndarray) -> Optional[float]:
    ok = np.isfinite(x) & np.isfinite(y)
    if int(ok.sum()) <= 3:
        return None
    if np.all(x[ok] == x[ok][0]) or np.all(y[ok] == y[ok][0]):
        return None
    rho = float(spearmanr(x[ok], y[ok])[0])
    return rho if np.isfinite(rho) else None


def _compute_diagnostics(out_df: pd.DataFrame, obs_year: int, later_papers: np.ndarray) -> Dict[str, Any]:
    """Chẩn đoán thiên kiến tuổi, độ bão hòa descendants, tương quan A-F và phân bố trạng thái."""
    el_mask = (out_df["status"] == "eligible").to_numpy()
    yrs = out_df["year"].to_numpy(dtype=np.float64)

    age_bias_rho: Dict[str, Optional[float]] = {}
    for col in (
        "in_degree",
        "pagerank",
        "hits_authority",
        "k_core",
        "breadth",
        "breadth_venue",
        "breadth_entropy",
        "longevity",
        "desc_3hop",
        "credit_evidence",
        "A_score_strict",
        "F_score_strict",
        "S_seminal_strict",
        "S_seminal_cohort_strict",
    ):
        vals = out_df[col].to_numpy(dtype=np.float64)
        age_bias_rho[col] = _safe_spearman(yrs[el_mask], vals[el_mask])

    win_mask = np.isfinite(out_df["S_window_strict"].to_numpy(dtype=np.float64))
    age_bias_rho["S_window_strict"] = _safe_spearman(
        yrs[win_mask], out_df["S_window_strict"].to_numpy(dtype=np.float64)[win_mask]
    )

    long_vals = out_df["longevity"].to_numpy(dtype=np.float64)
    max_longevity_all = float(np.nanmax(long_vals)) if len(long_vals) else 0.0
    max_longevity_eligible = float(np.nanmax(long_vals[el_mask])) if bool(el_mask.any()) else 0.0

    summary_cols = [
        "in_degree",
        "pagerank",
        "hits_authority",
        "k_core",
        "breadth",
        "breadth_venue",
        "longevity",
        "desc_3hop",
        "credit_evidence",
        "A_score_strict",
        "F_score_strict",
        "S_seminal_strict",
        "S_seminal_cohort_strict",
        "S_window_strict",
    ]
    metric_summary: Dict[str, Dict[str, Optional[float]]] = {}
    for col in summary_cols:
        mask_use = win_mask if col == "S_window_strict" else el_mask
        vals = out_df[col].to_numpy(dtype=np.float64)[mask_use]
        vals = vals[np.isfinite(vals)]
        if len(vals) > 0:
            metric_summary[col] = {
                "n": int(len(vals)),
                "mean": float(vals.mean()),
                "median": float(np.median(vals)),
                "p90": float(np.percentile(vals, 90)),
                "p99": float(np.percentile(vals, 99)),
                "max": float(vals.max()),
            }
        else:
            metric_summary[col] = {"n": 0, "mean": None, "median": None, "p90": None, "p99": None, "max": None}

    mat_cols = [
        "in_degree", "pagerank", "hits_authority", "k_core",
        "breadth", "longevity", "desc_3hop", "credit_evidence",
        "A_score_strict", "F_score_strict",
        "S_seminal_strict", "S_seminal_cohort_strict", "S_window_strict",
    ]
    spearman_matrix: Dict[str, Dict[str, Optional[float]]] = {}
    el_arrays = {c: out_df[c].to_numpy(dtype=np.float64)[el_mask] for c in mat_cols}
    for c1 in mat_cols:
        spearman_matrix[c1] = {}
        for c2 in mat_cols:
            spearman_matrix[c1][c2] = 1.0 if c1 == c2 else _safe_spearman(el_arrays[c1], el_arrays[c2])

    top100_stats: Dict[str, Dict[str, Optional[float]]] = {}
    for col in ("S_seminal_strict", "S_seminal_cohort_strict", "S_window_strict"):
        sub = out_df.dropna(subset=[col]).sort_values(col, ascending=False).head(100)
        if len(sub) > 0:
            top100_stats[col] = {
                "median_year": float(sub["year"].median()),
                "pct_older_than_10y": float((sub["year"] < obs_year - 10).mean()),
            }
        else:
            top100_stats[col] = {"median_year": None, "pct_older_than_10y": None}

    a_strict = out_df["A_score_strict"].to_numpy(dtype=np.float64)
    f_strict = out_df["F_score_strict"].to_numpy(dtype=np.float64)
    spearman_af = _safe_spearman(a_strict[el_mask], f_strict[el_mask])

    desc_vals = out_df["desc_3hop"].to_numpy(dtype=np.float64)
    sat = np.where(later_papers > 0, desc_vals / np.maximum(later_papers, 1), np.nan)
    sat_fin = sat[np.isfinite(sat)]
    sat_stats = {
        "mean": float(sat_fin.mean()) if len(sat_fin) else 0.0,
        "p90": float(np.percentile(sat_fin, 90)) if len(sat_fin) else 0.0,
        "p99": float(np.percentile(sat_fin, 99)) if len(sat_fin) else 0.0,
        "pct_gt_50pct": float((sat_fin > 0.50).mean()) if len(sat_fin) else 0.0,
    }
    pct_desc_zero = float((desc_vals[el_mask] == 0).mean()) if bool(el_mask.any()) else 1.0

    return {
        "obs_year": int(obs_year),
        "n_eligible": int(el_mask.sum()),
        "n_window_strict": int(win_mask.sum()),
        "eligible_median_year": float(np.median(yrs[el_mask])) if bool(el_mask.any()) else None,
        "max_longevity_all": max_longevity_all,
        "max_longevity_eligible": max_longevity_eligible,
        "spearman_A_F": spearman_af,
        "age_bias_rho": age_bias_rho,
        "metric_summary": metric_summary,
        "spearman_matrix": spearman_matrix,
        "top100_age_stats": top100_stats,
        "desc_saturation": sat_stats,
        "pct_eligible_desc_zero": pct_desc_zero,
        "status_counts": {str(k): int(v) for k, v in out_df["status"].value_counts().items()},
        "cohort_level_counts": {str(k): int(v) for k, v in out_df["cohort_level"].value_counts().items()},
        "quadrant_counts": {str(k): int(v) for k, v in out_df["quadrant"].value_counts().items()},
    }


def compute_f3_scores(
    nodes_df: pd.DataFrame,
    edges_cite_df: pd.DataFrame,
    edges_flow_df: pd.DataFrame,
    f1_node_df: pd.DataFrame,
    f1_edge_df: pd.DataFrame,
    obs_year: int,
    cfg: Dict[str, Any],
    use_kcore_override: Optional[bool] = None,
    embeddings: Optional[np.ndarray] = None,
) -> pd.DataFrame:
    """
    Tính toàn bộ chỉ số Authority + Foundation tại lát cắt thời gian `obs_year = T`.
    Đảm bảo KHÔNG sử dụng bất kỳ bài báo hoặc cạnh nào có `year > obs_year`.
    """
    f3_cfg = cfg["f3"]
    auth_w = f3_cfg["authority_weights"]
    found_w = f3_cfg["foundation_weights"]
    use_kcore = bool(f3_cfg.get("use_kcore", True)) if use_kcore_override is None else use_kcore_override
    w_auth = float(f3_cfg.get("w_auth", 0.50))
    window_years = int(f3_cfg.get("window_years", 5))
    min_age = int(f3_cfg.get("min_age", 2))
    min_citers = int(f3_cfg.get("min_citers", 5))
    min_cohort = int(f3_cfg.get("min_cohort", 30))
    shrink_m = float(f3_cfg.get("shrink_m", 5.0))
    credit_gamma = float(f3_cfg.get("credit_gamma", 0.50))
    core_hops = int(f3_cfg.get("core_hops", 3))
    n_clusters_cfg = f3_cfg.get("n_clusters", 20)
    n_clusters = int(n_clusters_cfg) if n_clusters_cfg is not None else None
    min_cluster_size = int(f3_cfg.get("min_cluster_size", 10))
    cluster_min_abstract_len = int(f3_cfg.get("cluster_min_abstract_len", 50))
    survey_p_thresh = float(f3_cfg.get("survey_prob_thresh", 0.50))
    survey_min_out = int(f3_cfg.get("survey_min_out_deg", 15))
    survey_penalty = float(f3_cfg.get("survey_penalty", 0.50))
    seed = int(cfg.get("seed", 42))

    LOGGER.info(
        "F3 Config: obs_year=%d | k=%s | min_age=%d | min_citers=%d | min_cohort=%d | cluster_min_abs=%d | window_years=%d | w_auth=%.2f",
        int(obs_year),
        str(n_clusters),
        min_age,
        min_citers,
        min_cohort,
        cluster_min_abstract_len,
        window_years,
        w_auth,
    )

    # Tự nạp embeddings nếu chưa truyền vào và file tồn tại
    if embeddings is None:
        proc_dir_str = cfg.get("resolved_paths", {}).get("processed_dir")
        if proc_dir_str:
            emb_path = Path(proc_dir_str) / "embeddings_specter128.npy"
            if emb_path.exists():
                embeddings = np.load(emb_path)

    sub_nodes, sub_cite = filter_graph_by_year(nodes_df, edges_cite_df, obs_year, "src_idx", "dst_idx", "node_idx")
    _, sub_flow = filter_graph_by_year(nodes_df, edges_flow_df, obs_year, "src_idx", "dst_idx", "node_idx")

    # Ánh xạ lại chỉ số cục bộ 0..M-1
    sub_nodes = sub_nodes.sort_values("node_idx").reset_index(drop=True)
    m = len(sub_nodes)
    orig_idx = sub_nodes["node_idx"].to_numpy(dtype=np.int64)
    orig_to_local = {int(oid): i for i, oid in enumerate(orig_idx)}

    cite_src = sub_cite["src_idx"].map(orig_to_local).to_numpy(dtype=np.int64)
    cite_dst = sub_cite["dst_idx"].map(orig_to_local).to_numpy(dtype=np.int64)
    flow_src = sub_flow["src_idx"].map(orig_to_local).to_numpy(dtype=np.int64)  # old/cited
    flow_dst = sub_flow["dst_idx"].map(orig_to_local).to_numpy(dtype=np.int64)  # new/citing

    # Lát cắt embedding cho đúng sub_nodes
    sub_embs: Optional[np.ndarray] = None
    has_emb = np.zeros(m, dtype=bool)
    if embeddings is not None and m > 0 and len(embeddings) > int(orig_idx.max()):
        sub_embs = np.asarray(embeddings[orig_idx], dtype=np.float32)
        norms = np.linalg.norm(sub_embs, axis=1)
        has_emb = np.isfinite(norms) & (norms > 1e-8) & np.all(np.isfinite(sub_embs), axis=1)

    # 1. Authority trên G_cite (src=new -> dst=old)
    adj_cite = build_csr_adjacency(m, cite_src, cite_dst)
    in_degree = np.asarray(adj_cite.sum(axis=0)).ravel().astype(np.int32)
    out_degree_cite = np.asarray(adj_cite.sum(axis=1)).ravel().astype(np.int32)
    pagerank = compute_pagerank_csr(adj_cite, alpha=0.85, max_iter=300, tol=1e-10)
    hits_auth, _ = compute_hits_authority_csr(adj_cite, max_iter=500, tol=1e-10)
    k_core = compute_kcore_undirected(m, cite_src, cite_dst) if use_kcore else np.zeros(m, dtype=np.int32)

    # 2. Phân cụm chủ đề trên snapshot (phục vụ cohort year x cluster & breadth phụ)
    clusters, cluster_info = _cluster_snapshot(
        sub_nodes,
        sub_embs,
        n_clusters,
        min_cluster_size,
        seed,
        min_abstract_len=cluster_min_abstract_len,
        obs_year=obs_year,
    )

    # 3. Nối tín hiệu F1 (P_survey_oof, w_salience_oof, is_strong_edge)
    years_local = sub_nodes["year"].to_numpy(dtype=np.int32)
    venues_local = sub_nodes["venue"].astype(str).tolist()
    f1_node_map = dict(zip(f1_node_df["node_idx"].astype(int), f1_node_df["P_survey_oof"].astype(float)))
    p_survey_local = np.array([float(f1_node_map.get(int(oid), 0.0)) for oid in orig_idx], dtype=np.float32)

    f1_edge_sub = sub_flow.merge(
        f1_edge_df[["src_idx", "dst_idx", "w_salience_oof", "is_strong_edge"]],
        on=["src_idx", "dst_idx"],
        how="left",
    )
    w_salience = f1_edge_sub["w_salience_oof"].fillna(0.20).to_numpy(dtype=np.float64)
    is_strong_edge = f1_edge_sub["is_strong_edge"].fillna(False).to_numpy(dtype=bool)

    # 4. Ma trận dòng chảy F_flow[cited, citing] = 1 (flow_src -> flow_dst)
    flow_mat = build_csr_adjacency(m, flow_src, flow_dst)
    core_mat = build_csr_adjacency(m, flow_src[is_strong_edge], flow_dst[is_strong_edge])

    # Breadth: venue count + semantic dispersion (chính nếu có embedding) + cluster entropy
    if len(cite_src) > 0:
        bv_df = pd.DataFrame({"d": cite_dst, "v": np.asarray(venues_local, dtype=object)[cite_src]}).drop_duplicates()
        bv_cnt = bv_df.groupby("d").size()
        breadth_venue = np.zeros(m, dtype=np.float32)
        breadth_venue[bv_cnt.index.to_numpy(dtype=np.int64)] = bv_cnt.to_numpy(dtype=np.float32)
    else:
        breadth_venue = np.zeros(m, dtype=np.float32)

    breadth_disp, _, _ = _semantic_dispersion_csr(flow_mat, sub_embs, has_emb, shrink_m=shrink_m)

    if int(clusters.max()) >= 1:
        k_cl = int(clusters.max()) + 1
        valid_cl = clusters >= 0
        oh = csr_matrix(
            (np.ones(int(valid_cl.sum()), dtype=np.float32), (np.where(valid_cl)[0], clusters[valid_cl])),
            shape=(m, k_cl),
        )
        cl_cnt = (flow_mat @ oh).toarray()
        cl_tot = cl_cnt.sum(axis=1)
        pcl = cl_cnt / np.maximum(cl_tot[:, None], 1.0)
        with np.errstate(all="ignore"):
            breadth_entropy = -(np.where(pcl > 0, pcl * np.log(pcl), 0.0)).sum(axis=1) / np.log(k_cl)
        breadth_entropy = np.where(cl_tot >= 2, breadth_entropy, np.nan)
        breadth_nclusters = (cl_cnt > 0).sum(axis=1).astype(np.float32)
    else:
        breadth_entropy = np.full(m, np.nan, dtype=np.float64)
        breadth_nclusters = np.zeros(m, dtype=np.float32)

    breadth_main = breadth_disp if (sub_embs is not None and bool(has_emb.any())) else breadth_venue.astype(np.float64)

    # Longevity: số năm phân biệt SAU năm xuất bản có trích dẫn (trên F_flow) + span năm
    if len(flow_src) > 0:
        is_after = years_local[flow_dst] > years_local[flow_src]
        if bool(is_after.any()):
            long_df = pd.DataFrame({"u": flow_src[is_after], "y": years_local[flow_dst][is_after]}).drop_duplicates()
            longevity = np.bincount(long_df["u"].to_numpy(dtype=np.int64), minlength=m).astype(np.float32)
            max_y_df = long_df.groupby("u")["y"].max()
            max_citing_year = years_local.copy()
            idx_u = max_y_df.index.to_numpy(dtype=np.int64)
            max_citing_year[idx_u] = np.maximum(max_citing_year[idx_u], max_y_df.to_numpy(dtype=np.int32))
            longevity_span = np.maximum(0, max_citing_year - years_local).astype(np.float32)
        else:
            longevity = np.zeros(m, dtype=np.float32)
            longevity_span = np.zeros(m, dtype=np.float32)
    else:
        longevity = np.zeros(m, dtype=np.float32)
        longevity_span = np.zeros(m, dtype=np.float32)

    # Descendants trên G_core & Credit Flow đa bước chuẩn hóa theo từng bài trích dẫn
    desc_3hop, desc_3hop_w = _reach_counts_csr(core_mat, core_hops, years_local, window=window_years)
    credit_1hop = (
        np.bincount(flow_src, weights=w_salience, minlength=m).astype(np.float32)
        if len(flow_src) > 0
        else np.zeros(m, dtype=np.float32)
    )
    norm_w = _per_citing_normalize(flow_dst, w_salience, m)
    credit_evidence = _credit_flow_csr(m, flow_src, flow_dst, norm_w, gamma=credit_gamma).astype(np.float32)

    # 5. Chỉ số trong cửa sổ (year, year + W] thuần túy (chỉ tính trên edges_flow)
    off = years_local[flow_dst] - years_local[flow_src]
    inw = (off >= 1) & (off <= window_years)
    window_in_deg = np.bincount(flow_src[inw], minlength=m).astype(np.int32)
    strong_indeg_w = np.bincount(flow_src[inw & is_strong_edge], minlength=m).astype(np.int32)
    if bool(inw.any()):
        lw_df = pd.DataFrame({"u": flow_src[inw], "o": off[inw]}).drop_duplicates()
        longevity_w = (np.bincount(lw_df["u"].to_numpy(dtype=np.int64), minlength=m) / float(max(window_years, 1))).astype(
            np.float32
        )
    else:
        longevity_w = np.zeros(m, dtype=np.float32)
    fw_mat = build_csr_adjacency(m, flow_src[inw], flow_dst[inw])
    if sub_embs is not None and bool(has_emb.any()):
        breadth_w, _, _ = _semantic_dispersion_csr(fw_mat, sub_embs, has_emb, shrink_m=shrink_m)
    else:
        if bool(inw.any()):
            bw_df = pd.DataFrame({"d": flow_src[inw], "v": np.asarray(venues_local, dtype=object)[flow_dst[inw]]}).drop_duplicates()
            bw_cnt = bw_df.groupby("d").size()
            breadth_w = np.zeros(m, dtype=np.float64)
            breadth_w[bw_cnt.index.to_numpy(dtype=np.int64)] = bw_cnt.to_numpy(dtype=np.float64)
        else:
            breadth_w = np.zeros(m, dtype=np.float64)

    # 6. Phân trạng thái đủ điều kiện (eligible) - chỉ xếp hạng paper in_corpus
    in_corpus = sub_nodes["in_corpus"].to_numpy(dtype=bool) if "in_corpus" in sub_nodes.columns else np.ones(m, dtype=bool)
    has_year = years_local > 0
    age = obs_year - years_local
    status = np.where(
        ~in_corpus,
        "outside",
        np.where(
            ~has_year,
            "no_year",
            np.where(age < min_age, "too_recent", np.where(in_degree < min_citers, "low_evidence", "eligible")),
        ),
    )
    eff_min_age = min_age
    eff_min_citers = min_citers
    eff_min_cohort = min_cohort
    if m < 500 and int((status == "eligible").sum()) < 10:
        eff_min_age = 0
        eff_min_citers = 1
        eff_min_cohort = max(3, min(min_cohort, max(3, m // 10)))
        status = np.where(
            ~in_corpus,
            "outside",
            np.where(
                ~has_year,
                "no_year",
                np.where(age < eff_min_age, "too_recent", np.where(in_degree < eff_min_citers, "low_evidence", "eligible")),
            ),
        )

    base = (status == "eligible") & in_corpus

    # 7. Tính điểm strict trên nhóm eligible (NaN ngoài base)
    w_in = float(auth_w.get("in_deg", 0.20))
    w_pr = float(auth_w.get("pagerank", 0.35))
    w_hits = float(auth_w.get("hits", 0.35))
    w_kc = float(auth_w.get("kcore", 0.10)) if use_kcore else 0.0
    a_strict = _weighted_mean_pct(
        [
            _pct_global(in_degree, base),
            _pct_global(pagerank, base),
            _pct_global(hits_auth, base),
            _pct_global(k_core, base),
        ],
        [w_in, w_pr, w_hits, w_kc],
    )

    w_br = float(found_w.get("breadth", 0.30))
    w_lo = float(found_w.get("longevity", 0.30))
    w_d3 = float(found_w.get("desc_3hop", 0.20))
    w_ce = float(found_w.get("credit_evidence", 0.20))
    f_strict = _weighted_mean_pct(
        [
            _pct_global(breadth_main, base),
            _pct_global(longevity, base),
            _pct_global(desc_3hop, base),
            _pct_global(credit_evidence, base),
        ],
        [w_br, w_lo, w_d3, w_ce],
    )
    s_seminal_strict = np.where(base, w_auth * a_strict + (1.0 - w_auth) * f_strict, np.nan)

    # Cohort (year x cluster) có fallback về year khi cohort < eff_min_cohort
    cdf = pd.DataFrame({"y": years_local, "c": clusters, "b": base.astype(np.int32)})
    csize = np.nan_to_num(cdf.groupby(["y", "c"])["b"].transform("sum").to_numpy(dtype=np.float64))
    ysize = np.nan_to_num(cdf.groupby("y")["b"].transform("sum").to_numpy(dtype=np.float64))
    valid_c = base & has_year & (clusters >= 0)
    lvl1 = valid_c & (csize >= eff_min_cohort)
    lvl2 = base & has_year & (~lvl1) & (ysize >= eff_min_cohort)

    def _cohort_component_score(cols: List[np.ndarray], wts: List[float]) -> np.ndarray:
        s1 = _weighted_mean_pct([_pct_group(x, [years_local, clusters], base) for x in cols], wts)
        s2 = _weighted_mean_pct([_pct_group(x, years_local, base) for x in cols], wts)
        return np.where(lvl1, s1, np.where(lvl2, s2, np.nan))

    a_cohort_strict = _cohort_component_score([in_degree, pagerank, hits_auth, k_core], [w_in, w_pr, w_hits, w_kc])
    f_cohort_strict = _cohort_component_score([breadth_main, longevity, desc_3hop, credit_evidence], [w_br, w_lo, w_d3, w_ce])
    s_cohort_strict = np.where(lvl1 | lvl2, w_auth * a_cohort_strict + (1.0 - w_auth) * f_cohort_strict, np.nan)

    cohort_level = np.where(
        lvl1,
        "year_x_cluster",
        np.where(lvl2, "year_only", np.where(base, "insufficient_cohort", "not_ranked")),
    )

    ckey = np.where(lvl1, 1, np.where(lvl2, 2, 0))
    cohort_rank_pct = np.full(m, np.nan, dtype=np.float64)
    for lv, keys in ((1, [years_local, clusters]), (2, years_local)):
        sel = ckey == lv
        if bool(sel.any()):
            r_vals = pd.Series(np.where(sel, s_cohort_strict, np.nan)).groupby(keys).rank(ascending=False, pct=True).to_numpy()
            cohort_rank_pct[sel] = r_vals[sel]

    # S_window_strict: thuần 5 chỉ số trong cửa sổ (year, year + W], chỉ chấm bài đủ cửa sổ trong corpus
    window_eligible = in_corpus & has_year & (years_local + window_years <= obs_year)
    base_w = window_eligible & (window_in_deg >= eff_min_citers) & in_corpus
    aw_strict = _weighted_mean_pct(
        [_pct_global(window_in_deg, base_w), _pct_global(strong_indeg_w, base_w)],
        [0.5, 0.5],
    )
    fw_strict = _weighted_mean_pct(
        [_pct_global(breadth_w, base_w), _pct_global(longevity_w, base_w), _pct_global(desc_3hop_w, base_w)],
        [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
    )
    s_window_strict = np.where(base_w, w_auth * aw_strict + (1.0 - w_auth) * fw_strict, np.nan)

    # Quadrant (dựa trên strict scores)
    hi = 0.90
    quadrant = np.full(m, "n/a", dtype=object)
    okq = np.isfinite(s_seminal_strict) & np.isfinite(s_cohort_strict)
    quadrant[okq] = np.select(
        [
            (s_seminal_strict[okq] >= hi) & (s_cohort_strict[okq] >= hi),
            s_seminal_strict[okq] >= hi,
            s_cohort_strict[okq] >= hi,
        ],
        ["foundational_both", "classic_by_age", "cohort_star"],
        default="regular",
    )

    # 8. Tạo các cột [0, 1] không NaN cho các tác vụ downstream (F2, F4, F5, Tier 1-3)
    low_cited = (~base) & (in_degree > 0)
    a_fallback = np.zeros(m, dtype=np.float64)
    f_fallback = np.zeros(m, dtype=np.float64)
    if bool(low_cited.any()):
        a_fallback[low_cited] = 0.15 * np.nan_to_num(_pct_global(np.log1p(in_degree), low_cited)[low_cited], nan=0.0)
        f_raw_sig = breadth_main + longevity.astype(np.float64) + np.log1p(desc_3hop)
        f_fallback[low_cited] = 0.15 * np.nan_to_num(_pct_global(f_raw_sig, low_cited)[low_cited], nan=0.0)

    a_score = np.where(base, np.nan_to_num(a_strict, nan=0.0), a_fallback).astype(np.float32)
    f_score = np.where(base, np.nan_to_num(f_strict, nan=0.0), f_fallback).astype(np.float32)
    s_seminal_raw = np.where(
        np.isfinite(s_seminal_strict),
        s_seminal_strict,
        w_auth * a_fallback + (1.0 - w_auth) * f_fallback,
    )
    s_cohort_raw = np.where(
        np.isfinite(s_cohort_strict),
        s_cohort_strict,
        s_seminal_raw,
    )

    # S_window downstream: bài chưa đủ W năm nhưng có >= eff_min_citers trong cửa sổ được chấm phân vị trong cùng năm
    recent_w_mask = in_corpus & (~window_eligible) & has_year & (window_in_deg >= eff_min_citers)
    s_window_recent = np.full(m, np.nan, dtype=np.float64)
    if bool(recent_w_mask.any()):
        aw_rec = _weighted_mean_pct(
            [_pct_group(window_in_deg, years_local, recent_w_mask), _pct_group(strong_indeg_w, years_local, recent_w_mask)],
            [0.5, 0.5],
        )
        fw_rec = _weighted_mean_pct(
            [
                _pct_group(breadth_w, years_local, recent_w_mask),
                _pct_group(longevity_w, years_local, recent_w_mask),
                _pct_group(desc_3hop_w, years_local, recent_w_mask),
            ],
            [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0],
        )
        s_window_recent = np.where(recent_w_mask, w_auth * aw_rec + (1.0 - w_auth) * fw_rec, np.nan)

    low_w_mask = (~base_w) & (~recent_w_mask) & (window_in_deg > 0)
    w_fallback = np.zeros(m, dtype=np.float64)
    if bool(low_w_mask.any()):
        w_fallback[low_w_mask] = 0.15 * np.nan_to_num(_pct_global(window_in_deg, low_w_mask)[low_w_mask], nan=0.0)

    s_window_raw = np.where(
        np.isfinite(s_window_strict),
        s_window_strict,
        np.where(np.isfinite(s_window_recent), s_window_recent, w_fallback),
    )

    # 9. Survey flag & phạt mềm chỉ áp dụng lên cột xếp hạng downstream (giữ nguyên *_strict)
    is_survey = np.array(
        [
            bool(
                (p_survey_local[i] >= survey_p_thresh)
                or (is_survey_title_regex(t) and out_degree_cite[i] >= survey_min_out)
            )
            for i, t in enumerate(sub_nodes["title"])
        ],
        dtype=bool,
    )

    s_seminal = np.where(is_survey, s_seminal_raw * survey_penalty, s_seminal_raw).astype(np.float32)
    s_seminal_cohort = np.where(is_survey, s_cohort_raw * survey_penalty, s_cohort_raw).astype(np.float32)
    s_window = np.where(is_survey, s_window_raw * survey_penalty, s_window_raw).astype(np.float32)

    out_df = pd.DataFrame(
        {
            "node_idx": orig_idx,
            "paper_id": sub_nodes["paper_id"].astype(str),
            "title": sub_nodes["title"].astype(str),
            "norm_title": sub_nodes["norm_title"].astype(str),
            "year": years_local,
            "venue": venues_local,
            "obs_year": int(obs_year),
            "in_corpus": in_corpus.astype(bool),
            "cluster": clusters.astype(np.int32),
            "status": pd.Series(status, dtype=str),
            "cohort_level": pd.Series(cohort_level, dtype=str),
            "cohort_rank_pct": cohort_rank_pct.astype(np.float32),
            "window_eligible": window_eligible.astype(bool),
            "quadrant": pd.Series(quadrant, dtype=str),
            "is_survey": is_survey,
            "in_degree": in_degree,
            "out_degree": out_degree_cite,
            "window_in_degree": window_in_deg,
            "strong_indeg_W": strong_indeg_w,
            "pagerank": pagerank.astype(np.float32),
            "hits_authority": hits_auth.astype(np.float32),
            "k_core": k_core,
            "breadth": breadth_main.astype(np.float32),
            "breadth_venue": breadth_venue,
            "breadth_entropy": breadth_entropy.astype(np.float32),
            "breadth_nclusters": breadth_nclusters,
            "longevity": longevity,
            "longevity_span": longevity_span,
            "desc_3hop": desc_3hop,
            "credit_1hop": credit_1hop,
            "credit_evidence": credit_evidence,
            "longevity_W": longevity_w,
            "breadth_W": breadth_w.astype(np.float32),
            "desc_3hop_W": desc_3hop_w,
            "A_score_strict": a_strict.astype(np.float32),
            "F_score_strict": f_strict.astype(np.float32),
            "S_seminal_strict": s_seminal_strict.astype(np.float32),
            "S_seminal_cohort_strict": s_cohort_strict.astype(np.float32),
            "S_window_strict": s_window_strict.astype(np.float32),
            "A_score": a_score,
            "F_score": f_score,
            "S_seminal": s_seminal,
            "S_seminal_cohort": s_seminal_cohort,
            "S_window": s_window,
        }
    )
    out_df.attrs["cluster_info"] = cluster_info
    return out_df


def evaluate_tier1_tot(f3_df: pd.DataFrame, tot_df: pd.DataFrame) -> Dict[str, Any]:
    """Đánh giá Ground Truth Tầng 1: Test-of-Time Awards (Recall@K, MRR, Mean Percentile)."""
    if len(tot_df) == 0:
        return {"status": "empty_template"}
    if "paper_id" in tot_df.columns and tot_df["paper_id"].notna().all():
        matched = tot_df[["paper_id"]].merge(f3_df[["paper_id"]], on="paper_id", how="inner")
    else:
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
    if "paper_id" in best_df.columns and best_df["paper_id"].notna().all():
        matched = best_df[["paper_id"]].merge(f3_df[["paper_id"]], on="paper_id", how="inner")
    else:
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
    if "paper_id" in oral_poster_df.columns and oral_poster_df["paper_id"].notna().all():
        merged = oral_poster_df.merge(
            f3_df[["paper_id", score_col, "in_degree", "pagerank"]],
            on="paper_id",
            how="inner",
        )
    else:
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


def _build_bounded_query_groups(
    df_tr: pd.DataFrame,
    max_query_size: int = 2000,
    seed: int = 42,
) -> Tuple[np.ndarray, List[int]]:
    """
    Chia tập train thành các query group theo `(year, cluster)` (hoặc `year`),
    cắt nhỏ mọi nhóm > `max_query_size` (luôn < giới hạn 10,000 dòng của LightGBM LambdaMART)
    và gộp nhóm đơn lẻ (size == 1) để ranker học ổn định.
    """
    n = len(df_tr)
    if n == 0:
        return np.zeros(0, dtype=np.int64), []
    max_q = max(2, min(int(max_query_size), 9999))
    rng = np.random.default_rng(seed)

    use_cluster = "cluster" in df_tr.columns and bool((df_tr["cluster"] >= 0).any())
    df_key = pd.DataFrame(
        {
            "_pos": np.arange(n, dtype=np.int64),
            "_year": df_tr["year"].to_numpy(dtype=np.int64),
            "_cluster": df_tr["cluster"].to_numpy(dtype=np.int64) if use_cluster else np.zeros(n, dtype=np.int64),
        }
    )

    group_cols = ["_year", "_cluster"] if use_cluster else ["_year"]
    raw_chunks: List[Tuple[int, np.ndarray]] = []
    for key, grp in df_key.groupby(group_cols, sort=True):
        yr = int(key[0]) if isinstance(key, tuple) else int(key)
        idxs = grp["_pos"].to_numpy(dtype=np.int64)
        if len(idxs) > max_q:
            idxs = idxs.copy()
            rng.shuffle(idxs)
            n_chunks = int(np.ceil(len(idxs) / float(max_q)))
            for ch in np.array_split(idxs, n_chunks):
                raw_chunks.append((yr, ch))
        else:
            raw_chunks.append((yr, idxs))

    # Gộp các chunk có đúng 1 phần tử vào chunk khác cùng năm (hoặc khác năm nếu hết cách)
    multi_chunks: List[Tuple[int, List[int]]] = []
    singletons: List[Tuple[int, int]] = []
    for yr, ch in raw_chunks:
        if len(ch) == 1:
            singletons.append((yr, int(ch[0])))
        else:
            multi_chunks.append((yr, ch.tolist()))

    for s_yr, s_pos in singletons:
        placed = False
        # Ưu tiên cùng năm còn chỗ
        for m_yr, m_list in multi_chunks:
            if m_yr == s_yr and len(m_list) < max_q:
                m_list.append(s_pos)
                placed = True
                break
        if not placed:
            for _, m_list in multi_chunks:
                if len(m_list) < max_q:
                    m_list.append(s_pos)
                    placed = True
                    break
        if not placed:
            if not multi_chunks:
                multi_chunks.append((s_yr, [s_pos]))
            # Nếu mọi chunk đều đầy max_q, tạo chunk 2 phần tử nếu còn singleton khác sau này,
            # hoặc bỏ 1 phần tử lẻ cuối nếu chỉ còn duy nhất 1 singleton không ghép được.
            elif len(multi_chunks[-1][1]) >= 2:
                donor = multi_chunks[-1][1].pop()
                multi_chunks.append((s_yr, [donor, s_pos]))

    ordered_positions = np.array([pos for _, lst in multi_chunks for pos in lst], dtype=np.int64)
    group_sizes = [len(lst) for _, lst in multi_chunks]
    return ordered_positions, group_sizes


def train_future_growth_models(
    f3_base_df: pd.DataFrame,
    edges_cite_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    base_year: int,
    target_year: int,
    seed: int = 42,
    max_query_size: int = 2000,
) -> Dict[str, Any]:
    """
    Nhánh Machine Learning dự báo tăng trưởng trích dẫn tương lai (`T -> T+3`):
    - LightGBM Huber Regressor dự đoán `log(1 + Cit_target) - log(1 + Cit_base)`
    - LightGBM LambdaMART xếp hạng Top-10% bài báo đột phá tại `target_year` (có chia query <= max_query_size).
    """
    if len(f3_base_df) < 15:
        return {"status": "insufficient_samples"}

    valid_target_nodes = set(nodes_df.loc[nodes_df["year"] <= target_year, "node_idx"].tolist())
    sub_cite_t = edges_cite_df[
        edges_cite_df["src_idx"].isin(valid_target_nodes) & edges_cite_df["dst_idx"].isin(valid_target_nodes)
    ]
    cit_target_map = sub_cite_t["dst_idx"].value_counts().to_dict()

    df = f3_base_df.copy().reset_index(drop=True)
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

    # Chia Train/Test phân tầng theo năm xuất bản (70/30) để không lệch phân phối tuổi
    rng = np.random.default_rng(seed)
    tr_mask = np.zeros(len(df), dtype=bool)
    for _, grp in df.groupby("year"):
        g_idx = grp.index.to_numpy(dtype=np.int64)
        if len(g_idx) >= 3:
            perm = rng.permutation(g_idx)
            n_tr = max(1, int(round(0.70 * len(g_idx))))
            n_tr = min(n_tr, len(g_idx) - 1)
            tr_mask[perm[:n_tr]] = True
        elif len(g_idx) > 0:
            tr_mask[g_idx[0]] = True
    te_mask = ~tr_mask
    if int(tr_mask.sum()) < 5 or int(te_mask.sum()) < 5:
        idx = rng.permutation(len(df))
        cut = max(2, int(0.70 * len(df)))
        tr_mask = np.zeros(len(df), dtype=bool)
        tr_mask[idx[:cut]] = True
        te_mask = ~tr_mask

    # Truyền DataFrame (giữ tên cột) cho fit & predict để tránh UserWarning của sklearn/LightGBM
    x_tr_df = df.loc[tr_mask, feat_cols].astype(np.float32)
    y_tr = df.loc[tr_mask, "y_growth"].to_numpy(dtype=np.float32)
    x_te_df = df.loc[te_mask, feat_cols].astype(np.float32)

    reg = lgb.LGBMRegressor(
        objective="huber",
        n_estimators=80,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=5,
        random_state=seed,
        verbose=-1,
    )
    reg.fit(x_tr_df, y_tr)
    pred_growth = reg.predict(x_te_df)

    # Nhãn đột phá Top-10% cho LambdaMART với query group có giới hạn <= max_query_size
    df_tr_sub = df.loc[tr_mask].reset_index(drop=True)
    order_pos, group_sizes = _build_bounded_query_groups(df_tr_sub, max_query_size=max_query_size, seed=seed)

    if len(order_pos) >= 4 and len(group_sizes) >= 1 and max(group_sizes) <= 9999:
        df_rank_tr = df_tr_sub.iloc[order_pos].reset_index(drop=True)
        y_rank_vals = df_rank_tr["y_growth"].to_numpy(dtype=np.float32)
        global_thresh = float(np.quantile(y_rank_vals, 0.90))
        y_rank_tr = np.zeros(len(df_rank_tr), dtype=np.int32)
        offset = 0
        for gsz in group_sizes:
            sl = slice(offset, offset + gsz)
            vals = y_rank_vals[sl]
            q_loc = float(np.quantile(vals, 0.90)) if gsz >= 10 else global_thresh
            if np.all(vals == vals[0]):
                y_rank_tr[sl] = (vals >= global_thresh).astype(np.int32)
            else:
                y_rank_tr[sl] = (vals >= q_loc).astype(np.int32)
            offset += gsz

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
            ranker.fit(df_rank_tr[feat_cols].astype(np.float32), y_rank_tr, group=group_sizes)
            pred_rank = ranker.predict(x_te_df)
        else:
            pred_rank = pred_growth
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
        "n_rank_groups": int(len(group_sizes)),
        "max_rank_group_size": int(max(group_sizes)) if group_sizes else 0,
        "ndcg20_huber_ml": float(ndcg_huber),
        "ndcg20_lambdarank_ml": float(ndcg_ranker),
        "ndcg20_manual_f3": float(ndcg_manual),
    }


def _compute_edge_evidence_stats(
    sub_flow: pd.DataFrame,
    f1_edge_df: pd.DataFrame,
) -> Dict[str, Any]:
    """Thống kê độ phủ, tỷ lệ dương, phân bố số tín hiệu và tương quan giữa s1/s2/s3 trên G_flow."""
    n_edges = int(len(sub_flow))
    if n_edges == 0 or len(f1_edge_df) == 0:
        return {"n_edges_flow": n_edges, "status": "empty"}

    want_cols = [
        c for c in (
            "src_idx", "dst_idx", "s1", "s2", "s3", "silver_label",
            "is_strong_edge", "E2_s1_ref_pct", "E6_term_overlap",
            "E10_bib_jaccard", "E15_n_avail_signals",
        )
        if c in f1_edge_df.columns
    ]
    merged = sub_flow[["src_idx", "dst_idx"]].merge(
        f1_edge_df[want_cols], on=["src_idx", "dst_idx"], how="left"
    )

    stats: Dict[str, Any] = {"n_edges_flow": n_edges}
    if all(c in merged.columns for c in ("s1", "s2", "s3")):
        s1 = merged["s1"].fillna(-1).to_numpy(dtype=np.int32)
        s2 = merged["s2"].fillna(-1).to_numpy(dtype=np.int32)
        s3 = merged["s3"].fillna(-1).to_numpy(dtype=np.int32)

        sig_summary: Dict[str, Dict[str, Any]] = {}
        for name, arr in (("s1", s1), ("s2", s2), ("s3", s3)):
            avail = arr >= 0
            n_av = int(avail.sum())
            n_pos = int((arr == 1).sum())
            sig_summary[name] = {
                "n_avail": n_av,
                "coverage": float(n_av / max(n_edges, 1)),
                "n_pos": n_pos,
                "pos_rate_given_avail": float(n_pos / max(n_av, 1)) if n_av > 0 else 0.0,
            }
        stats["signals"] = sig_summary

        n_pos_vec = (s1 == 1).astype(np.int32) + (s2 == 1).astype(np.int32) + (s3 == 1).astype(np.int32)
        stats["n_pos_counts"] = {
            str(k): int((n_pos_vec == k).sum()) for k in (0, 1, 2, 3)
        }
        if "E15_n_avail_signals" in merged.columns:
            av_vec = merged["E15_n_avail_signals"].fillna(0).to_numpy(dtype=np.int32)
            stats["n_avail_counts"] = {
                str(int(k)): int(v) for k, v in pd.Series(av_vec).value_counts().sort_index().items()
            }

    if "silver_label" in merged.columns:
        sl = merged["silver_label"].fillna(-1).to_numpy(dtype=np.int32)
        stats["tier_counts"] = {
            "strong_silver2": int((sl == 2).sum()),
            "mid_silver1": int((sl == 1).sum()),
            "weak_silver0": int((sl == 0).sum()),
        }
    if "is_strong_edge" in merged.columns:
        st = merged["is_strong_edge"].fillna(False).to_numpy(dtype=bool)
        stats["n_is_strong_edge"] = int(st.sum())
        stats["is_strong_edge_rate"] = float(st.mean())

    corr_cols: Dict[str, np.ndarray] = {}
    if all(c in merged.columns for c in ("s1", "s2", "s3")):
        corr_cols["s1"] = np.where(merged["s1"].to_numpy() >= 0, merged["s1"].to_numpy(dtype=np.float64), np.nan)
        corr_cols["s2"] = np.where(merged["s2"].to_numpy() >= 0, merged["s2"].to_numpy(dtype=np.float64), np.nan)
        corr_cols["s3"] = np.where(merged["s3"].to_numpy() >= 0, merged["s3"].to_numpy(dtype=np.float64), np.nan)
    for c in ("E2_s1_ref_pct", "E10_bib_jaccard", "E6_term_overlap"):
        if c in merged.columns:
            corr_cols[c] = merged[c].to_numpy(dtype=np.float64)

    spearman_sigs: Dict[str, Dict[str, Optional[float]]] = {}
    for c1, a1 in corr_cols.items():
        spearman_sigs[c1] = {}
        for c2, a2 in corr_cols.items():
            spearman_sigs[c1][c2] = 1.0 if c1 == c2 else _safe_spearman(a1, a2)
    stats["spearman_signals"] = spearman_sigs
    return stats


def run_f3_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy F3 tại các mốc T, xuất chẩn đoán nội sinh, kiểm chứng Ground Truth 3 tầng và nhánh ML."""
    ensure_dirs(cfg)
    seed = int(cfg.get("seed", 42))
    set_seed(seed)

    rpaths = cfg["resolved_paths"]
    processed_dir = Path(rpaths["processed_dir"])
    artifacts_dir = Path(rpaths["artifacts_dir"])
    gt_dir = Path(rpaths["ground_truth_dir"])

    nodes_df = pd.read_parquet(processed_dir / "nodes.parquet")
    edges_cite_df = pd.read_parquet(processed_dir / "edges_cite.parquet")
    edges_flow_df = pd.read_parquet(processed_dir / "edges_flow.parquet")
    f1_node_df = pd.read_parquet(processed_dir / "f1_node_oof.parquet")
    f1_edge_df = pd.read_parquet(processed_dir / "f1_edge_oof.parquet")

    emb_path = processed_dir / "embeddings_specter128.npy"
    embeddings = np.load(emb_path) if emb_path.exists() else None

    eval_years = [int(y) for y in cfg["temporal"].get("f3_eval_years", [2021, 2023, 2025])]
    scores_by_year: Dict[int, pd.DataFrame] = {}

    cluster_names_map: Dict[int, str] = {}
    cnames_path_cfg = cfg["f3"].get("cluster_names_path")
    if cnames_path_cfg:
        cnames_path = Path(cnames_path_cfg)
        if cnames_path.exists():
            cn_df = pd.read_csv(cnames_path)
            if "cluster" in cn_df.columns and "final_name" in cn_df.columns:
                for row in cn_df.itertuples(index=False):
                    nm = str(getattr(row, "final_name", "") or "").strip()
                    if nm and nm.lower() != "nan":
                        cluster_names_map[int(row.cluster)] = nm
                LOGGER.info("F3: Đã nạp %d tên cụm từ %s.", len(cluster_names_map), cnames_path)

    for obs_y in eval_years:
        f3_df = compute_f3_scores(
            nodes_df=nodes_df,
            edges_cite_df=edges_cite_df,
            edges_flow_df=edges_flow_df,
            f1_node_df=f1_node_df,
            f1_edge_df=f1_edge_df,
            obs_year=obs_y,
            cfg=cfg,
            embeddings=embeddings,
        )
        if cluster_names_map:
            f3_df["cluster_name"] = f3_df["cluster"].map(cluster_names_map).fillna("")
        out_path = processed_dir / f"f3_scores_{obs_y}.parquet"
        f3_df.to_parquet(out_path, index=False)
        scores_by_year[obs_y] = f3_df
        LOGGER.info("F3: Đã lưu %s (%d bài báo).", out_path.name, len(f3_df))

    latest_year = max(eval_years)
    latest_df = scores_by_year[latest_year]
    cluster_info = latest_df.attrs.get("cluster_info", {})

    # Đặt tên cụm & lưu f3_clusters.csv + cluster_assignments.csv cho mốc mới nhất
    sub_nodes_latest = nodes_df[nodes_df["year"] <= latest_year].sort_values("node_idx").reset_index(drop=True)
    if embeddings is not None and len(sub_nodes_latest) > 0 and len(embeddings) > int(sub_nodes_latest["node_idx"].max()):
        sub_embs_latest = embeddings[sub_nodes_latest["node_idx"].to_numpy(dtype=np.int64)]
    else:
        sub_embs_latest = None
    in_corpus_latest = latest_df["in_corpus"].to_numpy(dtype=bool)
    el_latest = (latest_df["status"] == "eligible").to_numpy()
    clusters_tab = _name_clusters_ctfidf(
        sub_nodes=sub_nodes_latest,
        clusters=latest_df["cluster"].to_numpy(dtype=np.int32),
        sub_embs=sub_embs_latest,
        s_seminal_strict=latest_df["S_seminal_strict"].to_numpy(dtype=np.float64),
        top_terms=15,
        in_corpus=in_corpus_latest,
        eligible_mask=el_latest,
        cluster_names_map=cluster_names_map,
    )
    if len(clusters_tab) > 0:
        clusters_tab.to_csv(artifacts_dir / "f3_clusters.csv", index=False)
        LOGGER.info("F3: Đã lưu %d cụm vào artifacts/f3_clusters.csv.", len(clusters_tab))

    assign_cols = ["node_idx", "paper_id", "year", "in_corpus", "cluster"]
    if "cluster_name" in latest_df.columns:
        assign_cols.append("cluster_name")
    latest_df[assign_cols].to_csv(artifacts_dir / "cluster_assignments.csv", index=False)

    # Thống kê corpus & bằng chứng cạnh cho mốc mới nhất
    _, sub_cite_latest = filter_graph_by_year(nodes_df, edges_cite_df, latest_year, "src_idx", "dst_idx", "node_idx")
    _, sub_flow_latest = filter_graph_by_year(nodes_df, edges_flow_df, latest_year, "src_idx", "dst_idx", "node_idx")

    if "abstract" in sub_nodes_latest.columns:
        abs_lens_latest = sub_nodes_latest["abstract"].fillna("").astype(str).str.strip().str.len().to_numpy()
    else:
        abs_lens_latest = np.zeros(len(sub_nodes_latest), dtype=np.int32)
    has_abs_20 = (
        sub_nodes_latest["has_abstract"].to_numpy(dtype=bool)
        if "has_abstract" in sub_nodes_latest.columns
        else (abs_lens_latest >= 20)
    )
    has_refs_latest = (
        sub_nodes_latest["has_refs"].to_numpy(dtype=bool)
        if "has_refs" in sub_nodes_latest.columns
        else np.zeros(len(sub_nodes_latest), dtype=bool)
    )
    corpus_stats = {
        "n_nodes_snapshot": int(len(sub_nodes_latest)),
        "n_corpus": int(in_corpus_latest.sum()),
        "n_outside": int((~in_corpus_latest).sum()),
        "n_corpus_has_abs_20": int((in_corpus_latest & has_abs_20).sum()),
        "n_corpus_has_abs_50": int((in_corpus_latest & (abs_lens_latest >= 50)).sum()),
        "n_corpus_has_year": int((in_corpus_latest & (sub_nodes_latest["year"].to_numpy() > 0)).sum()),
        "n_corpus_has_refs": int((in_corpus_latest & has_refs_latest).sum()),
        "n_edges_cite_snapshot": int(len(sub_cite_latest)),
        "n_edges_flow_snapshot": int(len(sub_flow_latest)),
        "n_eligible_global": int(el_latest.sum()),
        "n_eligible_window": int(np.isfinite(latest_df["S_window_strict"].to_numpy(dtype=np.float64)).sum()),
    }
    edge_evidence_stats = _compute_edge_evidence_stats(sub_flow_latest, f1_edge_df)

    # Chẩn đoán nội sinh (age-bias, bão hòa descendants, A-F correlation, quadrant)
    yrs_latest = latest_df["year"].to_numpy(dtype=np.int32)
    ys_sorted = np.sort(yrs_latest[yrs_latest > 0])
    later_papers = np.zeros(len(latest_df), dtype=np.int64)
    has_y = yrs_latest > 0
    if len(ys_sorted) > 0:
        later_papers[has_y] = len(ys_sorted) - np.searchsorted(ys_sorted, yrs_latest[has_y], side="right")
    diagnostics = _compute_diagnostics(latest_df, latest_year, later_papers)
    diagnostics["corpus_stats"] = corpus_stats
    LOGGER.info(
        "F3 Corpus (%d): nodes=%d (corpus=%d, outside=%d) | abs>=20=%d | abs>=50=%d | has_year=%d | G_cite=%d | G_flow=%d | max_longevity=%d",
        latest_year,
        corpus_stats["n_nodes_snapshot"],
        corpus_stats["n_corpus"],
        corpus_stats["n_outside"],
        corpus_stats["n_corpus_has_abs_20"],
        corpus_stats["n_corpus_has_abs_50"],
        corpus_stats["n_corpus_has_year"],
        corpus_stats["n_edges_cite_snapshot"],
        corpus_stats["n_edges_flow_snapshot"],
        int(diagnostics["max_longevity_all"]),
    )
    if "signals" in edge_evidence_stats:
        sigs = edge_evidence_stats["signals"]
        tc = edge_evidence_stats.get("tier_counts", {})
        LOGGER.info(
            "F3 Edge Evidence (%d): G_flow=%d | s1 pos=%d (%.1f%%) | s2 avail=%d pos=%d (%.1f%%) | s3 pos=%d (%.1f%%) | strong=%d mid=%d weak=%d",
            latest_year,
            edge_evidence_stats["n_edges_flow"],
            sigs["s1"]["n_pos"], 100.0 * sigs["s1"]["pos_rate_given_avail"],
            sigs["s2"]["n_avail"], sigs["s2"]["n_pos"], 100.0 * sigs["s2"]["pos_rate_given_avail"],
            sigs["s3"]["n_pos"], 100.0 * sigs["s3"]["pos_rate_given_avail"],
            tc.get("strong_silver2", 0), tc.get("mid_silver1", 0), tc.get("weak_silver0", 0),
        )
    LOGGER.info(
        "F3 Diagnostics (%d): eligible=%d | win_eligible=%d | cohort=%s | spearman(A,F)=%s | rho_age(breadth)=%s | rho_age(S_sem)=%s | rho_age(cohort)=%s | rho_age(win)=%s",
        latest_year,
        diagnostics["n_eligible"],
        diagnostics["n_window_strict"],
        diagnostics["cohort_level_counts"],
        f"{diagnostics['spearman_A_F']:.3f}" if diagnostics["spearman_A_F"] is not None else "n/a",
        f"{diagnostics['age_bias_rho']['breadth']:+.3f}" if diagnostics["age_bias_rho"].get("breadth") is not None else "n/a",
        f"{diagnostics['age_bias_rho']['S_seminal_strict']:+.3f}" if diagnostics["age_bias_rho"]["S_seminal_strict"] is not None else "n/a",
        f"{diagnostics['age_bias_rho']['S_seminal_cohort_strict']:+.3f}" if diagnostics["age_bias_rho"]["S_seminal_cohort_strict"] is not None else "n/a",
        f"{diagnostics['age_bias_rho']['S_window_strict']:+.3f}" if diagnostics["age_bias_rho"]["S_window_strict"] is not None else "n/a",
    )

    tot_path = gt_dir / "f3_tot_awards.csv"
    best_path = gt_dir / "f3_best_papers.csv"
    oral_path = gt_dir / "f3_oral_vs_poster.csv"

    tier1 = evaluate_tier1_tot(latest_df, pd.read_csv(tot_path)) if tot_path.exists() else {"status": "missing"}
    tier2 = evaluate_tier2_best_papers(latest_df, pd.read_csv(best_path)) if best_path.exists() else {"status": "missing"}
    tier3 = evaluate_tier3_oral_vs_poster(latest_df, pd.read_csv(oral_path)) if oral_path.exists() else {"status": "missing"}

    ml_base = int(cfg["f3"].get("ml_base_year", 2021))
    ml_target = int(cfg["f3"].get("ml_target_year", 2024))
    ml_max_q = int(cfg["f3"].get("ml_max_query_size", 2000))
    base_df = scores_by_year.get(ml_base)
    if base_df is None:
        base_df = compute_f3_scores(
            nodes_df, edges_cite_df, edges_flow_df, f1_node_df, f1_edge_df, ml_base, cfg, embeddings=embeddings
        )
    ml_res = train_future_growth_models(
        base_df, edges_cite_df, nodes_df, ml_base, ml_target, seed=seed, max_query_size=ml_max_q
    )

    report = {
        "eval_years": eval_years,
        "latest_n_nodes": int(len(latest_df)),
        "latest_n_surveys": int(latest_df["is_survey"].sum()),
        "cluster_quality": cluster_info,
        "edge_evidence_stats": edge_evidence_stats,
        "diagnostics": diagnostics,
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
