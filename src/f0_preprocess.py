"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Nhà máy sơ chế dữ liệu & dựng bản đồ sạch" (Giai đoạn F0 - Khởi đầu Pipeline).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Dữ liệu gốc giống như một kho sách khổng lồ vừa mới nhập về: có cuốn bị thiếu
    tóm tắt, có cuốn bị nhập trùng 2 lần dưới tên hơi khác nhau, và đôi khi hai
    cuốn xuất bản cùng năm lại trích dẫn vòng tròn lẫn nhau (A trích B, B lại trích A).
    Nếu để nguyên như vậy mà chạy thuật toán ở các bước sau thì máy sẽ bị treo
    hoặc học sai. File này làm 4 việc quan trọng một lần duy nhất:
    1. Gắn cờ rõ ràng bài nào có tóm tắt (`has_abstract`) và có danh sách tham
       khảo (`has_refs`) để các bước sau không đoán mò trên dữ liệu khuyết.
    2. Tìm và gộp các bài báo bị trùng bằng thuật toán băm nhanh MinHash LSH +
       kiểm tra độ giống nhau nội dung (nếu thiếu tóm tắt thì so sánh tiêu đề).
    3. Biến mỗi bài báo thành một dãy 128 con số đặc trưng ý nghĩa (Embedding)
       để máy tính hiểu được bài nào cùng chủ đề (dùng mô hình SPECTER nếu có,
       hoặc TF-IDF + SVD dự phòng nếu máy chưa cài PyTorch).
    4. Xây dựng 2 đồ thị sạch: `G_cite` (ai trích dẫn ai) và `G_flow` (dòng chảy
       tri thức chỉ đi từ CŨ -> MỚI, tuyệt đối không có vòng lặp nhờ thuật toán
       Tarjan SCC).

ĐẦU VÀO (Input):
    - `data/raw/papers_final.jsonl`: thông tin bài báo (ID, tiêu đề, tóm tắt, năm, hội nghị).
    - `data/raw/references_final.jsonl`: danh sách ID các bài mà mỗi bài trích dẫn.
    - `configs/config.yaml`: tệp cấu hình ngưỡng lọc và đường dẫn.

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Đọc dữ liệu JSONL (có tùy chọn `--limit` để chạy thử nghiệm nhanh).
    2. Chuẩn hóa tiêu đề, tạo embedding 128 chiều cho tiêu đề và toàn bài.
    3. Khử trùng lặp bằng MinHash LSH (Jaccard >= 0.85, lệch năm <= 1, Cosine >= 0.90/0.92).
    4. Tạo `edges_cite.parquet` và khử cạnh ngược năm + chu trình cùng năm bằng
       Tarjan SCC (`nx.strongly_connected_components`) để xuất `edges_flow.parquet`
       đạt chuẩn DAG tuyệt đối.

ĐẦU RA (Output) - Lưu tại `data/processed/` (Single Source of Truth):
    - `nodes.parquet`: bảng thông tin sạch của toàn bộ bài báo kèm `node_idx`.
    - `edges_cite.parquet`: danh sách cạnh trích dẫn (`src_new -> dst_old`).
    - `edges_flow.parquet`: danh sách cạnh dòng chảy tri thức DAG (`src_old -> dst_new`).
    - `embeddings_specter128.npy`: ma trận vector 128 chiều chuẩn hóa L2 (`float32`).
    - `artifacts/f0_stats.json`: báo cáo thống kê số lượng đỉnh, cạnh, chu trình đã xóa.

CÁCH CHẠY NHANH:
    python src/f0_preprocess.py --config configs/config.yaml
    python src/f0_preprocess.py --config configs/config.yaml --limit 1000
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import networkx as nx
import numpy as np
import pandas as pd
from datasketch import MinHash, MinHashLSH
from sklearn.decomposition import PCA, TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from src.utils.config_loader import ensure_dirs, load_config, set_seed, setup_logging
from src.utils.text_utils import normalize_title, safe_cosine, tokenize_simple

LOGGER = setup_logging()


def _iter_jsonl(path: str | Path, limit: Optional[int] = None) -> Iterable[Dict[str, Any]]:
    """Đọc từng dòng JSONL tiết kiệm bộ nhớ RAM."""
    with open(path, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if limit is not None and idx >= limit:
                break
            line = line.strip()
            if not line:
                continue
            yield json.loads(line)


def load_raw_papers_and_refs(
    papers_path: str | Path,
    refs_path: str | Path,
    external_papers_path: Optional[str | Path] = None,
    include_external_nodes: bool = False,
    min_abstract_len: int = 20,
    limit: Optional[int] = None,
) -> Tuple[pd.DataFrame, List[Tuple[str, str]]]:
    """Đọc dữ liệu bài báo và trích dẫn thô từ JSONL."""
    records: Dict[str, Dict[str, Any]] = {}
    for row in _iter_jsonl(papers_path, limit=limit):
        pid = str(row.get("paperId", "")).strip()
        if not pid:
            continue
        title = str(row.get("title") or "").strip()
        abstract = str(row.get("abstract") or "").strip()
        year_raw = row.get("year")
        try:
            year = int(year_raw) if year_raw is not None else -1
        except (TypeError, ValueError):
            year = -1
        if year <= 0:
            continue

        records[pid] = {
            "paper_id": pid,
            "title": title,
            "norm_title": normalize_title(title),
            "abstract": abstract,
            "year": year,
            "venue": str(row.get("conference") or row.get("venue") or "Unknown").strip() or "Unknown",
            "citation_count_raw": int(row.get("citationCount") or 0),
            "has_abstract": len(abstract) >= min_abstract_len,
            "in_corpus": bool(row.get("in_official_list", True)),
        }

    if include_external_nodes and external_papers_path and os.path.exists(external_papers_path):
        for row in _iter_jsonl(external_papers_path, limit=limit):
            pid = str(row.get("paperId", "")).strip()
            if not pid or pid in records:
                continue
            title = str(row.get("title") or "").strip()
            abstract = str(row.get("abstract") or "").strip()
            year_raw = row.get("year")
            try:
                year = int(year_raw) if year_raw is not None else -1
            except (TypeError, ValueError):
                year = -1
            if year <= 0:
                continue
            records[pid] = {
                "paper_id": pid,
                "title": title,
                "norm_title": normalize_title(title),
                "abstract": abstract,
                "year": year,
                "venue": str(row.get("conference") or row.get("venue") or "External").strip() or "External",
                "citation_count_raw": int(row.get("citationCount") or 0),
                "has_abstract": len(abstract) >= min_abstract_len,
                "in_corpus": False,
            }

    raw_edges: List[Tuple[str, str]] = []
    pids_with_refs: set[str] = set()
    for row in _iter_jsonl(refs_path, limit=limit):
        src = str(row.get("paperId", "")).strip()
        if src not in records:
            continue
        refs = row.get("references") or []
        if len(refs) > 0:
            pids_with_refs.add(src)
        for dst in refs:
            dst_id = str(dst).strip()
            if dst_id in records and dst_id != src:
                raw_edges.append((src, dst_id))

    for pid, rec in records.items():
        rec["has_refs"] = pid in pids_with_refs

    nodes_df = pd.DataFrame(list(records.values()))
    LOGGER.info(
        "F0: Đã đọc %d bài báo (%d có abstract, %d có danh sách tham khảo) và %d cạnh nội bộ.",
        len(nodes_df),
        int(nodes_df["has_abstract"].sum()) if len(nodes_df) else 0,
        int(nodes_df["has_refs"].sum()) if len(nodes_df) else 0,
        len(raw_edges),
    )
    return nodes_df, raw_edges


def compute_embeddings_128(
    texts: List[str],
    dim: int = 128,
    backend: str = "auto",
    specter_model: str = "sentence-transformers/allenai-specter",
    seed: int = 42,
) -> Tuple[np.ndarray, str]:
    """
    Sinh ma trận vector `dim` chiều chuẩn hóa L2 (`float32`).
    Ưu tiên `allenai-specter`; nếu thiếu PyTorch/sentence-transformers tự động chuyển
    sang TF-IDF + TruncatedSVD để chạy mượt trên mọi máy.
    """
    n = len(texts)
    if n == 0:
        return np.zeros((0, dim), dtype=np.float32), "empty"

    used_backend = "tfidf_svd"
    raw_vecs: Optional[np.ndarray] = None

    if backend in ("auto", "specter"):
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore

            model = SentenceTransformer(specter_model)
            enc = model.encode(texts, batch_size=64, show_progress_bar=False, normalize_embeddings=True)
            raw_vecs = np.asarray(enc, dtype=np.float32)
            used_backend = "specter"
        except Exception as exc:
            if backend == "specter":
                raise RuntimeError(f"Không thể khởi chạy SPECTER backend: {exc}") from exc
            LOGGER.warning(
                "Không thể dùng SPECTER (%s). Chuyển sang chế độ dự phòng TF-IDF + TruncatedSVD(%d).",
                type(exc).__name__,
                dim,
            )

    if raw_vecs is not None:
        if raw_vecs.shape[1] > dim and n > dim:
            pca = PCA(n_components=dim, random_state=seed)
            out = pca.fit_transform(raw_vecs).astype(np.float32)
        elif raw_vecs.shape[1] >= dim:
            out = raw_vecs[:, :dim].astype(np.float32)
        else:
            out = np.pad(raw_vecs, ((0, 0), (0, dim - raw_vecs.shape[1])), mode="constant").astype(np.float32)
    else:
        cleaned = [t if isinstance(t, str) and t.strip() else "empty_paper" for t in texts]
        vec = TfidfVectorizer(lowercase=True, stop_words="english", max_features=30000, sublinear_tf=True)
        tfidf = vec.fit_transform(cleaned)
        n_comp = min(dim, max(1, min(tfidf.shape[0] - 1, tfidf.shape[1] - 1)))
        if n_comp >= 2:
            svd = TruncatedSVD(n_components=n_comp, random_state=seed)
            reduced = svd.fit_transform(tfidf).astype(np.float32)
        else:
            reduced = tfidf.toarray().astype(np.float32)
        if reduced.shape[1] < dim:
            reduced = np.pad(reduced, ((0, 0), (0, dim - reduced.shape[1])), mode="constant").astype(np.float32)
        out = reduced[:, :dim]

    norms = np.linalg.norm(out, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    out = (out / norms).astype(np.float32)
    return out, used_backend


def deduplicate_nodes(
    nodes_df: pd.DataFrame,
    title_vecs: np.ndarray,
    full_vecs: np.ndarray,
    num_perm: int = 128,
    lsh_threshold: float = 0.85,
    abstract_dup_cos: float = 0.90,
    title_dup_cos: float = 0.92,
) -> Tuple[pd.DataFrame, Dict[str, str], np.ndarray]:
    """
    Khử trùng lặp bài báo bằng MinHash LSH trên tiêu đề:
    - Nếu cả 2 bài đều có abstract: yêu cầu `Cosine(full_vecs) >= 0.90`.
    - Nếu ít nhất 1 bài thiếu abstract (title-only): fallback sang `Cosine(title_vecs) >= 0.92`.
    Trả về bảng node sạch, bảng ánh xạ ID cũ -> ID chuẩn, và ma trận embedding sạch.
    """
    n = len(nodes_df)
    if n == 0:
        return nodes_df, {}, full_vecs

    lsh = MinHashLSH(threshold=lsh_threshold, num_perm=num_perm)
    minhashes: List[MinHash] = []
    titles = nodes_df["norm_title"].tolist()
    years = nodes_df["year"].tolist()
    has_abs = nodes_df["has_abstract"].tolist()
    pids = nodes_df["paper_id"].tolist()
    cits = nodes_df["citation_count_raw"].tolist()

    for i, t in enumerate(titles):
        mh = MinHash(num_perm=num_perm)
        toks = tokenize_simple(t) or [f"empty_{i}"]
        for tok in toks:
            mh.update(tok.encode("utf-8"))
        minhashes.append(mh)
        lsh.insert(str(i), mh)

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        # Giữ bản ghi giàu thông tin hơn (có abstract -> citation cao hơn -> ID nhỏ hơn)
        score_a = (int(has_abs[ra]), cits[ra], -ra)
        score_b = (int(has_abs[rb]), cits[rb], -rb)
        if score_a >= score_b:
            parent[rb] = ra
        else:
            parent[ra] = rb

    for i in range(n):
        cands = lsh.query(minhashes[i])
        for c_str in cands:
            j = int(c_str)
            if j <= i:
                continue
            if abs(years[i] - years[j]) > 1:
                continue
            if has_abs[i] and has_abs[j]:
                sim = safe_cosine(full_vecs[i], full_vecs[j])
                if sim >= abstract_dup_cos:
                    union(i, j)
            else:
                sim = safe_cosine(title_vecs[i], title_vecs[j])
                if sim >= title_dup_cos:
                    union(i, j)

    canonical_indices = [find(i) for i in range(n)]
    id_remap = {pids[i]: pids[canonical_indices[i]] for i in range(n)}
    keep_mask = np.array([canonical_indices[i] == i for i in range(n)], dtype=bool)

    clean_nodes = nodes_df[keep_mask].reset_index(drop=True)
    clean_nodes["node_idx"] = np.arange(len(clean_nodes), dtype=np.int64)
    clean_embs = full_vecs[keep_mask]
    n_dups = int((~keep_mask).sum())
    if n_dups > 0:
        LOGGER.info("F0: Đã gộp %d bài báo trùng lặp.", n_dups)
    return clean_nodes, id_remap, clean_embs


def build_strict_dag(
    edges_cite_df: pd.DataFrame,
    year_map: Dict[int, int],
    emb_matrix: np.ndarray,
) -> Tuple[pd.DataFrame, int, int]:
    """
    Xây dựng đồ thị dòng chảy tri thức `G_flow` (src_old -> dst_new) không chu trình:
    1. Lọc bỏ cạnh ngược thời gian (`year(old) > year(new)`).
    2. Dùng Tarjan SCC (`nx.strongly_connected_components`) trên tập cạnh cùng năm
       và cắt dần cạnh có cosine similarity thấp nhất cho tới khi sạch chu trình.
    """
    if len(edges_cite_df) == 0:
        empty_flow = pd.DataFrame(columns=["src_old", "dst_new", "src_idx", "dst_idx"])
        return empty_flow, 0, 0

    g = nx.DiGraph()
    same_year_edges: List[Tuple[int, int]] = []
    reverse_dropped = 0
    seen_pairs: set[Tuple[int, int]] = set()

    for src_new, dst_old, src_new_idx, dst_old_idx in zip(
        edges_cite_df["src_new"],
        edges_cite_df["dst_old"],
        edges_cite_df["src_idx"],
        edges_cite_df["dst_idx"],
    ):
        u_old = int(dst_old_idx)
        v_new = int(src_new_idx)
        if u_old == v_new or (u_old, v_new) in seen_pairs:
            continue
        yu = year_map.get(u_old)
        yv = year_map.get(v_new)
        if yu is None or yv is None or yu > yv:
            reverse_dropped += 1
            continue
        seen_pairs.add((u_old, v_new))
        g.add_edge(u_old, v_new, src_old=str(dst_old), dst_new=str(src_new))
        if yu == yv:
            same_year_edges.append((u_old, v_new))

    g_same = nx.DiGraph()
    g_same.add_edges_from(same_year_edges)

    cycle_removed = 0
    for scc in list(nx.strongly_connected_components(g_same)):
        if len(scc) <= 1:
            continue
        sub = g_same.subgraph(scc).copy()
        while not nx.is_directed_acyclic_graph(sub):
            min_edge = min(
                sub.edges(),
                key=lambda e: float(np.dot(emb_matrix[e[0]], emb_matrix[e[1]])),
            )
            sub.remove_edge(*min_edge)
            if g.has_edge(*min_edge):
                g.remove_edge(*min_edge)
            cycle_removed += 1

    assert nx.is_directed_acyclic_graph(g), "Lỗi nghiêm trọng: G_flow vẫn còn chu trình!"

    flow_rows = [
        {
            "src_old": data["src_old"],
            "dst_new": data["dst_new"],
            "src_idx": int(u),
            "dst_idx": int(v),
        }
        for u, v, data in g.edges(data=True)
    ]
    edges_flow_df = pd.DataFrame(flow_rows, columns=["src_old", "dst_new", "src_idx", "dst_idx"])
    return edges_flow_df, reverse_dropped, cycle_removed


def run_f0_pipeline(cfg: Dict[str, Any], limit: Optional[int] = None) -> Dict[str, Any]:
    """Chạy trọn vẹn quy trình F0 và lưu các file lõi vào `data/processed/`."""
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))

    rpaths = cfg["resolved_paths"]
    f0_cfg = cfg["f0"]
    processed_dir = Path(rpaths["processed_dir"])
    artifacts_dir = Path(rpaths["artifacts_dir"])

    nodes_raw, raw_edges = load_raw_papers_and_refs(
        papers_path=rpaths["raw_papers"],
        refs_path=rpaths["raw_references"],
        external_papers_path=rpaths.get("optional_external_papers"),
        include_external_nodes=bool(f0_cfg.get("include_external_nodes", False)),
        min_abstract_len=int(f0_cfg.get("min_abstract_len", 20)),
        limit=limit,
    )

    dim = int(f0_cfg.get("embedding_dim", 128))
    backend = str(f0_cfg.get("embedding_backend", "auto"))
    specter_model = str(f0_cfg.get("specter_model", "sentence-transformers/allenai-specter"))
    seed = int(cfg.get("seed", 42))

    title_texts = nodes_raw["title"].fillna("").tolist()
    full_texts = [
        f"{t} [SEP] {a}" if ha else t
        for t, a, ha in zip(nodes_raw["title"], nodes_raw["abstract"], nodes_raw["has_abstract"])
    ]
    title_vecs, _ = compute_embeddings_128(title_texts, dim=dim, backend=backend, specter_model=specter_model, seed=seed)
    full_vecs, used_backend = compute_embeddings_128(full_texts, dim=dim, backend=backend, specter_model=specter_model, seed=seed)

    nodes_df, id_remap, clean_embs = deduplicate_nodes(
        nodes_df=nodes_raw,
        title_vecs=title_vecs,
        full_vecs=full_vecs,
        num_perm=int(f0_cfg.get("lsh_num_perm", 128)),
        lsh_threshold=float(f0_cfg.get("lsh_threshold", 0.85)),
        abstract_dup_cos=float(f0_cfg.get("abstract_dup_cos", 0.90)),
        title_dup_cos=float(f0_cfg.get("title_dup_cos", 0.92)),
    )

    pid_to_idx = dict(zip(nodes_df["paper_id"], nodes_df["node_idx"]))
    cite_pairs: set[Tuple[str, str]] = set()
    cite_rows: List[Dict[str, Any]] = []
    for src, dst in raw_edges:
        cs = id_remap.get(src, src)
        cd = id_remap.get(dst, dst)
        if cs == cd or cs not in pid_to_idx or cd not in pid_to_idx:
            continue
        if (cs, cd) in cite_pairs:
            continue
        cite_pairs.add((cs, cd))
        cite_rows.append(
            {
                "src_new": cs,
                "dst_old": cd,
                "src_idx": int(pid_to_idx[cs]),
                "dst_idx": int(pid_to_idx[cd]),
            }
        )
    edges_cite_df = pd.DataFrame(cite_rows, columns=["src_new", "dst_old", "src_idx", "dst_idx"])

    year_map = dict(zip(nodes_df["node_idx"].astype(int), nodes_df["year"].astype(int)))
    edges_flow_df, rev_dropped, cyc_removed = build_strict_dag(edges_cite_df, year_map, clean_embs)

    nodes_df.to_parquet(processed_dir / "nodes.parquet", index=False)
    edges_cite_df.to_parquet(processed_dir / "edges_cite.parquet", index=False)
    edges_flow_df.to_parquet(processed_dir / "edges_flow.parquet", index=False)
    np.save(processed_dir / "embeddings_specter128.npy", clean_embs)

    stats = {
        "n_nodes": int(len(nodes_df)),
        "n_has_abstract": int(nodes_df["has_abstract"].sum()) if len(nodes_df) else 0,
        "n_has_refs": int(nodes_df["has_refs"].sum()) if len(nodes_df) else 0,
        "n_edges_cite": int(len(edges_cite_df)),
        "n_edges_flow_dag": int(len(edges_flow_df)),
        "reverse_time_edges_dropped": int(rev_dropped),
        "same_year_cycle_edges_removed": int(cyc_removed),
        "embedding_backend": used_backend,
        "embedding_shape": list(clean_embs.shape),
    }
    with open(artifacts_dir / "f0_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2, ensure_ascii=False)

    LOGGER.info("F0 hoàn tất: %s", stats)
    return stats


def main() -> None:
    parser = argparse.ArgumentParser(description="F0: Tiền xử lý dữ liệu và xây dựng đồ thị DAG G_flow")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn tới file config.yaml")
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số dòng JSONL để chạy thử nhanh")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_f0_pipeline(cfg, limit=args.limit)


if __name__ == "__main__":
    main()
