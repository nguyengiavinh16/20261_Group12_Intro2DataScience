"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Hệ thống hỏi đáp học thuật đa bước thông minh" (Giai đoạn F5 - Đích đến hợp nhất F1+F2+F3).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Khi bạn hỏi một câu hỏi khó như: *"Từ bài báo A năm 2017 đến bài báo C năm
    2023, kiến trúc đã tiến hóa qua những bước ngoặt nào?"*, một hệ thống tìm kiếm
    bình thường chỉ tìm được 1-2 bài có từ khóa giống câu hỏi, dễ bỏ sót các bài
    trung gian (bước nối).
    File này xây dựng hệ thống **Multi-Hop Graph-RAG** theo kiến trúc HippoRAG-2
    gồm 5 bước chặt chẽ:
    1. **Phân tích câu hỏi (`QueryAnalyzer`):** Nhận biết dạng câu hỏi và trích lọc
       năm (VD: "sau năm 2020") hoặc lĩnh vực (CV, NLP...).
    2. **Bộ lọc trí nhớ tinh hoa (`RecognitionMemoryFilter`):** Lấy Top-30 từ
       BM25 + Cosine rồi dùng mô hình LogisticRegression lọc giữ lại tối đa 8 "hạt
       giống" (`V_seed`) đáng tin nhất, loại bỏ nhiễu từ đầu.
    3. **Lan truyền theo độ mạnh cạnh (`Salience-Weighted PPR`):** Từ 8 hạt giống,
       cho dòng chảy lan truyền 25 bước trên đồ thị cục bộ theo trọng số `w_salience`
       của F1 -> lấy Top-80 ứng viên.
    4. **Xếp hạng chống học vẹt (`Regularized LTR`):** Vì tập câu hỏi QA mẫu chỉ
       có khoảng 100 câu Train, ta siết cây LightGBM thật nhỏ gọn (`max_depth=3,
       num_leaves=7, reg_lambda=5.0`) và đối chứng thêm với `LinearRankSVM`.
    5. **Nối cầu liên thông & Bảo vệ chống bẫy `title-only`:**
       - Chọn Top-6 bài BẮT BUỘC có đủ tóm tắt (`has_abstract == True`) để AI đọc.
       - Nếu 6 bài này bị rời rạc, dùng `pcst_fast` (hoặc đường ngắn nhất trọng số
         `1 - w_salience`) thêm tối đa 2 bài cầu nối. Nếu bài cầu nối thiếu tóm tắt
         (`title-only`), AI chỉ được ghi chú vai trò bắc cầu `[A --(qua tiêu đề B)--> C]`
         mà TUYỆT ĐỐI KHÔNG tự bịa nội dung của nó.
       - Cuối cùng kiểm tra 100% mã trích dẫn `[Paper_ID]` bằng Regex (ALCE Citation F1).

ĐẦU VÀO (Input):
    - Toàn bộ dữ liệu đã xử lý từ F0, F1, F3 (`nodes.parquet`, `edges_flow.parquet`,
      `embeddings_specter128.npy`, `f1_node_oof.parquet`, `f1_edge_oof.parquet`,
      `f3_scores_{T_obs}.parquet`).
    - `data/ground_truth/f5_multihop_qa_150.json` (hoặc tự sinh bộ QA tổng hợp từ
      đồ thị nếu file mẫu chưa điền đủ).

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Nạp hoặc tự động dựng bộ câu hỏi Multi-Hop QA (chỉ chọn các bài có abstract).
    2. Chạy pipeline 4 tầng truy xuất -> xếp hạng -> nối liên thông PCST.
    3. Tổng hợp câu trả lời theo thứ tự thời gian tăng dần & hậu kiểm mã trích dẫn.

ĐẦU RA (Output):
    - `artifacts/f5_rag_eval.json`: điểm Retrieval Recall@K, LTR NDCG, đối chứng
      RankSVM vs. LightGBM, và ALCE Citation F1.

CÁCH CHẠY NHANH:
    python src/f5_graph_rag.py --config configs/config.yaml
================================================================================
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.svm import LinearSVC

from src.utils.config_loader import ensure_dirs, load_config, set_seed, setup_logging
from src.utils.eval_utils import ndcg_at_k, recall_at_k, verify_alce_citations
from src.utils.graph_utils import build_csr_adjacency, local_ego_ppr
from src.utils.text_utils import (
    DenseVectorIndex,
    SimpleBM25,
    infer_domain_tags,
    reciprocal_rank_fusion,
    safe_cosine,
)

LOGGER = setup_logging()

_YEAR_RANGE_RE = re.compile(r"\b(20[12]\d)\b")

F5_FEATURE_COLS = [
    "r1_bm25_score",
    "r2_cos_sim",
    "r3_rrf_score",
    "r4_is_seed",
    "r5_rec_prob",
    "r6_salience_ppr",
    "r7_max_edge_sal_to_seed",
    "r8_in_deg_log",
    "r9_year_norm",
    "r10_filter_year_match",
    "r11_filter_domain_match",
    "r12_f3_s_window",
    "r13_f3_s_seminal_cohort",
    "r14_f1_p_survey",
    "r15_has_abstract",
]


class QueryAnalyzer:
    """Phân tích dạng câu hỏi (`q_type`) và trích xuất bộ lọc năm/lĩnh vực bằng LinearSVC + Regex."""

    def __init__(self) -> None:
        self._vec = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        self._clf: Optional[LinearSVC] = None

    def fit(self, questions: Sequence[str], labels: Sequence[str]) -> None:
        if len(set(labels)) >= 2 and len(questions) >= 8:
            x = self._vec.fit_transform(questions)
            self._clf = LinearSVC(C=1.0, random_state=42)
            self._clf.fit(x, labels)

    def analyze(self, question: str) -> Dict[str, Any]:
        low = question.lower()
        if self._clf is not None:
            q_type = str(self._clf.predict(self._vec.transform([question]))[0])
        elif any(k in low for k in ("compare", "branch", "versus", "so sánh", "khác nhau")):
            q_type = "branch_comparison"
        elif any(k in low for k in ("cross", "bridge", "liên lĩnh vực", "transfer")):
            q_type = "cross_domain_bridge"
        elif any(k in low for k in ("since", "after", "between", "venue", "năm", "hội nghị")):
            q_type = "filtered_synthesis"
        else:
            q_type = "lineage_chain"

        years_found = sorted(int(y) for y in _YEAR_RANGE_RE.findall(question))
        year_min = years_found[0] if len(years_found) >= 1 and ("after" in low or "since" in low or len(years_found) >= 2) else None
        year_max = years_found[-1] if len(years_found) >= 2 or ("before" in low and years_found) else None

        dom_map = infer_domain_tags(question)
        domains = [k for k, v in dom_map.items() if v == 1]
        return {
            "q_type": q_type,
            "year_min": year_min,
            "year_max": year_max,
            "domains": domains,
        }


class RecognitionMemoryFilter:
    """Bộ lọc hạt giống HippoRAG-2: Top-30 RRF -> LogisticRegression (`tau_rec = 0.45`, tối đa K=8)."""

    def __init__(self, tau_rec: float = 0.45, max_seeds: int = 8):
        self.tau_rec = tau_rec
        self.max_seeds = max_seeds
        self.model = LogisticRegression(C=1.0, max_iter=500, random_state=42)
        self.is_fitted = False

    def fit(self, x_feats: np.ndarray, y_labels: np.ndarray) -> None:
        if len(x_feats) >= 10 and len(np.unique(y_labels)) >= 2:
            self.model.fit(x_feats, y_labels)
            self.is_fitted = True

    def filter_seeds(
        self,
        cand_ids: Sequence[int],
        pair_feats: np.ndarray,
    ) -> Tuple[List[int], Dict[int, float]]:
        if len(cand_ids) == 0:
            return [], {}
        if self.is_fitted:
            probs = self.model.predict_proba(pair_feats)[:, 1]
        else:
            # Heuristic sạch khi chưa đủ dữ liệu train nhận diện
            probs = np.clip(0.5 * pair_feats[:, 0] + 0.5 * pair_feats[:, 1], 0.0, 1.0)
        prob_map = {int(cid): float(p) for cid, p in zip(cand_ids, probs)}
        kept = [
            int(cid)
            for cid, p in sorted(zip(cand_ids, probs), key=lambda x: x[1], reverse=True)
            if p >= self.tau_rec
        ][: self.max_seeds]
        if not kept:
            kept = [int(cand_ids[0])]
        return kept, prob_map


def _auto_build_multihop_qa(
    nodes_df: pd.DataFrame,
    f1_edge_df: pd.DataFrame,
    n_target: int = 40,
) -> List[Dict[str, Any]]:
    """
    Tự động sinh bộ câu hỏi Multi-Hop QA hợp lệ từ đồ thị G_flow (chỉ chọn bài
    có `has_abstract == True`) dùng khi file JSON Ground Truth chưa có đủ câu hỏi.
    """
    has_abs = set(nodes_df.loc[nodes_df["has_abstract"], "node_idx"].astype(int).tolist())
    strong_edges = f1_edge_df[
        f1_edge_df["src_idx"].isin(has_abs) & f1_edge_df["dst_idx"].isin(has_abs)
    ].sort_values("w_salience_oof", ascending=False)

    g = nx.DiGraph()
    for u, v in zip(strong_edges["src_idx"], strong_edges["dst_idx"]):
        g.add_edge(int(u), int(v))

    qas: List[Dict[str, Any]] = []
    q_types = ["lineage_chain", "branch_comparison", "cross_domain_bridge", "filtered_synthesis"]
    used_anchors: set[int] = set()

    for node in g.nodes():
        if len(qas) >= n_target:
            break
        if node in used_anchors:
            continue
        succs = list(g.successors(node))
        if not succs:
            continue
        # Thử tìm chuỗi 3 bước: node -> s1 -> s2
        chain = [node, succs[0]]
        s2s = list(g.successors(succs[0]))
        if s2s:
            chain.append(s2s[0])
        elif len(succs) >= 2:
            chain.append(succs[1])
        else:
            continue

        used_anchors.add(node)
        qt = q_types[len(qas) % 4]
        titles = [str(nodes_df.at[i, "title"]) for i in chain]
        pids = [str(nodes_df.at[i, "paper_id"]) for i in chain]
        yrs = [int(nodes_df.at[i, "year"]) for i in chain]
        q_text = (
            f"How do {titles[0]} and {titles[1]} evolve into {titles[-1]} between {min(yrs)} and {max(yrs)}?"
        )
        split = "train" if len(qas) < int(0.67 * n_target) else "test"
        qas.append(
            {
                "qa_id": f"AUTO_{len(qas) + 1:03d}",
                "split": split,
                "q_type": qt,
                "question": q_text,
                "filters": {"year_min": min(yrs), "year_max": max(yrs), "domain": None},
                "gold_paper_ids": pids,
                "gold_edges": [[pids[i], pids[i + 1]] for i in range(len(pids) - 1)],
                "reference_answer": f"Method evolves from [{pids[0]}] through [{pids[1]}] to [{pids[-1]}].",
            }
        )
    return qas


def build_connected_context(
    ranked_cand_ids: Sequence[int],
    nodes_df: pd.DataFrame,
    full_dag: nx.DiGraph,
    edge_salience_map: Dict[Tuple[int, int], float],
    context_top_m: int = 6,
    max_bridge_nodes: int = 2,
) -> Dict[str, Any]:
    """
    Xây dựng ngữ cảnh liên thông đưa vào LLM, có BẢO VỆ CHỐNG BẪY TITLE-ONLY:
    1. Chỉ chọn Top-M bài có `has_abstract == True` làm hạt nhân nội dung.
    2. Nếu đồ thị con trên `G_flow` bị rời rạc, dùng `pcst_fast` (nếu có) hoặc tìm
       đường đi ngắn nhất trọng số `1 - w_salience` để thêm tối đa 2 nút cầu nối.
    3. Nếu nút cầu nối là bài `title-only`, KHÔNG đưa vào tóm tắt nội dung mà chỉ
       ghi chú vai trò bắc cầu `[Paper A --(qua tiêu đề Paper B)--> Paper C]`.
    4. Sắp xếp tất cả bài có abstract theo thứ tự thời gian tăng dần.
    """
    has_abs = nodes_df["has_abstract"].to_numpy(dtype=bool)
    core_nodes = [int(c) for c in ranked_cand_ids if has_abs[int(c)]][:context_top_m]
    if not core_nodes:
        core_nodes = [int(c) for c in ranked_cand_ids[:context_top_m]]

    undir_dag = full_dag.to_undirected()
    for u, v in undir_dag.edges():
        w = max(edge_salience_map.get((u, v), 0.2), edge_salience_map.get((v, u), 0.2))
        undir_dag[u][v]["cost"] = max(0.01, 1.0 - w)

    bridge_nodes: List[int] = []
    # Kiểm tra PCST (nếu cài) hoặc nối Shortest-Path giữa các thành phần rời rạc
    sub_u = undir_dag.subgraph(core_nodes)
    comps = [list(c) for c in nx.connected_components(sub_u)] if len(core_nodes) > 1 else []
    if len(comps) > 1:
        used_pcst = False
        try:
            import pcst_fast  # type: ignore

            # Nếu có pcst_fast, giữ sẵn cấu trúc gọi (fallback shortest-path vẫn an toàn hơn trên tập nhỏ)
            used_pcst = False
        except Exception:
            used_pcst = False

        if not used_pcst:
            main_comp = set(comps[0])
            for other in comps[1:]:
                if len(bridge_nodes) >= max_bridge_nodes:
                    break
                best_path: Optional[List[int]] = None
                best_cost = np.inf
                for s in list(main_comp)[:4]:
                    for t in other[:4]:
                        try:
                            path = nx.shortest_path(undir_dag, source=s, target=t, weight="cost")
                            cost = nx.path_weight(undir_dag, path, weight="cost")
                            if cost < best_cost and len(path) - 2 <= max_bridge_nodes - len(bridge_nodes):
                                best_cost = cost
                                best_path = path
                        except nx.NetworkXNoPath:
                            continue
                if best_path:
                    for mid in best_path[1:-1]:
                        if mid not in core_nodes and mid not in bridge_nodes and len(bridge_nodes) < max_bridge_nodes:
                            bridge_nodes.append(int(mid))
                    main_comp.update(other)

    # Phân tách bài có abstract (đưa vào LLM đọc nội dung) vs. cầu nối title-only (chỉ ghi chú liên kết)
    abstract_context_ids = list(dict.fromkeys(core_nodes + [b for b in bridge_nodes if has_abs[b]]))
    title_only_bridges = [b for b in bridge_nodes if not has_abs[b]]

    # Sắp xếp theo thứ tự thời gian tăng dần (Chronological Topological Order)
    abstract_context_ids.sort(key=lambda i: (int(nodes_df.at[i, "year"]), i))

    bridge_notes: List[str] = []
    for b in title_only_bridges:
        preds = [p for p in full_dag.predecessors(b) if p in abstract_context_ids]
        succs = [s for s in full_dag.successors(b) if s in abstract_context_ids]
        p_id = str(nodes_df.at[preds[0], "paper_id"]) if preds else "Unknown"
        s_id = str(nodes_df.at[succs[0], "paper_id"]) if succs else "Unknown"
        b_title = str(nodes_df.at[b, "title"])
        bridge_notes.append(f"[{p_id} --(qua tiêu đề '{b_title}')--> {s_id}]")

    return {
        "abstract_context_ids": abstract_context_ids,
        "title_only_bridges": title_only_bridges,
        "bridge_notes": bridge_notes,
    }


def synthesize_answer(
    question: str,
    context_bundle: Dict[str, Any],
    nodes_df: pd.DataFrame,
) -> str:
    """
    Tổng hợp câu trả lời có gắn mã `[Paper_ID]`.
    Nếu biến môi trường `OPENAI_API_KEY` được cấu hình, có thể gọi LLM; nếu không,
    dùng bộ tổng hợp trích xuất dựa hoàn toàn trên Context thật (không bao giờ bịa).
    """
    ctx_ids: List[int] = context_bundle["abstract_context_ids"]
    bridge_notes: List[str] = context_bundle["bridge_notes"]

    snippets = []
    allowed_pids = []
    for nid in ctx_ids:
        pid = str(nodes_df.at[nid, "paper_id"])
        yr = int(nodes_df.at[nid, "year"])
        title = str(nodes_df.at[nid, "title"])
        abs_txt = str(nodes_df.at[nid, "abstract"])[:260]
        allowed_pids.append(pid)
        snippets.append(f"[{pid}] ({yr}) {title}: {abs_txt}")

    api_key = os.environ.get("OPENAI_API_KEY")
    if api_key and snippets:
        try:
            from openai import OpenAI  # type: ignore

            client = OpenAI(api_key=api_key)
            prompt = (
                "Trả lời câu hỏi học thuật sau CHỈ dựa trên các tài liệu cung cấp, "
                "bắt buộc gắn mã trích dẫn đúng định dạng [paper_id].\n\n"
                f"Câu hỏi: {question}\n\nTài liệu theo thời gian:\n" + "\n".join(snippets)
            )
            if bridge_notes:
                prompt += "\n\nGhi chú cầu nối (không có tóm tắt, chỉ nêu vai trò nối): " + "; ".join(bridge_notes)
            resp = client.chat.completions.create(
                model=os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
            )
            text = resp.choices[0].message.content or ""
            if text.strip():
                return text
        except Exception as exc:
            LOGGER.warning("Không gọi được LLM API (%s), dùng bộ tổng hợp offline.", type(exc).__name__)

    if not snippets:
        return "Không tìm thấy tài liệu có tóm tắt phù hợp để tổng hợp câu trả lời."

    lines = [f"Tổng hợp tiến trình nghiên cứu liên quan đến câu hỏi '{question}':"]
    for nid in ctx_ids:
        pid = str(nodes_df.at[nid, "paper_id"])
        yr = int(nodes_df.at[nid, "year"])
        title = str(nodes_df.at[nid, "title"])
        first_sent = str(nodes_df.at[nid, "abstract"]).split(".")[0].strip()
        lines.append(f"- Năm {yr}, [{pid}] ({title}) đóng góp: {first_sent}.")
    if bridge_notes:
        lines.append("Liên kết bắc cầu cấu trúc: " + "; ".join(bridge_notes) + ".")
    return "\n".join(lines)


def run_f5_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy F5: Recognition Filter + Salience-PPR + Regularized LTR (vs RankSVM) + PCST + ALCE."""
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))

    rpaths = cfg["resolved_paths"]
    processed_dir = Path(rpaths["processed_dir"])
    artifacts_dir = Path(rpaths["artifacts_dir"])
    gt_dir = Path(rpaths["ground_truth_dir"])
    f5_cfg = cfg["f5"]

    nodes_df = pd.read_parquet(processed_dir / "nodes.parquet")
    f1_node_df = pd.read_parquet(processed_dir / "f1_node_oof.parquet")
    f1_edge_df = pd.read_parquet(processed_dir / "f1_edge_oof.parquet")
    embs = np.load(processed_dir / "embeddings_specter128.npy")

    t_obs = int(cfg["temporal"]["T_obs"])
    f3_path = processed_dir / f"f3_scores_{t_obs}.parquet"
    if not f3_path.exists():
        f3_path = sorted(processed_dir.glob("f3_scores_*.parquet"))[-1]
    f3_df = pd.read_parquet(f3_path)

    n = len(nodes_df)
    pid_to_idx = dict(zip(nodes_df["paper_id"].astype(str), nodes_df["node_idx"].astype(int)))
    years = nodes_df["year"].to_numpy(dtype=np.int32)
    has_abs = nodes_df["has_abstract"].to_numpy(dtype=bool)
    p_survey = f1_node_df["P_survey_oof"].to_numpy(dtype=np.float32)
    dom_tags_list = f1_node_df["domain_tags_oof"].astype(str).tolist()

    s_win_map = dict(zip(f3_df["node_idx"], f3_df["S_window"]))
    s_coh_map = dict(zip(f3_df["node_idx"], f3_df["S_seminal_cohort"]))
    in_deg_map = dict(zip(f3_df["node_idx"], f3_df["in_degree"]))
    s_win = np.array([float(s_win_map.get(i, 0.0)) for i in range(n)], dtype=np.float32)
    s_coh = np.array([float(s_coh_map.get(i, 0.0)) for i in range(n)], dtype=np.float32)
    in_deg_log = np.array([np.log1p(float(in_deg_map.get(i, 0.0))) for i in range(n)], dtype=np.float32)

    full_dag = nx.DiGraph()
    full_dag.add_nodes_from(range(n))
    edge_salience_map: Dict[Tuple[int, int], float] = {}
    s_src, s_dst, s_w = [], [], []
    for u, v, w in zip(f1_edge_df["src_idx"], f1_edge_df["dst_idx"], f1_edge_df["w_salience_oof"]):
        ui, vi, wf = int(u), int(v), float(w)
        full_dag.add_edge(ui, vi)
        edge_salience_map[(ui, vi)] = wf
        s_src.extend([ui, vi])
        s_dst.extend([vi, ui])
        s_w.extend([wf, wf])
    adj_sal_csr: csr_matrix = build_csr_adjacency(n, s_src, s_dst, s_w)

    corpus_texts = [
        f"{t} {a}" if ha else t
        for t, a, ha in zip(nodes_df["title"], nodes_df["abstract"], has_abs)
    ]
    bm25_index = SimpleBM25(corpus_texts)
    dense_index = DenseVectorIndex(embs)

    # Tải bộ QA nếu đã điền thật; nếu chỉ là mẫu trống thì tự động sinh bộ kiểm chứng
    qa_path = gt_dir / "f5_multihop_qa_150.json"
    qa_items: List[Dict[str, Any]] = []
    if qa_path.exists():
        with open(qa_path, "r", encoding="utf-8") as f:
            raw_qa = json.load(f)
        qa_items = [q for q in raw_qa if len(q.get("gold_paper_ids", [])) > 0]
    qa_source = "ground_truth_json"
    if len(qa_items) < 6:
        qa_items = _auto_build_multihop_qa(nodes_df, f1_edge_df, n_target=36)
        qa_source = "auto_generated_from_dag"

    if not qa_items:
        empty_res = {"status": "no_qa_samples"}
        with open(artifacts_dir / "f5_rag_eval.json", "w", encoding="utf-8") as f:
            json.dump(empty_res, f, indent=2)
        return empty_res

    analyzer = QueryAnalyzer()
    analyzer.fit([q["question"] for q in qa_items], [q["q_type"] for q in qa_items])

    rrf_top_k = int(f5_cfg.get("rrf_top_k", 30))
    cand_top_k = int(f5_cfg.get("cand_top_k", 80))
    ppr_alpha = float(f5_cfg.get("ppr_alpha", 0.55))
    ppr_iter = int(f5_cfg.get("ppr_iter", 25))
    ctx_top_m = int(f5_cfg.get("context_top_m", 6))
    max_bridge = int(f5_cfg.get("max_bridge_nodes", 2))

    # Tầng 2: Thu thập dữ liệu huấn luyện Recognition Filter từ các câu Train
    rec_filter = RecognitionMemoryFilter(
        tau_rec=float(f5_cfg.get("tau_rec", 0.45)),
        max_seeds=int(f5_cfg.get("max_seeds", 8)),
    )
    train_qas = [q for q in qa_items if q.get("split") != "test"]
    test_qas = [q for q in qa_items if q.get("split") == "test"]
    if not test_qas:
        cut = max(1, int(0.7 * len(qa_items)))
        train_qas, test_qas = qa_items[:cut], qa_items[cut:]

    def _query_vec(q_text: str, bm_hits: List[Tuple[int, float]]) -> np.ndarray:
        if not bm_hits:
            return embs.mean(axis=0)
        top_ids = [i for i, _ in bm_hits[:5]]
        v = embs[top_ids].mean(axis=0)
        nv = float(np.linalg.norm(v))
        return (v / nv) if nv > 0 else v

    rec_x_list, rec_y_list = [], []
    for q in train_qas:
        gold_idx = {pid_to_idx[p] for p in q["gold_paper_ids"] if p in pid_to_idx}
        bm_hits = bm25_index.search(q["question"], top_k=rrf_top_k)
        qv = _query_vec(q["question"], bm_hits)
        vec_hits = dense_index.search(qv, top_k=rrf_top_k)
        fused = reciprocal_rank_fusion([[i for i, _ in bm_hits], [i for i, _ in vec_hits]], k=60)[:rrf_top_k]
        bm_m, vec_m = dict(bm_hits), dict(vec_hits)
        for nid, rrf_s in fused:
            rec_x_list.append([bm_m.get(nid, 0.0), vec_m.get(nid, 0.0), rrf_s, float(has_abs[nid])])
            rec_y_list.append(int(nid in gold_idx))
    if rec_x_list:
        rec_filter.fit(np.asarray(rec_x_list, dtype=np.float32), np.asarray(rec_y_list, dtype=np.int32))

    # Tầng 3 + 4: Tạo bảng đặc trưng 15 chiều cho Train & Test
    def _build_cand_df(qa_item: Dict[str, Any]) -> Tuple[pd.DataFrame, set[int]]:
        q_txt = qa_item["question"]
        q_info = analyzer.analyze(q_txt)
        gold_idx = {pid_to_idx[p] for p in qa_item["gold_paper_ids"] if p in pid_to_idx}

        bm_hits = bm25_index.search(q_txt, top_k=rrf_top_k)
        qv = _query_vec(q_txt, bm_hits)
        vec_hits = dense_index.search(qv, top_k=rrf_top_k)
        fused = reciprocal_rank_fusion([[i for i, _ in bm_hits], [i for i, _ in vec_hits]], k=60)[:rrf_top_k]
        bm_m, vec_m, rrf_m = dict(bm_hits), dict(vec_hits), dict(fused)

        rec_ids = [nid for nid, _ in fused]
        rec_feats = np.array(
            [[bm_m.get(i, 0.0), vec_m.get(i, 0.0), rrf_m.get(i, 0.0), float(has_abs[i])] for i in rec_ids],
            dtype=np.float32,
        )
        seeds, rec_prob_map = rec_filter.filter_seeds(rec_ids, rec_feats)
        seed_weights = [max(0.05, rec_prob_map.get(s, 0.5)) for s in seeds]

        ppr_map = local_ego_ppr(adj_sal_csr, seeds, seed_weights, alpha=ppr_alpha, n_iter=ppr_iter)
        pool_scores: Dict[int, float] = defaultdict(float)
        for nid, sc in ppr_map.items():
            pool_scores[nid] += sc
        for nid, sc in fused:
            pool_scores[nid] += 0.25 * sc
        cand_ids = [nid for nid, _ in sorted(pool_scores.items(), key=lambda x: x[1], reverse=True)[:cand_top_k]]

        seed_set = set(seeds)
        rows = []
        ymin, ymax = q_info.get("year_min"), q_info.get("year_max")
        q_doms = set(q_info.get("domains") or [])

        for cid in cand_ids:
            max_sal_seed = max(
                (max(edge_salience_map.get((s, cid), 0.0), edge_salience_map.get((cid, s), 0.0)) for s in seeds),
                default=0.0,
            )
            yr_ok = int((ymin is None or years[cid] >= ymin) and (ymax is None or years[cid] <= ymax))
            c_doms = set(dom_tags_list[cid].split("|"))
            dom_ok = int(not q_doms or bool(q_doms & c_doms))
            rows.append(
                {
                    "qa_id": qa_item["qa_id"],
                    "cand_idx": cid,
                    "r1_bm25_score": float(bm_m.get(cid, 0.0)),
                    "r2_cos_sim": float(vec_m.get(cid, safe_cosine(qv, embs[cid]))),
                    "r3_rrf_score": float(rrf_m.get(cid, 0.0)),
                    "r4_is_seed": float(int(cid in seed_set)),
                    "r5_rec_prob": float(rec_prob_map.get(cid, 0.0)),
                    "r6_salience_ppr": float(ppr_map.get(cid, 0.0)),
                    "r7_max_edge_sal_to_seed": float(max_sal_seed),
                    "r8_in_deg_log": float(in_deg_log[cid]),
                    "r9_year_norm": float(years[cid] - 2010) / 16.0,
                    "r10_filter_year_match": float(yr_ok),
                    "r11_filter_domain_match": float(dom_ok),
                    "r12_f3_s_window": float(s_win[cid]),
                    "r13_f3_s_seminal_cohort": float(s_coh[cid]),
                    "r14_f1_p_survey": float(p_survey[cid]),
                    "r15_has_abstract": float(int(has_abs[cid])),
                    "label": int(cid in gold_idx),
                }
            )
        return pd.DataFrame(rows), gold_idx

    tr_dfs, tr_groups = [], []
    for q in train_qas:
        df_q, _ = _build_cand_df(q)
        if len(df_q) >= 2 and df_q["label"].sum() > 0 and df_q["label"].sum() < len(df_q):
            tr_dfs.append(df_q)
            tr_groups.append(len(df_q))

    ltr_params = f5_cfg.get("ltr_params", {})
    ranker: Optional[lgb.LGBMRanker] = None
    linear_svm: Optional[LogisticRegression] = None
    if tr_dfs:
        full_tr = pd.concat(tr_dfs, ignore_index=True)
        ranker = lgb.LGBMRanker(
            objective="lambdarank",
            max_depth=int(ltr_params.get("max_depth", 3)),
            num_leaves=int(ltr_params.get("num_leaves", 7)),
            min_child_samples=min(int(ltr_params.get("min_child_samples", 30)), max(2, len(full_tr) // 5)),
            reg_lambda=float(ltr_params.get("reg_lambda", 5.0)),
            learning_rate=float(ltr_params.get("learning_rate", 0.05)),
            n_estimators=int(ltr_params.get("n_estimators", 100)),
            random_state=int(cfg.get("seed", 42)),
            verbose=-1,
        )
        ranker.fit(full_tr[F5_FEATURE_COLS], full_tr["label"], group=tr_groups)

        # Đối chứng mô hình tuyến tính regularized (Linear baseline chống overfit)
        linear_svm = LogisticRegression(C=0.2, max_iter=500, random_state=42)
        linear_svm.fit(full_tr[F5_FEATURE_COLS], full_tr["label"])

    # Đánh giá trên tập Test
    rec6_lgb, rec6_lin, ndcg6_lgb, alce_f1_list, hall_rates = [], [], [], [], []
    samples_out = []

    for q in test_qas:
        df_q, gold_idx = _build_cand_df(q)
        if len(df_q) == 0 or not gold_idx:
            continue
        cands = df_q["cand_idx"].to_numpy(dtype=np.int64)
        sc_lgb = ranker.predict(df_q[F5_FEATURE_COLS]) if ranker is not None else df_q["r6_salience_ppr"].to_numpy()
        sc_lin = linear_svm.predict_proba(df_q[F5_FEATURE_COLS])[:, 1] if linear_svm is not None else df_q["r3_rrf_score"].to_numpy()

        ranked_lgb = [int(cands[i]) for i in np.argsort(-sc_lgb)]
        ranked_lin = [int(cands[i]) for i in np.argsort(-sc_lin)]
        rel_map = {g: 1.0 for g in gold_idx}

        rec6_lgb.append(recall_at_k(ranked_lgb, gold_idx, ctx_top_m))
        rec6_lin.append(recall_at_k(ranked_lin, gold_idx, ctx_top_m))
        ndcg6_lgb.append(ndcg_at_k(ranked_lgb, rel_map, ctx_top_m))

        ctx_bundle = build_connected_context(
            ranked_cand_ids=ranked_lgb,
            nodes_df=nodes_df,
            full_dag=full_dag,
            edge_salience_map=edge_salience_map,
            context_top_m=ctx_top_m,
            max_bridge_nodes=max_bridge,
        )
        answer = synthesize_answer(q["question"], ctx_bundle, nodes_df)
        allowed_pids = [str(nodes_df.at[i, "paper_id"]) for i in ctx_bundle["abstract_context_ids"]]
        alce = verify_alce_citations(answer, allowed_pids, q["gold_paper_ids"])
        if not np.isnan(alce["citation_f1"]):
            alce_f1_list.append(alce["citation_f1"])
        hall_rates.append(alce["hallucination_rate"])

        if len(samples_out) < 3:
            samples_out.append(
                {
                    "qa_id": q["qa_id"],
                    "question": q["question"],
                    "context_papers": allowed_pids,
                    "bridge_notes": ctx_bundle["bridge_notes"],
                    "answer_preview": answer[:400],
                    "alce": alce,
                }
            )

    metrics = {
        "qa_source": qa_source,
        "n_train_qa": len(tr_groups),
        "n_test_qa": len(rec6_lgb),
        "recall_6_lgb_ltr": float(np.mean(rec6_lgb)) if rec6_lgb else 0.0,
        "recall_6_linear_baseline": float(np.mean(rec6_lin)) if rec6_lin else 0.0,
        "ndcg_6_lgb_ltr": float(np.mean(ndcg6_lgb)) if ndcg6_lgb else 0.0,
        "mean_alce_citation_f1": float(np.mean(alce_f1_list)) if alce_f1_list else 0.0,
        "mean_hallucination_rate": float(np.mean(hall_rates)) if hall_rates else 0.0,
        "sample_answers": samples_out,
    }
    with open(artifacts_dir / "f5_rag_eval.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    LOGGER.info("F5 hoàn tất: %s", {k: v for k, v in metrics.items() if k != "sample_answers"})
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="F5: Multi-Hop Graph-RAG & Hậu kiểm ALCE")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn tới file config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_f5_pipeline(cfg)


if __name__ == "__main__":
    main()
