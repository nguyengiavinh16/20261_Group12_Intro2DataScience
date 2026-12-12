"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Bài kiểm tra tổng hợp tự động" (End-to-End Smoke Test cho toàn bộ hệ thống F0–F5).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Trước khi chạy chương trình trên dữ liệu thật khổng lồ (130,000+ bài báo,
    mất nhiều thời gian), các kỹ sư phần mềm luôn tạo một "mô hình thu nhỏ"
    khoảng 60 bài báo giả lập có đầy đủ mọi tình huống oái oăm ngoài đời thật:
    - Hai bài báo xuất bản cùng năm trích dẫn vòng tròn lẫn nhau (để thử F0).
    - Bài báo bị thiếu tóm tắt `title-only` và thiếu danh sách tham khảo (để
      thử F0, F1 giữ `NaN` và thử F5 không bịa nội dung).
    - Bài báo tổng quan (Survey) có nhiều trích dẫn (để thử F2 xóa bài Survey
      khỏi đồ thị trước khi tìm đường).
    - Các bài báo trải dài từ năm 2015 đến 2025 kèm dữ liệu giải thưởng mẫu (để
      thử F3 tính điểm theo từng mốc năm 2021, 2023, 2026 và kiểm định 3 tầng).
    - Bản nháp mới năm 2024–2025 để thử F4 gợi ý tài liệu và F5 hỏi đáp RAG.

    Nếu bài kiểm tra này chạy xanh toàn bộ (`PASSED`), nghĩa là đường ống
    F0 -> F1 -> F3 -> F2 -> F4 -> F5 đã nối khớp 100% và không có lỗi lập trình!

ĐẦU VÀO (Input):
    - Dữ liệu tổng hợp tạo tạm trong thư mục `tmp_path` của `pytest` (không làm
      bẩn dữ liệu thật của nhóm).

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Tạo file JSONL bài báo, JSONL trích dẫn và 3 file Ground Truth mẫu.
    2. Chạy lần lượt F0 -> F1 -> F3 -> F2 -> F4 -> F5.
    3. Kiểm tra từng điều kiện an toàn: DAG không chu trình, `NaN` ở cột khuyết
       của F1, chống leakage theo thời gian ở F3, xóa Survey ở F2, Local Ego-PPR
       ở F4, và bảo vệ `title-only` + Regex ALCE ở F5.

ĐẦU RA (Output):
    - Báo cáo `PASSED / FAILED` của `pytest`.

CÁCH CHẠY NHANH:
    C:\\Users\\NCPC\\AppData\\Local\\Programs\\Python\\Python310\\python.exe -m pytest tests/test_pipeline_smoke.py -v
================================================================================
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import networkx as nx
import numpy as np
import pandas as pd

from src.f0_preprocess import run_f0_pipeline
from src.f1_salience_roles import run_f1_pipeline
from src.f2_lineage_dag import run_f2_pipeline
from src.f3_foundational import _build_bounded_query_groups, run_f3_pipeline
from src.f4_draft_recommend import run_f4_pipeline
from src.f5_graph_rag import build_connected_context, run_f5_pipeline
from src.utils.eval_utils import verify_alce_citations, wilcoxon_comparison
from src.utils.text_utils import normalize_title


def _build_synthetic_workspace(tmp_path: Path) -> Dict[str, Any]:
    """Tạo bộ dữ liệu giả lập ~56 bài báo có đủ chu trình, title-only, survey và ground truth."""
    raw_dir = tmp_path / "data" / "raw"
    proc_dir = tmp_path / "data" / "processed"
    gt_dir = tmp_path / "data" / "ground_truth"
    art_dir = tmp_path / "artifacts"
    for d in (raw_dir, proc_dir, gt_dir, art_dir):
        d.mkdir(parents=True, exist_ok=True)

    papers: List[Dict[str, Any]] = []
    refs_list: List[Dict[str, Any]] = []

    topics = [
        ("Vision Transformer", "CV", "vision transformer image patch attention representation"),
        ("Graph Neural Network", "Graph", "graph neural network message passing node citation"),
        ("Reinforcement Learning Policy", "RL", "reinforcement learning policy gradient reward trajectory"),
        ("Language Model Pretraining", "NLP", "language model pretraining transformer token attention"),
    ]

    pid_by_topic_year: Dict[tuple[int, int], str] = {}
    years = [2015, 2016, 2017, 2018, 2019, 2020, 2021, 2022, 2023, 2024, 2025]

    idx = 0
    for t_i, (t_name, dom, kws) in enumerate(topics):
        for y in years:
            pid = f"P_{t_i}_{y}"
            pid_by_topic_year[(t_i, y)] = pid
            # Cố tình tạo vài bài title-only (abstract rỗng)
            is_title_only = (t_i == 1 and y in (2018, 2022)) or (t_i == 2 and y == 2020)
            abs_text = "" if is_title_only else (
                f"Existing methods face challenges in {kws}. "
                f"We propose a novel {t_name} architecture for year {y} improving {kws}. "
                f"Extensive experiments outperform state-of-the-art baselines on standard benchmarks."
            )
            papers.append(
                {
                    "paperId": pid,
                    "title": f"{t_name} Architecture Step {y}",
                    "abstract": abs_text,
                    "year": y,
                    "conference": ["NeurIPS", "ICLR", "CVPR", "ICML"][(t_i + y) % 4],
                    "citationCount": max(1, (2026 - y) * 15 + t_i * 5),
                    "in_official_list": True,
                }
            )
            idx += 1

    for t_i in range(len(topics)):
        for y in years:
            pid = pid_by_topic_year[(t_i, y)]
            # Trích dẫn chuỗi các năm trước trong cùng chủ đề + 1 bài chéo chủ đề
            my_refs = [pid_by_topic_year[(t_i, prev_y)] for prev_y in years if prev_y < y]
            if y >= 2018:
                other_t = (t_i + 1) % len(topics)
                my_refs.append(pid_by_topic_year[(other_t, y - 1)])
            # Tạo 1 bài thiếu danh sách tham khảo (has_refs == False)
            if t_i == 3 and y == 2019:
                my_refs = []
            refs_list.append({"paperId": pid, "references": my_refs})

    # Thêm 2 bài cùng năm 2020 tạo chu trình A <-> B để test Tarjan SCC
    papers.append(
        {
            "paperId": "CYC_A",
            "title": "Cyclic Vision Attention A",
            "abstract": "We propose cyclic attention for vision transformer image tasks and achieve strong results.",
            "year": 2020,
            "conference": "CVPR",
            "citationCount": 20,
            "in_official_list": True,
        }
    )
    papers.append(
        {
            "paperId": "CYC_B",
            "title": "Cyclic Vision Attention B",
            "abstract": "We introduce cyclic representation learning for vision transformer and evaluate benchmarks.",
            "year": 2020,
            "conference": "CVPR",
            "citationCount": 18,
            "in_official_list": True,
        }
    )
    refs_list.append({"paperId": "CYC_A", "references": ["CYC_B", "P_0_2017"]})
    refs_list.append({"paperId": "CYC_B", "references": ["CYC_A", "P_0_2018"]})

    # Thêm 4 bài Survey trích dẫn nhiều cột mốc để test F2
    for t_i, (t_name, _, kws) in enumerate(topics):
        s_pid = f"SURVEY_{t_i}"
        s_refs = [pid_by_topic_year[(t_i, y)] for y in years if y <= 2022]
        papers.append(
            {
                "paperId": s_pid,
                "title": f"A Survey of {t_name}",
                "abstract": f"This survey presents a comprehensive overview and taxonomy of {kws}. We review progress and challenges.",
                "year": 2023,
                "conference": "JMLR",
                "citationCount": 40,
                "in_official_list": True,
            }
        )
        refs_list.append({"paperId": s_pid, "references": s_refs})

    papers_path = raw_dir / "papers_final.jsonl"
    refs_path = raw_dir / "references_final.jsonl"
    with open(papers_path, "w", encoding="utf-8") as f:
        for p in papers:
            f.write(json.dumps(p) + "\n")
    with open(refs_path, "w", encoding="utf-8") as f:
        for r in refs_list:
            f.write(json.dumps(r) + "\n")

    # Ground truth mẫu cho F1 và F3 (để kiểm chứng cả 3 tầng)
    pd.DataFrame(
        [
            {"src_old": "P_0_2015", "dst_new": "P_0_2017", "gold_label": 2, "annotator_1": 2, "annotator_2": 2, "notes": "core"},
            {"src_old": "P_0_2016", "dst_new": "P_0_2018", "gold_label": 2, "annotator_1": 2, "annotator_2": 2, "notes": "core"},
            {"src_old": "P_1_2017", "dst_new": "P_0_2018", "gold_label": 0, "annotator_1": 0, "annotator_2": 0, "notes": "bg"},
            {"src_old": "P_3_2015", "dst_new": "P_3_2017", "gold_label": 1, "annotator_1": 1, "annotator_2": 1, "notes": "comp"},
        ]
    ).to_csv(gt_dir / "f1_edge_audit_gold.csv", index=False)

    pd.DataFrame(
        [
            {"title": "Vision Transformer Architecture Step 2015", "norm_title": normalize_title("Vision Transformer Architecture Step 2015"), "venue": "CVPR", "paper_year": 2015, "award_year": 2025, "award_name": "ToT"},
            {"title": "Language Model Pretraining Architecture Step 2015", "norm_title": normalize_title("Language Model Pretraining Architecture Step 2015"), "venue": "ICML", "paper_year": 2015, "award_year": 2025, "award_name": "ToT"},
        ]
    ).to_csv(gt_dir / "f3_tot_awards.csv", index=False)

    pd.DataFrame(
        [
            {"title": "Vision Transformer Architecture Step 2016", "norm_title": normalize_title("Vision Transformer Architecture Step 2016"), "venue": "NeurIPS", "year": 2016, "award_type": "Best Paper"},
        ]
    ).to_csv(gt_dir / "f3_best_papers.csv", index=False)

    pd.DataFrame(
        [
            {"title": "Vision Transformer Architecture Step 2018", "norm_title": normalize_title("Vision Transformer Architecture Step 2018"), "venue": "ICLR", "year": 2018, "tier": "Oral"},
            {"title": "Graph Neural Network Architecture Step 2018", "norm_title": normalize_title("Graph Neural Network Architecture Step 2018"), "venue": "ICLR", "year": 2018, "tier": "Oral"},
            {"title": "Reinforcement Learning Policy Architecture Step 2018", "norm_title": normalize_title("Reinforcement Learning Policy Architecture Step 2018"), "venue": "ICLR", "year": 2018, "tier": "Poster"},
            {"title": "Language Model Pretraining Architecture Step 2018", "norm_title": normalize_title("Language Model Pretraining Architecture Step 2018"), "venue": "ICLR", "year": 2018, "tier": "Poster"},
        ]
    ).to_csv(gt_dir / "f3_oral_vs_poster.csv", index=False)

    cfg = {
        "seed": 42,
        "resolved_paths": {
            "raw_papers": str(papers_path),
            "raw_references": str(refs_path),
            "optional_external_papers": None,
            "processed_dir": str(proc_dir),
            "ground_truth_dir": str(gt_dir),
            "artifacts_dir": str(art_dir),
        },
        "temporal": {
            "T_train": 2021,
            "T_val": 2023,
            "T_obs": 2026,
            "f3_eval_years": [2021, 2023, 2026],
        },
        "f0": {
            "min_abstract_len": 20,
            "lsh_num_perm": 64,
            "lsh_threshold": 0.85,
            "abstract_dup_cos": 0.90,
            "title_dup_cos": 0.92,
            "embedding_backend": "tfidf_svd",
            "embedding_dim": 32,
            "include_external_nodes": False,
        },
        "f1": {
            "s1_percentile_thresh": 0.75,
            "s2_jaccard_thresh": 0.05,
            "s3_term_thresh": 0.10,
            "n_folds": 3,
            "salience_weights": [0.20, 0.65, 1.00],
            "enable_self_training": False,
        },
        "f3": {
            "authority_weights": {"in_deg": 0.20, "pagerank": 0.35, "hits": 0.35, "kcore": 0.10},
            "use_kcore": True,
            "foundation_weights": {"breadth": 0.30, "longevity": 0.30, "desc_3hop": 0.20, "credit_evidence": 0.20},
            "window_years": 5,
            "survey_prob_thresh": 0.50,
            "survey_min_out_deg": 5,
            "ml_base_year": 2021,
            "ml_target_year": 2024,
        },
        "f2": {
            "top_k_retrieval": 30,
            "min_path_len": 3,
            "max_path_len": 8,
            "length_penalty_alpha": 0.70,
            "diverse_top_k": 2,
            "diverse_node_penalty": 0.70,
            "perceptron_epochs": 5,
            "perceptron_lr": 0.05,
            "perceptron_l2": 0.01,
            "min_survey_refs": 5,
        },
        "f4": {
            "test_min_year": 2024,
            "test_min_refs": 3,
            "neg_ratio": [3, 4, 2],
            "channel1_k": 25,
            "channel2_k": 25,
            "n_anchors": 5,
            "ppr_alpha": 0.50,
            "ppr_iter": 10,
            "lambda_red": 0.20,
            "lambda_cov": 0.15,
            "top_k_recommend": 5,
        },
        "f5": {
            "rrf_top_k": 20,
            "tau_rec": 0.40,
            "max_seeds": 6,
            "ppr_alpha": 0.55,
            "ppr_iter": 15,
            "cand_top_k": 30,
            "context_top_m": 4,
            "max_bridge_nodes": 2,
            "ltr_params": {
                "max_depth": 3,
                "num_leaves": 7,
                "min_child_samples": 5,
                "reg_lambda": 5.0,
                "learning_rate": 0.05,
                "n_estimators": 40,
            },
        },
    }
    return cfg


def test_end_to_end_pipeline_f0_to_f5(tmp_path: Path) -> None:
    """Chạy kiểm thử thông suốt toàn bộ pipeline F0 -> F1 -> F3 -> F2 -> F4 -> F5."""
    cfg = _build_synthetic_workspace(tmp_path)
    proc_dir = Path(cfg["resolved_paths"]["processed_dir"])

    # 1. F0: Kiểm tra Tarjan SCC phá chu trình và cờ has_abstract / has_refs
    f0_stats = run_f0_pipeline(cfg)
    assert f0_stats["same_year_cycle_edges_removed"] >= 1
    nodes_df = pd.read_parquet(proc_dir / "nodes.parquet")
    flow_df = pd.read_parquet(proc_dir / "edges_flow.parquet")
    assert nodes_df["has_abstract"].eq(False).sum() == 3
    assert nodes_df["has_refs"].eq(False).sum() == 5
    g_flow = nx.DiGraph()
    g_flow.add_edges_from(zip(flow_df["src_idx"], flow_df["dst_idx"]))
    assert nx.is_directed_acyclic_graph(g_flow)

    # 2. F1: Kiểm tra giữ nguyên NaN khi thiếu abstract / thiếu refs & OOF
    f1_metrics = run_f1_pipeline(cfg)
    f1_edge_df = pd.read_parquet(proc_dir / "f1_edge_oof.parquet")
    assert f1_edge_df["E5_role_split"].isna().any(), "E5 phải giữ NaN cho bài title-only"
    assert f1_edge_df["E10_bib_jaccard"].isna().any(), "E10 phải giữ NaN cho bài thiếu refs"
    assert (f1_edge_df["w_salience_oof"] >= 0.0).all() and (f1_edge_df["w_salience_oof"] <= 1.0).all()
    assert f1_metrics["gold_audit"]["status"] == "evaluated"

    # 3. F3: Kiểm tra lát cắt thời gian T=2021, 2023, 2026 & Ground Truth 3 tầng + ML
    f3_report = run_f3_pipeline(cfg)
    f3_2021 = pd.read_parquet(proc_dir / "f3_scores_2021.parquet")
    f3_2026 = pd.read_parquet(proc_dir / "f3_scores_2026.parquet")
    assert f3_2021["year"].max() <= 2021, "f3_scores_2021 không được rò rỉ bài năm > 2021"
    for col in ("S_seminal", "S_seminal_cohort", "S_window"):
        assert f3_2026[col].notna().all(), f"{col} không được chứa NaN cho downstream"
    for col in ("cluster", "status", "cohort_level", "quadrant", "S_window_strict"):
        assert col in f3_2026.columns, f"Thiếu cột {col} trong f3_scores_2026"
    assert "diagnostics" in f3_report and "age_bias_rho" in f3_report["diagnostics"]
    assert f3_report["tier1_test_of_time"]["status"] == "evaluated"
    assert f3_report["tier2_best_papers"]["status"] == "evaluated"
    assert f3_report["tier3_oral_vs_poster"]["status"] == "evaluated"
    assert f3_report["ml_future_growth"]["status"] == "evaluated"

    # 4. F2: Kiểm tra xóa bài Survey khỏi đồ thị & tìm nhánh tiến hóa
    f2_res = run_f2_pipeline(cfg)
    assert f2_res["n_episodes_total"] >= 2
    for sample in f2_res["sample_lineages"]:
        masked_id = sample["masked_survey_id"]
        for path in sample["paths"]:
            assert all(node["paper_id"] != masked_id for node in path), "Bài Survey bị cấm xuất hiện trong đường đi!"

    # 5. F4: Kiểm tra gợi ý Cold-Start
    f4_metrics = run_f4_pipeline(cfg, max_queries_eval=20)
    assert f4_metrics["n_test_queries"] >= 1
    assert 0.0 <= f4_metrics["recall_10"] <= 1.0

    # 6. F5: Kiểm tra Graph-RAG, bảo vệ nút title-only & hậu kiểm ALCE
    f5_metrics = run_f5_pipeline(cfg)
    assert f5_metrics["n_test_qa"] >= 1
    assert f5_metrics["mean_hallucination_rate"] == 0.0

    # Kiểm tra riêng trường hợp nút cầu nối là title-only
    no_abs_idx = int(nodes_df.loc[~nodes_df["has_abstract"], "node_idx"].iloc[0])
    ctx = build_connected_context(
        ranked_cand_ids=[no_abs_idx] + nodes_df.loc[nodes_df["has_abstract"], "node_idx"].head(4).tolist(),
        nodes_df=nodes_df,
        full_dag=g_flow,
        edge_salience_map={(int(u), int(v)): float(w) for u, v, w in zip(f1_edge_df["src_idx"], f1_edge_df["dst_idx"], f1_edge_df["w_salience_oof"])},
        context_top_m=3,
        max_bridge_nodes=2,
    )
    assert no_abs_idx not in ctx["abstract_context_ids"], "Nút title-only không được lọt vào abstract_context_ids!"

    # Kiểm tra hàm ALCE & Wilcoxon
    alce_check = verify_alce_citations("Dựa trên [P_0_2015] và [FAKE_999].", ["P_0_2015"], ["P_0_2015"])
    assert alce_check["hallucinated_ids"] == ["FAKE_999"]
    w_res = wilcoxon_comparison([0.8, 0.7, 0.9, 0.85, 0.75, 0.88], [0.5, 0.5, 0.6, 0.55, 0.5, 0.6])
    assert w_res["significant_005"] is True


def test_f3_bounded_query_groups_exceeding_10000() -> None:
    """Đảm bảo _build_bounded_query_groups chia nhỏ nhóm > 10,000 dòng thành <= max_query_size."""
    n_rows = 29512
    rng = np.random.default_rng(42)
    df_syn = pd.DataFrame(
        {
            "year": np.where(np.arange(n_rows) < 15000, 2020, rng.integers(2015, 2021, size=n_rows)),
            "cluster": np.where(np.arange(n_rows) < 15000, 0, rng.integers(0, 12, size=n_rows)),
        }
    )
    order, groups = _build_bounded_query_groups(df_syn, max_query_size=2000, seed=42)
    assert len(order) == n_rows
    assert sum(groups) == n_rows
    assert max(groups) <= 2000 < 10000
    assert min(groups) >= 2
