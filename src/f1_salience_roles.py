"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Người phân loại vai trò & đo độ mạnh liên kết" (Giai đoạn F1 - Trụ cột giữa F0 và F2/F3/F4/F5).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Khi một bài báo mới (B) trích dẫn một bài báo cũ (A), không phải trích dẫn
    nào cũng quan trọng như nhau:
    - Có khi B chỉ nhắc qua tên A cho có lệ ở phần mở đầu -> gọi là **Background (0)**.
    - Có khi B đem A ra so sánh điểm số -> gọi là **Compares (1)**.
    - Có khi B trực tiếp cải tiến hoặc xây tiếp từ ý tưởng lõi của A -> gọi là
      **Core_Extends (2)** (liên kết mạnh!).

    File này huấn luyện mô hình Machine Learning (LightGBM) để tự động chấm:
    1. **F1-A (Vai trò bài báo):** Bài báo nào là bài tổng quan (Survey) và thuộc
       những lĩnh vực nào (CV, NLP, RL, Graph, Theory, Multimodal).
    2. **F1-B (Độ mạnh cạnh trích dẫn `w_salience`):** Chấm điểm từ 0 đến 1 xem
       mũi tên A -> B có phải là kế thừa thực sự không.

    ĐẶC BIỆT QUAN TRỌNG:
    - Nếu bài báo thiếu tóm tắt hoặc thiếu danh sách tham khảo, ta KHÔNG điền số 0
      bừa bãi (vì máy sẽ hiểu nhầm là không có liên kết), mà giữ nguyên ô trống
      (`NaN`) để LightGBM tự biết đường xử lý riêng.
    - Ta dùng kỹ thuật **5-Fold Out-of-Fold (OOF)** chia theo nhóm bài cũ `src_old`:
      nghĩa là chia bài thành 5 phần, lấy 4 phần dạy máy rồi mới chấm cho phần thứ 5,
      giúp mô hình không bị "học vẹt" trước khi giao dữ liệu cho F2, F3, F4, F5.

ĐẦU VÀO (Input):
    - `data/processed/nodes.parquet`, `edges_flow.parquet`, `embeddings_specter128.npy` (từ F0).
    - (Tùy chọn) `data/ground_truth/f1_edge_audit_gold.csv`: tập cạnh gán nhãn tay để kiểm định.

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Tạo 3 tín hiệu đối chiếu chéo (Triangulation: `s1` xếp hạng độ giống trong ref list,
       `s2` độ chung tài liệu tham khảo Bib-Coupling, `s3` tỷ lệ dùng lại thuật ngữ) để tạo
       nhãn Silver ban đầu và danh sách cạnh mạnh `E_strong`.
    2. Tính 12 đặc trưng bài báo (`N1..N12`), huấn luyện LightGBM 5-Fold OOF cho `P_survey`
       và nhãn đa lĩnh vực.
    3. Tính 15 đặc trưng cạnh (`E1..E15`, giữ nguyên `NaN` khi thiếu dữ liệu), đưa kèm kết quả
       OOF của bước 2 vào, huấn luyện LightGBM đa lớp bằng `GroupKFold(src_old)`.
    4. Chạy kiểm định trên tập Gold Audit (cả bản đủ đặc trưng và bản che đặc trưng trùng
       công thức tạo nhãn — Non-Overlapping Test) để chứng minh không bị học vẹt.

ĐẦU RA (Output) - Lưu tại `data/processed/`:
    - `f1_node_oof.parquet`: chứa `P_survey_oof`, `role_oof`, và điểm từng lĩnh vực.
    - `f1_edge_oof.parquet`: chứa `w_salience_oof`, `is_strong_edge`, `silver_label`, `s1, s2, s3`.
    - `artifacts/f1_metrics.json`: báo cáo độ chính xác OOF và Gold Audit.

CÁCH CHẠY NHANH:
    python src/f1_salience_roles.py --config configs/config.yaml
================================================================================
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, f1_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

from src.utils.config_loader import ensure_dirs, load_config, set_seed, setup_logging
from src.utils.eval_utils import cohens_kappa_score
from src.utils.text_utils import (
    extract_keyphrases,
    infer_domain_tags,
    is_survey_title_regex,
    jaccard_set,
    safe_cosine,
    split_abstract_roles,
    tokenize_simple,
)

LOGGER = setup_logging()

DOMAIN_COLS = ["CV", "NLP", "RL", "Graph", "Theory", "Multimodal"]


def _safe_binary_lgb_oof(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_all: np.ndarray,
    train_mask: np.ndarray,
    n_folds: int = 5,
    seed: int = 42,
) -> np.ndarray:
    """Huấn luyện LightGBM nhị phân 5-Fold OOF cho Train và dự đoán cho phần còn lại."""
    n_total = len(x_all)
    preds = np.zeros(n_total, dtype=np.float32)
    pos_count = int(y_train.sum())
    neg_count = int(len(y_train) - pos_count)
    if len(y_train) < 10 or pos_count < 2 or neg_count < 2:
        const_prob = float(y_train.mean()) if len(y_train) else 0.0
        preds[:] = const_prob
        return preds

    k = min(n_folds, pos_count, neg_count)
    skf = StratifiedKFold(n_splits=max(2, k), shuffle=True, random_state=seed)
    train_indices = np.where(train_mask)[0]
    models: List[lgb.LGBMClassifier] = []

    for tr_i, va_i in skf.split(x_train, y_train):
        clf = lgb.LGBMClassifier(
            n_estimators=80,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(x_train[tr_i], y_train[tr_i])
        preds[train_indices[va_i]] = clf.predict_proba(x_train[va_i])[:, 1].astype(np.float32)
        models.append(clf)

    non_train_mask = ~train_mask
    if non_train_mask.any() and models:
        prob_sum = np.zeros(int(non_train_mask.sum()), dtype=np.float64)
        for clf in models:
            prob_sum += clf.predict_proba(x_all[non_train_mask])[:, 1]
        preds[non_train_mask] = (prob_sum / len(models)).astype(np.float32)
    return preds


def build_node_features_f1a(
    nodes_df: pd.DataFrame,
    edges_flow_df: pd.DataFrame,
    embs: np.ndarray,
    t_train: int,
) -> Tuple[pd.DataFrame, np.ndarray, List[str]]:
    """Trích xuất 12 đặc trưng Node (N1..N12) để phân loại Survey & Domain."""
    n = len(nodes_df)
    # Chỉ dùng cạnh <= T_train để thống kê bậc vào/ra chống leakage nếu tính trên lịch sử
    edges_hist = edges_flow_df[
        edges_flow_df["src_idx"].isin(set(nodes_df.loc[nodes_df["year"] <= t_train, "node_idx"]))
        & edges_flow_df["dst_idx"].isin(set(nodes_df.loc[nodes_df["year"] <= t_train, "node_idx"]))
    ]
    in_deg_all = np.bincount(edges_flow_df["dst_idx"].to_numpy(dtype=np.int64), minlength=n)
    out_deg_all = np.bincount(edges_flow_df["src_idx"].to_numpy(dtype=np.int64), minlength=n)
    in_deg_hist = np.bincount(edges_hist["dst_idx"].to_numpy(dtype=np.int64), minlength=n)

    # Tính độ đa dạng lĩnh vực của các bài báo được bài này trích dẫn (N7)
    ref_list_map: Dict[int, List[int]] = defaultdict(list)
    for u_old, v_new in zip(edges_flow_df["src_idx"], edges_flow_df["dst_idx"]):
        ref_list_map[int(v_new)].append(int(u_old))

    domain_rows = [
        infer_domain_tags(f"{t} {a}") for t, a in zip(nodes_df["title"], nodes_df["abstract"])
    ]
    domain_df = pd.DataFrame(domain_rows)

    rows = []
    for idx in range(n):
        title = str(nodes_df.at[idx, "title"] or "")
        abstract = str(nodes_df.at[idx, "abstract"] or "")
        has_abs = bool(nodes_df.at[idx, "has_abstract"])
        has_refs = bool(nodes_df.at[idx, "has_refs"])
        refs = ref_list_map.get(idx, [])
        ref_cos_mean = (
            float(np.mean([np.dot(embs[idx], embs[r]) for r in refs])) if refs else np.nan
        )
        ref_domain_div = (
            int((domain_df.iloc[refs].sum(axis=0) > 0).sum()) if refs else 0
        )
        abs_len = len(abstract.split()) if has_abs else np.nan
        title_len = len(title.split())
        survey_cue = int(is_survey_title_regex(title))
        low_abs = abstract.lower()
        abs_survey_cue = int(
            has_abs and any(k in low_abs for k in ("this survey", "we review", "overview of", "taxonomy of"))
        )
        rows.append(
            {
                "N1_out_deg_refs": float(len(refs)) if has_refs else np.nan,
                "N2_in_deg_hist": float(in_deg_hist[idx]),
                "N3_in_deg_log": float(np.log1p(in_deg_all[idx])),
                "N4_out_child_log": float(np.log1p(out_deg_all[idx])),
                "N5_title_len": float(title_len),
                "N6_abs_len": float(abs_len) if not np.isnan(abs_len) else np.nan,
                "N7_ref_domain_div": float(ref_domain_div),
                "N8_ref_cos_mean": ref_cos_mean,
                "N9_title_survey_cue": float(survey_cue),
                "N10_abs_survey_cue": float(abs_survey_cue),
                "N11_has_abstract": float(int(has_abs)),
                "N12_year_norm": float(nodes_df.at[idx, "year"] - 2010) / 16.0,
            }
        )

    feat_df = pd.DataFrame(rows)
    return feat_df, feat_df.to_numpy(dtype=np.float32), list(feat_df.columns)


def train_f1a_node_models(
    nodes_df: pd.DataFrame,
    edges_flow_df: pd.DataFrame,
    embs: np.ndarray,
    t_train: int,
    n_folds: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Chạy F1-A tạo `P_survey_oof`, `role_oof` và xác suất đa nhãn lĩnh vực."""
    _, x_all, _ = build_node_features_f1a(nodes_df, edges_flow_df, embs, t_train=t_train)
    train_mask = (nodes_df["year"] <= t_train).to_numpy()
    if train_mask.sum() < 10:
        train_mask = np.ones(len(nodes_df), dtype=bool)

    y_survey = np.array(
        [
            int(
                is_survey_title_regex(t)
                or any(k in (a or "").lower() for k in ("this survey", "we review", "systematic review"))
            )
            for t, a in zip(nodes_df["title"], nodes_df["abstract"])
        ],
        dtype=np.int32,
    )
    p_survey_oof = _safe_binary_lgb_oof(x_all[train_mask], y_survey[train_mask], x_all, train_mask, n_folds, seed)

    out_df = pd.DataFrame(
        {
            "node_idx": nodes_df["node_idx"].to_numpy(dtype=np.int64),
            "paper_id": nodes_df["paper_id"].astype(str),
            "P_survey_oof": p_survey_oof,
            "role_oof": np.where(p_survey_oof >= 0.5, "Survey", "Research"),
        }
    )

    domain_targets = pd.DataFrame(
        [infer_domain_tags(f"{t} {a}") for t, a in zip(nodes_df["title"], nodes_df["abstract"])]
    )
    for col in DOMAIN_COLS:
        y_dom = domain_targets[col].to_numpy(dtype=np.int32)
        out_df[f"domain_{col}_oof"] = _safe_binary_lgb_oof(
            x_all[train_mask], y_dom[train_mask], x_all, train_mask, n_folds, seed
        )

    out_df["domain_tags_oof"] = [
        "|".join([c for c in DOMAIN_COLS if out_df.at[i, f"domain_{c}_oof"] >= 0.5]) or "General"
        for i in range(len(out_df))
    ]
    return out_df


def compute_edge_features_and_triangulation(
    nodes_df: pd.DataFrame,
    edges_flow_df: pd.DataFrame,
    embs: np.ndarray,
    f1_node_df: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """
    Tính 3 tín hiệu Triangulation (`s1, s2, s3`) + 15 đặc trưng cạnh (`E1..E15`).
    QUY TẮC SỐNG CÒN: Giữ nguyên `np.nan` cho `E5` khi thiếu abstract và `E10, E11`
    khi thiếu danh sách tham khảo. Tuyệt đối không fill 0.
    """
    f1_cfg = cfg["f1"]
    s1_thresh = float(f1_cfg.get("s1_percentile_thresh", 0.75))
    s2_thresh = float(f1_cfg.get("s2_jaccard_thresh", 0.05))
    s3_thresh = float(f1_cfg.get("s3_term_thresh", 0.10))

    n = len(nodes_df)
    years = nodes_df["year"].to_numpy(dtype=np.int32)
    has_abs = nodes_df["has_abstract"].to_numpy(dtype=bool)
    has_refs = nodes_df["has_refs"].to_numpy(dtype=bool)
    venues = nodes_df["venue"].astype(str).tolist()
    p_survey = f1_node_df["P_survey_oof"].to_numpy(dtype=np.float32)

    # Chuẩn bị role-split và keyphrases cho từng bài báo
    role_texts: List[Optional[Dict[str, str]]] = [
        split_abstract_roles(a) if ha else None
        for a, ha in zip(nodes_df["abstract"], has_abs)
    ]
    keyphrases: List[set[str]] = [
        set(extract_keyphrases(f"{t} {a}" if ha else t, top_n=12))
        for t, a, ha in zip(nodes_df["title"], nodes_df["abstract"], has_abs)
    ]

    # Bản đồ tập tham khảo của từng bài báo để tính Bib-Coupling & 2-hop support
    refs_of: List[set[int]] = [set() for _ in range(n)]
    children_of: List[set[int]] = [set() for _ in range(n)]
    for u_old, v_new in zip(edges_flow_df["src_idx"], edges_flow_df["dst_idx"]):
        u_i, v_i = int(u_old), int(v_new)
        refs_of[v_i].add(u_i)
        children_of[u_i].add(v_i)

    # Tính trước phân vị Cosine trong danh sách tham khảo của mỗi bài v_new (tín hiệu s1)
    cos_values = np.sum(
        embs[edges_flow_df["src_idx"].to_numpy(dtype=np.int64)]
        * embs[edges_flow_df["dst_idx"].to_numpy(dtype=np.int64)],
        axis=1,
    )
    edge_groups: Dict[int, List[int]] = defaultdict(list)
    for e_i, v_new in enumerate(edges_flow_df["dst_idx"]):
        edge_groups[int(v_new)].append(e_i)

    s1_pct = np.zeros(len(edges_flow_df), dtype=np.float32)
    for v_new, idxs in edge_groups.items():
        if len(idxs) == 1:
            s1_pct[idxs[0]] = 1.0
        else:
            vals = cos_values[idxs]
            ranks = np.argsort(np.argsort(vals))
            s1_pct[idxs] = ranks / max(1, len(idxs) - 1)

    in_deg = np.array([len(children_of[i]) for i in range(n)], dtype=np.float32)
    out_deg = np.array([len(refs_of[i]) for i in range(n)], dtype=np.float32)

    dom_mat = f1_node_df[[f"domain_{c}_oof" for c in DOMAIN_COLS]].to_numpy(dtype=np.float32)

    records = []
    for e_i, (u_old, v_new) in enumerate(zip(edges_flow_df["src_idx"], edges_flow_df["dst_idx"])):
        u = int(u_old)
        v = int(v_new)
        cos_uv = float(cos_values[e_i])
        dt = float(years[v] - years[u])

        # s1: Phân vị cosine trong ref list của v (luôn có nhờ title fallback)
        sig1 = int(s1_pct[e_i] >= s1_thresh)

        # s2: Bib-Coupling Jaccard (chỉ khả dụng khi cả u và v có danh sách tham khảo)
        if has_refs[u] and has_refs[v] and len(refs_of[u]) > 0 and len(refs_of[v]) > 0:
            bib_jacc = jaccard_set(refs_of[u], refs_of[v])
            bib_shared = float(len(refs_of[u] & refs_of[v]))
            sig2 = int(bib_jacc >= s2_thresh)
            s2_avail = 1
        else:
            bib_jacc = np.nan
            bib_shared = np.nan
            sig2 = 0
            s2_avail = 0

        # s3: Term Adoption (ưu tiên khi có abstract, fallback nhẹ trên title keyphrases)
        term_ov = jaccard_set(keyphrases[u], keyphrases[v])
        sig3 = int(term_ov >= s3_thresh)

        # E5: Role-Split similarity (chỉ tính khi CẢ HAI có abstract)
        if has_abs[u] and has_abs[v] and role_texts[u] is not None and role_texts[v] is not None:
            e5_role_split = jaccard_set(
                tokenize_simple(role_texts[u]["method"]),
                tokenize_simple(role_texts[v]["problem"] + " " + role_texts[v]["method"]),
            )
        else:
            e5_role_split = np.nan

        # E13: 2-hop support (số bài trung gian z sao cho u -> z -> v)
        hop2_support = float(len(children_of[u] & refs_of[v]))
        # E14: Độ tương đồng phân bố lĩnh vực từ F1-A OOF
        dom_sim = safe_cosine(dom_mat[u], dom_mat[v])

        n_avail = 2 + s2_avail  # s1 và s3 luôn khả dụng, s2 khả dụng khi có refs
        n_pos = sig1 + sig2 + sig3
        if n_avail >= 2 and n_pos >= 2:
            silver = 2  # Core_Extends
        elif n_pos >= 1:
            silver = 1  # Compares
        else:
            silver = 0  # Background

        records.append(
            {
                "src_idx": u,
                "dst_idx": v,
                "src_old": str(edges_flow_df.at[e_i, "src_old"]),
                "dst_new": str(edges_flow_df.at[e_i, "dst_new"]),
                "s1": sig1,
                "s2": sig2 if s2_avail else -1,
                "s3": sig3,
                "silver_label": silver,
                "E1_cosine": cos_uv,
                "E2_s1_ref_pct": float(s1_pct[e_i]),
                "E3_delta_year": dt,
                "E4_same_venue": float(int(venues[u] == venues[v])),
                "E5_role_split": float(e5_role_split) if not np.isnan(e5_role_split) else np.nan,
                "E6_term_overlap": float(term_ov),
                "E7_old_in_deg_log": float(np.log1p(in_deg[u])),
                "E8_new_out_deg_log": float(np.log1p(out_deg[v])),
                "E9_old_p_survey": float(p_survey[u]),
                "E10_bib_jaccard": float(bib_jacc) if not np.isnan(bib_jacc) else np.nan,
                "E11_bib_shared": float(bib_shared) if not np.isnan(bib_shared) else np.nan,
                "E12_new_p_survey": float(p_survey[v]),
                "E13_hop2_support": hop2_support,
                "E14_domain_sim": float(dom_sim),
                "E15_n_avail_signals": float(n_avail),
            }
        )

    return pd.DataFrame(records)


EDGE_FEATURE_COLS = [
    "E1_cosine", "E2_s1_ref_pct", "E3_delta_year", "E4_same_venue", "E5_role_split",
    "E6_term_overlap", "E7_old_in_deg_log", "E8_new_out_deg_log", "E9_old_p_survey",
    "E10_bib_jaccard", "E11_bib_shared", "E12_new_p_survey", "E13_hop2_support",
    "E14_domain_sim", "E15_n_avail_signals",
]
NON_OVERLAP_MASK_COLS = ["E2_s1_ref_pct", "E6_term_overlap", "E10_bib_jaccard"]


def _fit_predict_edge_lgb(
    edge_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    feature_cols: List[str],
    t_train: int,
    n_folds: int,
    salience_weights: Tuple[float, float, float],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, List[Any]]:
    """Huấn luyện LightGBM đa lớp bằng GroupKFold(src_old) để lấy xác suất OOF."""
    year_map = dict(zip(nodes_df["node_idx"], nodes_df["year"]))
    dst_years = edge_df["dst_idx"].map(year_map).to_numpy(dtype=np.int32)
    train_mask = dst_years <= t_train
    if int(train_mask.sum()) < 20:
        train_mask = np.ones(len(edge_df), dtype=bool)

    x_all = edge_df[feature_cols].to_numpy(dtype=np.float32)
    y_all = edge_df["silver_label"].to_numpy(dtype=np.int32)
    groups_train = edge_df.loc[train_mask, "src_idx"].to_numpy(dtype=np.int64)

    n_total = len(edge_df)
    probs = np.zeros((n_total, 3), dtype=np.float32)
    models: List[Any] = []

    unique_groups = np.unique(groups_train)
    unique_classes = np.unique(y_all[train_mask])
    if len(unique_classes) < 2 or len(unique_groups) < 2:
        for c in range(3):
            probs[:, c] = float((y_all == c).mean())
        w = probs[:, 0] * salience_weights[0] + probs[:, 1] * salience_weights[1] + probs[:, 2] * salience_weights[2]
        return probs, w.astype(np.float32), models

    k = min(n_folds, len(unique_groups))
    gkf = GroupKFold(n_splits=max(2, k))
    train_indices = np.where(train_mask)[0]

    for tr_i, va_i in gkf.split(x_all[train_mask], y_all[train_mask], groups_train):
        tr_y = y_all[train_indices[tr_i]]
        if len(np.unique(tr_y)) < 2:
            continue
        clf = lgb.LGBMClassifier(
            objective="multiclass",
            num_class=3,
            n_estimators=100,
            learning_rate=0.05,
            num_leaves=15,
            min_child_samples=5,
            random_state=seed,
            verbose=-1,
        )
        clf.fit(x_all[train_indices[tr_i]], tr_y)
        fold_prob = clf.predict_proba(x_all[train_indices[va_i]])
        # Đảm bảo đủ 3 cột xác suất ngay cả khi fold thiếu lớp
        aligned = np.zeros((len(va_i), 3), dtype=np.float32)
        for col_i, cls_id in enumerate(clf.classes_):
            aligned[:, int(cls_id)] = fold_prob[:, col_i]
        probs[train_indices[va_i]] = aligned
        models.append(clf)

    non_train = ~train_mask
    if non_train.any() and models:
        acc = np.zeros((int(non_train.sum()), 3), dtype=np.float64)
        for clf in models:
            fp = clf.predict_proba(x_all[non_train])
            for col_i, cls_id in enumerate(clf.classes_):
                acc[:, int(cls_id)] += fp[:, col_i]
        probs[non_train] = (acc / len(models)).astype(np.float32)
    elif non_train.any():
        for c in range(3):
            probs[non_train, c] = float((y_all[train_mask] == c).mean())

    w_salience = (
        probs[:, 0] * salience_weights[0]
        + probs[:, 1] * salience_weights[1]
        + probs[:, 2] * salience_weights[2]
    ).astype(np.float32)
    return probs, w_salience, models


def evaluate_gold_audit(
    edge_df: pd.DataFrame,
    nodes_df: pd.DataFrame,
    gold_csv_path: str | Path,
    t_train: int,
    n_folds: int,
    salience_weights: Tuple[float, float, float],
    seed: int,
) -> Dict[str, Any]:
    """
    Chạy kiểm định trên tập Gold Audit (nhãn tay) và chạy Non-Overlapping Feature Test
    (che E2, E6, E10) để chứng minh không học vẹt công thức tạo Silver Label.
    """
    if not gold_csv_path or not Path(gold_csv_path).exists():
        return {"status": "missing_file"}
    gold_df = pd.read_csv(gold_csv_path)
    if len(gold_df) == 0:
        return {"status": "empty_template"}

    merged = edge_df.merge(
        gold_df,
        on=["src_old", "dst_new"],
        how="inner",
    )
    if len(merged) == 0:
        return {"status": "no_matching_edges"}

    y_gold = merged["gold_label"].to_numpy(dtype=np.int32)
    full_pred = edge_df[["prob_bg", "prob_comp", "prob_core"]].to_numpy().argmax(axis=1)
    merged_idx = edge_df.merge(gold_df[["src_old", "dst_new"]], on=["src_old", "dst_new"]).index
    y_pred_full = edge_df.loc[merged_idx, ["prob_bg", "prob_comp", "prob_core"]].to_numpy().argmax(axis=1)

    # Non-Overlapping Feature Test
    non_overlap_cols = [c for c in EDGE_FEATURE_COLS if c not in NON_OVERLAP_MASK_COLS]
    probs_no, _, _ = _fit_predict_edge_lgb(
        edge_df, nodes_df, non_overlap_cols, t_train, n_folds, salience_weights, seed
    )
    edge_no_df = edge_df[["src_old", "dst_new"]].copy()
    edge_no_df["pred_no"] = probs_no.argmax(axis=1)
    merged_no = edge_no_df.merge(gold_df, on=["src_old", "dst_new"], how="inner")

    res: Dict[str, Any] = {
        "status": "evaluated",
        "n_gold_edges": int(len(merged)),
        "full_macro_f1": float(f1_score(y_gold, y_pred_full, average="macro")),
        "non_overlap_macro_f1": float(
            f1_score(merged_no["gold_label"].to_numpy(dtype=np.int32), merged_no["pred_no"].to_numpy(dtype=np.int32), average="macro")
        ),
    }
    if {"annotator_1", "annotator_2"}.issubset(gold_df.columns):
        valid_ann = gold_df.dropna(subset=["annotator_1", "annotator_2"])
        if len(valid_ann) > 0:
            res["inter_annotator_kappa"] = cohens_kappa_score(
                valid_ann["annotator_1"].astype(int).tolist(),
                valid_ann["annotator_2"].astype(int).tolist(),
            )
    return res


def run_f1_pipeline(cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Chạy toàn bộ giai đoạn F1 (Node Roles F1-A + Edge Salience F1-B) với 5-Fold OOF."""
    ensure_dirs(cfg)
    set_seed(int(cfg.get("seed", 42)))

    rpaths = cfg["resolved_paths"]
    processed_dir = Path(rpaths["processed_dir"])
    artifacts_dir = Path(rpaths["artifacts_dir"])
    gt_dir = Path(rpaths["ground_truth_dir"])

    nodes_df = pd.read_parquet(processed_dir / "nodes.parquet")
    edges_flow_df = pd.read_parquet(processed_dir / "edges_flow.parquet")
    embs = np.load(processed_dir / "embeddings_specter128.npy")

    t_train = int(cfg["temporal"]["T_train"])
    t_val = int(cfg["temporal"]["T_val"])
    n_folds = int(cfg["f1"].get("n_folds", 5))
    sw_list = cfg["f1"].get("salience_weights", [0.20, 0.65, 1.00])
    salience_weights = (float(sw_list[0]), float(sw_list[1]), float(sw_list[2]))
    seed = int(cfg.get("seed", 42))

    # 1. F1-A
    f1_node_df = train_f1a_node_models(nodes_df, edges_flow_df, embs, t_train=t_train, n_folds=n_folds, seed=seed)

    # 2. F1-B Features & Triangulation
    edge_df = compute_edge_features_and_triangulation(nodes_df, edges_flow_df, embs, f1_node_df, cfg)

    probs, w_salience, _ = _fit_predict_edge_lgb(
        edge_df, nodes_df, EDGE_FEATURE_COLS, t_train, n_folds, salience_weights, seed
    )
    edge_df["prob_bg"] = probs[:, 0]
    edge_df["prob_comp"] = probs[:, 1]
    edge_df["prob_core"] = probs[:, 2]
    edge_df["w_salience_oof"] = w_salience
    edge_df["pred_label_oof"] = probs.argmax(axis=1).astype(np.int32)
    edge_df["is_strong_edge"] = (edge_df["pred_label_oof"] == 2) | (edge_df["silver_label"] == 2)

    # Kiểm tra Brier score trên tập Val (T_train < year <= T_val)
    year_map = dict(zip(nodes_df["node_idx"], nodes_df["year"]))
    dst_years = edge_df["dst_idx"].map(year_map).to_numpy(dtype=np.int32)
    val_mask = (dst_years > t_train) & (dst_years <= t_val)
    val_brier = None
    if val_mask.any():
        y_core_val = (edge_df.loc[val_mask, "silver_label"] == 2).astype(int).to_numpy()
        val_brier = float(brier_score_loss(y_core_val, edge_df.loc[val_mask, "prob_core"].to_numpy()))

    audit_res = evaluate_gold_audit(
        edge_df=edge_df,
        nodes_df=nodes_df,
        gold_csv_path=gt_dir / "f1_edge_audit_gold.csv",
        t_train=t_train,
        n_folds=n_folds,
        salience_weights=salience_weights,
        seed=seed,
    )

    f1_node_df.to_parquet(processed_dir / "f1_node_oof.parquet", index=False)
    edge_df.to_parquet(processed_dir / "f1_edge_oof.parquet", index=False)

    metrics = {
        "n_nodes": int(len(f1_node_df)),
        "n_surveys_pred": int((f1_node_df["role_oof"] == "Survey").sum()),
        "n_edges": int(len(edge_df)),
        "n_strong_edges": int(edge_df["is_strong_edge"].sum()),
        "strong_edge_ratio": float(edge_df["is_strong_edge"].mean()) if len(edge_df) else 0.0,
        "oof_silver_macro_f1": float(
            f1_score(edge_df["silver_label"], edge_df["pred_label_oof"], average="macro")
        ) if len(edge_df) else 0.0,
        "val_core_brier_score": val_brier,
        "gold_audit": audit_res,
    }
    with open(artifacts_dir / "f1_metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    LOGGER.info("F1 hoàn tất: %s", metrics)
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="F1: Phân loại vai trò node và trọng số cạnh 5-Fold OOF")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn tới file config.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_f1_pipeline(cfg)


if __name__ == "__main__":
    main()
