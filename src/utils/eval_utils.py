"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Ban giám khảo chấm điểm & kiểm định thống kê" dùng chung cho F1, F2, F3, F4, F5.

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Sau khi các mô-đun dự đoán xong, ta cần biết mô hình của mình giỏi đến mức
    nào và có thực sự tốt hơn cách làm đơn giản hay không (chứ không phải ăn may).
    File này chứa các thước đo chuẩn khoa học:
    1. Recall@K, MRR, NDCG@K, Mean Percentile: đo xem các bài báo quan trọng/cần
       trích dẫn có nằm ở top đầu danh sách gợi ý hay không.
    2. Cohen's Kappa: đo mức độ đồng thuận giữa 2 người khi tự tay chấm nhãn dữ liệu.
    3. ROC-AUC & Mann-Whitney U test: kiểm tra xem điểm số F3 có thực sự phân biệt
       được bài xuất sắc (Oral/Highlight) với bài thường (Poster) hay không.
    4. Wilcoxon Signed-Rank test: kiểm định thống kê bắt buộc để chứng minh mô hình
       chính thắng mô hình nền (Baseline) một cách chắc chắn (`p < 0.05`).
    5. Bộ hậu kiểm ALCE Citation F1: quét toàn bộ câu trả lời của AI (F5) bằng
       Regex để bắt lỗi nếu AI "bịa" ra mã bài báo không hề có thật.

ĐẦU VÀO (Input):
    - Danh sách dự đoán, đáp án chuẩn (Ground Truth), điểm số mô hình vs baseline.

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Đối chiếu danh sách dự đoán với tập đáp án chuẩn.
    2. Tính các chỉ số xếp hạng và chạy kiểm định phi tham số của SciPy.

ĐẦU RA (Output):
    - Từ điển/con số đánh giá chất lượng và giá trị p-value.
================================================================================
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, Iterable, List, Sequence, Set, Tuple

import numpy as np
from scipy.stats import mannwhitneyu, wilcoxon
from sklearn.metrics import cohen_kappa_score, roc_auc_score

_CITATION_TAG_RE = re.compile(r"\[([A-Za-z0-9_:\-]+)\]")


def recall_at_k(ranked_ids: Sequence[Any], gold_ids: Iterable[Any], k: int) -> float:
    """Tỷ lệ bài chuẩn (gold) lọt vào Top-K kết quả."""
    gold = set(gold_ids)
    if not gold:
        return 0.0
    top = set(ranked_ids[:k])
    return float(len(top & gold)) / float(len(gold))


def mrr_score(ranked_ids: Sequence[Any], gold_ids: Iterable[Any]) -> float:
    """Mean Reciprocal Rank cho một truy vấn: 1 / vị_trí_đầu_tiên_trúng."""
    gold = set(gold_ids)
    for idx, pid in enumerate(ranked_ids, start=1):
        if pid in gold:
            return 1.0 / float(idx)
    return 0.0


def ndcg_at_k(ranked_ids: Sequence[Any], relevance_map: Dict[Any, float], k: int) -> float:
    """Tính Normalized Discounted Cumulative Gain tại mốc K."""
    if k <= 0 or not relevance_map:
        return 0.0
    dcg = 0.0
    for idx, item in enumerate(ranked_ids[:k], start=1):
        rel = float(relevance_map.get(item, 0.0))
        if rel > 0:
            dcg += (2.0**rel - 1.0) / math.log2(idx + 1.0)
    ideal_rels = sorted(relevance_map.values(), reverse=True)[:k]
    idcg = sum((2.0**float(r) - 1.0) / math.log2(idx + 1.0) for idx, r in enumerate(ideal_rels, start=1) if r > 0)
    return dcg / idcg if idcg > 0 else 0.0


def mean_percentile_rank(all_scores: np.ndarray, target_mask: np.ndarray) -> float:
    """Tính phân vị trung bình (0..100) của nhóm bài mục tiêu so với toàn tập."""
    if len(all_scores) == 0 or int(target_mask.sum()) == 0:
        return 0.0
    ranks = np.argsort(np.argsort(all_scores))
    pct = 100.0 * ranks / max(1, len(all_scores) - 1)
    return float(pct[target_mask].mean())


def cohens_kappa_score(y1: Sequence[int], y2: Sequence[int]) -> float:
    """Đo độ đồng thuận giữa hai người gán nhãn độc lập."""
    if len(y1) == 0:
        return 0.0
    return float(cohen_kappa_score(y1, y2))


def evaluate_roc_and_mannwhitney(y_true: Sequence[int], scores: Sequence[float]) -> Dict[str, float]:
    """Đo ROC-AUC và kiểm định Mann-Whitney U (một phía: nhóm 1 cao hơn nhóm 0)."""
    yt = np.asarray(y_true, dtype=np.int32)
    sc = np.asarray(scores, dtype=np.float64)
    pos = sc[yt == 1]
    neg = sc[yt == 0]
    if len(pos) == 0 or len(neg) == 0:
        return {"roc_auc": float("nan"), "p_value": float("nan"), "u_stat": float("nan")}
    auc = float(roc_auc_score(yt, sc))
    u_stat, p_val = mannwhitneyu(pos, neg, alternative="greater")
    return {"roc_auc": auc, "p_value": float(p_val), "u_stat": float(u_stat)}


def wilcoxon_comparison(scores_model: Sequence[float], scores_baseline: Sequence[float]) -> Dict[str, Any]:
    """
    Kiểm định Wilcoxon Signed-Rank Test giữa mô hình chính và baseline.
    Dùng cho báo cáo bắt buộc kiểm định ý nghĩa thống kê (p < 0.05).
    """
    a = np.asarray(scores_model, dtype=np.float64)
    b = np.asarray(scores_baseline, dtype=np.float64)
    diff = a - b
    if len(diff) == 0 or np.allclose(diff, 0.0):
        return {"stat": 0.0, "p_value": 1.0, "significant_005": False, "mean_diff": 0.0}
    stat, p_val = wilcoxon(a, b, alternative="greater", zero_method="wilcox")
    return {
        "stat": float(stat),
        "p_value": float(p_val),
        "significant_005": bool(p_val < 0.05),
        "significant_001": bool(p_val < 0.01),
        "mean_diff": float(diff.mean()),
    }


def extract_citation_ids(answer_text: str) -> List[str]:
    """Trích xuất toàn bộ mã `[Paper_ID]` xuất hiện trong câu trả lời LLM."""
    return _CITATION_TAG_RE.findall(answer_text or "")


def verify_alce_citations(
    answer_text: str,
    allowed_context_ids: Iterable[str],
    gold_paper_ids: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """
    Hậu kiểm 100% mã trích dẫn trong câu trả lời F5:
    - Bắt lỗi mã trích dẫn bịa đặt (không nằm trong Context cung cấp cho LLM).
    - Tính Citation Precision, Citation Recall và Citation F1.
    """
    cited = extract_citation_ids(answer_text)
    cited_set = set(cited)
    allowed_set = set(str(x) for x in allowed_context_ids)
    hallucinated = sorted(cited_set - allowed_set)
    valid_cited = cited_set & allowed_set

    cit_prec = float(len(valid_cited)) / float(len(cited_set)) if cited_set else 0.0
    if gold_paper_ids is not None:
        gold_set = set(str(x) for x in gold_paper_ids)
        cit_rec = float(len(valid_cited & gold_set)) / float(len(gold_set)) if gold_set else 0.0
        cit_prec_gold = float(len(valid_cited & gold_set)) / float(len(cited_set)) if cited_set else 0.0
        denom = cit_prec_gold + cit_rec
        cit_f1 = (2.0 * cit_prec_gold * cit_rec / denom) if denom > 0 else 0.0
    else:
        cit_rec = float("nan")
        cit_f1 = float("nan")

    return {
        "cited_ids": sorted(cited_set),
        "hallucinated_ids": hallucinated,
        "hallucination_rate": float(len(hallucinated)) / float(len(cited_set)) if cited_set else 0.0,
        "context_precision": cit_prec,
        "citation_recall": cit_rec,
        "citation_f1": cit_f1,
    }
