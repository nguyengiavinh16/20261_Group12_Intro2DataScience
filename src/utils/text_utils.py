"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Xưởng xử lý ngôn ngữ & tìm kiếm văn bản" dùng chung cho F0, F1, F2, F3, F4, F5.

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Tên và tóm tắt (abstract) của các bài báo khoa học thường có nhiều ký tự lạ
    như công thức toán `$x^2$`, thẻ HTML, hoặc dấu chấm phẩy lung tung. File này
    cung cấp các công cụ để:
    1. "Rửa sạch" tiêu đề bài báo để hai bài giống nhau nhưng gõ khác dấu câu vẫn
       nhận ra là một.
    2. Nhận diện xem tiêu đề có phải là bài tổng quan (Survey/Review) hay không.
    3. Tách phần tóm tắt bài báo thành 3 mảnh: Vấn đề (Problem) - Phương pháp
       (Method) - Kết quả (Result) dựa vào các từ khóa quen thuộc.
    4. Tìm kiếm nhanh bài báo theo từ khóa (BM25) và theo độ giống nhau về ý nghĩa
       (Cosine Similarity trên vector), rồi trộn hai bảng xếp hạng lại bằng RRF
       (giống như tính điểm tổng kết từ điểm Văn và điểm Toán).

ĐẦU VÀO (Input):
    - Chuỗi văn bản (tiêu đề, tóm tắt) hoặc ma trận vector số của các bài báo.

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Làm sạch chữ bằng biểu thức chính quy (Regex).
    2. Dùng bộ tìm kiếm `rank_bm25` / `faiss` nếu máy đã cài; nếu máy chưa cài,
       tự động chuyển sang bộ tính toán dự phòng thuần SciPy/NumPy chạy ổn định.
    3. Tính điểm xếp hạng kết hợp RRF (Reciprocal Rank Fusion).

ĐẦU RA (Output):
    - Văn bản đã làm sạch, từ khóa kỹ thuật, danh sách bài báo khớp truy vấn nhất.
================================================================================
"""

from __future__ import annotations

import logging
import math
import re
from collections import Counter
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer

LOGGER = logging.getLogger("citation_graph")

_LATEX_INLINE_RE = re.compile(r"\$[^$]*\$")
_LATEX_CMD_RE = re.compile(r"\\[a-zA-Z]+\{([^}]*)\}")
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]+")
_MULTI_SPACE_RE = re.compile(r"\s+")
_SURVEY_TITLE_RE = re.compile(
    r"\b(survey|review|overview|tutorial|taxonomy|systematic review|"
    r"state of the art|comprehensive study|progress and challenges)\b",
    flags=re.IGNORECASE,
)

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "while", "with", "without",
    "for", "from", "into", "onto", "over", "under", "of", "in", "on", "at",
    "to", "by", "as", "is", "are", "was", "were", "be", "been", "being",
    "this", "that", "these", "those", "we", "our", "their", "its", "it",
    "such", "can", "may", "might", "will", "would", "could", "should",
    "using", "use", "used", "based", "via", "towards", "toward", "paper",
    "propose", "proposed", "approach", "method", "methods", "model", "models",
    "show", "results", "study", "task", "tasks", "data", "new", "novel",
}

_PROBLEM_CUES = (
    "problem", "challenge", "challenging", "however", "limitation",
    "bottleneck", "suffer", "struggle", "difficult", "despite", "lack",
    "existing", "remain", "rarely", "often fail", "address",
)
_METHOD_CUES = (
    "we propose", "we introduce", "we present", "we design", "we develop",
    "we formulate", "in this paper", "our method", "our framework",
    "our approach", "our model", "specifically", "architecture", "algorithm",
    "mechanism", "module", "loss function", "training",
)
_RESULT_CUES = (
    "experiment", "experiments", "extensive", "outperform", "state-of-the-art",
    "sota", "benchmark", "achieve", "achieves", "demonstrate", "improve",
    "improvement", "accuracy", "f1", "auc", "speedup", "superior",
)


def normalize_title(title: Optional[str]) -> str:
    """Chuẩn hóa tiêu đề bài báo về chữ thường, bỏ LaTeX/HTML/dấu câu."""
    if not title or not isinstance(title, str):
        return ""
    s = _HTML_TAG_RE.sub(" ", title)
    s = _LATEX_CMD_RE.sub(r" \1 ", s)
    s = _LATEX_INLINE_RE.sub(" ", s)
    s = s.lower()
    s = _NON_ALNUM_RE.sub(" ", s)
    s = _MULTI_SPACE_RE.sub(" ", s).strip()
    return s


def is_survey_title_regex(title: Optional[str]) -> bool:
    """Kiểm tra nhanh qua tiêu đề xem bài báo có phải bài tổng quan (Survey) không."""
    if not title or not isinstance(title, str):
        return False
    return bool(_SURVEY_TITLE_RE.search(title))


def tokenize_simple(text: Optional[str]) -> List[str]:
    """Tách văn bản thành danh sách từ đơn giản, loại bỏ stopwords."""
    norm = normalize_title(text)
    if not norm:
        return []
    return [tok for tok in norm.split() if len(tok) > 1 and tok not in _STOPWORDS]


def extract_keyphrases(text: Optional[str], top_n: int = 12) -> List[str]:
    """Trích xuất tối đa `top_n` cụm từ (1-2 từ) đặc trưng của bài báo."""
    tokens = tokenize_simple(text)
    if not tokens:
        return []
    grams: List[str] = list(tokens)
    for i in range(len(tokens) - 1):
        grams.append(f"{tokens[i]}_{tokens[i + 1]}")
    counts = Counter(grams)
    return [term for term, _ in counts.most_common(top_n)]


def split_abstract_roles(abstract: Optional[str]) -> Optional[Dict[str, str]]:
    """
    Tách tóm tắt (abstract) thành 3 phần vai trò: problem, method, result.
    Trả về None nếu bài báo thiếu tóm tắt (tránh suy đoán sai).
    """
    if not abstract or not isinstance(abstract, str) or len(abstract.strip()) < 20:
        return None
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", abstract.strip()) if s.strip()]
    if not sentences:
        return None

    buckets = {"problem": [], "method": [], "result": []}
    for idx, sent in enumerate(sentences):
        low = sent.lower()
        scores = {
            "problem": sum(1 for c in _PROBLEM_CUES if c in low),
            "method": sum(1 for c in _METHOD_CUES if c in low),
            "result": sum(1 for c in _RESULT_CUES if c in low),
        }
        best_role = max(scores, key=scores.get)
        if scores[best_role] == 0:
            if idx == 0:
                best_role = "problem"
            elif idx == len(sentences) - 1 and len(sentences) >= 3:
                best_role = "result"
            else:
                best_role = "method"
        buckets[best_role].append(sent)

    return {k: " ".join(v) for k, v in buckets.items()}


def infer_domain_tags(text: str) -> Dict[str, int]:
    """Gán nhãn yếu đa lĩnh vực (CV, NLP, RL, Graph, Theory/ML, Multimodal)."""
    low = (text or "").lower()
    rules = {
        "CV": ("image", "vision", "visual", "object detection", "segmentation", "video", "3d", "point cloud", "diffusion"),
        "NLP": ("language", "text", "nlp", "translation", "question answering", "llm", "token", "bert", "transformer"),
        "RL": ("reinforcement learning", "policy", "mdp", "q-learning", "reward", "bandit", "agent", "trajectory"),
        "Graph": ("graph", "gnn", "node", "citation", "knowledge graph", "network", "subgraph", "link prediction"),
        "Theory": ("bound", "convergence", "regret", "pac", "complexity", "convex", "sample complexity", "generalization"),
        "Multimodal": ("multimodal", "vision-language", "cross-modal", "audio-visual", "clip", "vqa"),
    }
    return {tag: int(any(kw in low for kw in kws)) for tag, kws in rules.items()}


class SimpleBM25:
    """
    Bộ tìm kiếm từ khóa BM25 nhanh.
    Ưu tiên dùng `rank_bm25` cho tập nhỏ; tự động dùng ma trận thưa SciPy TF-IDF
    với trọng số BM25 cho tập lớn (400k+ bài) để tiết kiệm RAM và thời gian.
    """

    def __init__(self, corpus_texts: Sequence[str], max_features: int = 50000):
        self.n_docs = len(corpus_texts)
        self._bm25 = None
        self._vectorizer: Optional[TfidfVectorizer] = None
        self._tfidf_matrix: Optional[csr_matrix] = None

        use_rank_bm25 = False
        if self.n_docs <= 15000:
            try:
                from rank_bm25 import BM25Plus  # type: ignore

                tokenized = [tokenize_simple(t) for t in corpus_texts]
                self._bm25 = BM25Plus(tokenized)
                use_rank_bm25 = True
            except Exception:
                use_rank_bm25 = False

        if not use_rank_bm25:
            self._vectorizer = TfidfVectorizer(
                lowercase=True,
                stop_words="english",
                max_features=max_features,
                sublinear_tf=True,
                dtype=np.float32,
            )
            cleaned = [t if isinstance(t, str) else "" for t in corpus_texts]
            if any(c.strip() for c in cleaned):
                self._tfidf_matrix = self._vectorizer.fit_transform(cleaned)
            else:
                self._tfidf_matrix = csr_matrix((self.n_docs, 1), dtype=np.float32)

    def score_all(self, query: str) -> np.ndarray:
        """Tính điểm khớp từ khóa của `query` với toàn bộ tài liệu."""
        if self.n_docs == 0:
            return np.zeros(0, dtype=np.float32)
        if self._bm25 is not None:
            q_tokens = tokenize_simple(query)
            return np.asarray(self._bm25.get_scores(q_tokens), dtype=np.float32)

        assert self._vectorizer is not None and self._tfidf_matrix is not None
        if not hasattr(self._vectorizer, "vocabulary_") or not self._vectorizer.vocabulary_:
            return np.zeros(self.n_docs, dtype=np.float32)
        q_vec = self._vectorizer.transform([query or ""])
        scores = (self._tfidf_matrix @ q_vec.T).toarray().ravel()
        return scores.astype(np.float32)

    def search(self, query: str, top_k: int = 100, allowed_mask: Optional[np.ndarray] = None) -> List[Tuple[int, float]]:
        """Trả về Top-K cặp (doc_idx, score) cao nhất."""
        scores = self.score_all(query)
        if allowed_mask is not None:
            scores = np.where(allowed_mask, scores, -np.inf)
        k = min(top_k, self.n_docs)
        if k <= 0:
            return []
        if k == self.n_docs:
            top_idx = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            top_idx = part[np.argsort(-scores[part])]
        return [(int(i), float(scores[i])) for i in top_idx if np.isfinite(scores[i])]


class DenseVectorIndex:
    """
    Chỉ mục tìm kiếm lân cận Cosine trên vector đã chuẩn hóa L2.
    Dùng `faiss.IndexFlatIP` nếu cài đặt; nếu không, dùng phép nhân NumPy theo lô.
    """

    def __init__(self, embeddings: np.ndarray):
        emb = np.asarray(embeddings, dtype=np.float32)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.embeddings = emb / norms
        self.n_docs, self.dim = self.embeddings.shape
        self._faiss_index = None

        try:
            import faiss  # type: ignore

            index = faiss.IndexFlatIP(self.dim)
            index.add(np.ascontiguousarray(self.embeddings))
            self._faiss_index = index
        except Exception:
            self._faiss_index = None

    def search(self, query_vec: np.ndarray, top_k: int = 100, allowed_mask: Optional[np.ndarray] = None) -> List[Tuple[int, float]]:
        """Tìm Top-K vector gần nhất theo độ tương đồng Cosine."""
        if self.n_docs == 0:
            return []
        q = np.asarray(query_vec, dtype=np.float32).ravel()
        q_norm = float(np.linalg.norm(q))
        if q_norm > 0:
            q = q / q_norm

        if self._faiss_index is not None and allowed_mask is None:
            k = min(top_k, self.n_docs)
            dists, idxs = self._faiss_index.search(q[None, :], k)
            return [(int(i), float(s)) for i, s in zip(idxs[0], dists[0]) if i >= 0]

        scores = self.embeddings @ q
        if allowed_mask is not None:
            scores = np.where(allowed_mask, scores, -np.inf)
        k = min(top_k, self.n_docs)
        if k == self.n_docs:
            top_idx = np.argsort(-scores)
        else:
            part = np.argpartition(-scores, k - 1)[:k]
            top_idx = part[np.argsort(-scores[part])]
        return [(int(i), float(scores[i])) for i in top_idx if np.isfinite(scores[i])]


def reciprocal_rank_fusion(rankings: Sequence[Sequence[int]], k: int = 60) -> List[Tuple[int, float]]:
    """
    Trộn nhiều bảng xếp hạng (ví dụ BM25 + Vector Cosine) bằng công thức RRF:
    RRF_score(d) = sum_r 1 / (k + rank_r(d)).
    """
    fused: Dict[int, float] = {}
    for rank_list in rankings:
        for pos, doc_id in enumerate(rank_list, start=1):
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (k + pos)
    return sorted(fused.items(), key=lambda x: x[1], reverse=True)


def jaccard_set(a: Iterable[str], b: Iterable[str]) -> float:
    """Tính độ chồng lấn Jaccard giữa hai tập hợp."""
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 0.0
    union = sa | sb
    return float(len(sa & sb)) / float(len(union)) if union else 0.0


def safe_cosine(u: np.ndarray, v: np.ndarray) -> float:
    """Tính Cosine similarity an toàn cho 2 vector 1D."""
    nu = float(np.linalg.norm(u))
    nv = float(np.linalg.norm(v))
    if nu == 0.0 or nv == 0.0:
        return 0.0
    return float(np.dot(u, v) / (nu * nv))
