# Tiến độ Dự án (Progress.md) — Unified Citation Graph ML & Multi-Hop Graph-RAG (F0–F5)

> **Cập nhật lần cuối:** 2026-12-06  
> **Trạng thái tổng thể:** Hoàn thành **100% kiến trúc thiết kế, khung mã nguồn đồng bộ F0–F5, chú thích chi tiết dễ hiểu cho từng file, bộ kiểm thử tự động (Smoke Test) và sổ tay Ablation/SHAP**. Đang sẵn sàng bước tiếp theo: thu thập/điền đầy đủ Ground Truth thủ công và chạy toàn bộ pipeline trên tập dữ liệu thật.

---

## 1. Bảng Tiến độ Tổng quan Theo Mô-đun

| Giai đoạn | Tệp mã nguồn | Trạng thái Code | Smoke Test | Chạy Full Data (130.6k) | Ghi chú kỹ thuật chính |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Nền tảng & Utils** | `configs/config.yaml`, `src/utils/*.py` | ✅ Hoàn thành | ✅ PASSED | ⏳ Chờ chạy | Single Source of Truth, CSR PPR, BM25/Dense fallback |
| **F0: Tiền xử lý & DAG** | [src/f0_preprocess.py](src/f0_preprocess.py) | ✅ Hoàn thành | ✅ PASSED | 🔄 Đã test 500 dòng thật | Tarjan SCC, cờ `has_abstract` / `has_refs`, LSH dedup |
| **F1: Vai trò & Salience** | [src/f1_salience_roles.py](src/f1_salience_roles.py) | ✅ Hoàn thành | ✅ PASSED | ⏳ Chờ F0 full | Triangulation + LightGBM 5-Fold `GroupKFold` OOF, giữ `NaN` |
| **F3: Nền tảng & 3-Tier GT** | [src/f3_foundational.py](src/f3_foundational.py) | ✅ Hoàn thành | ✅ PASSED | ⏳ Chờ F1 full | `obs_year=T` (2021/2023/2026), 3 tầng GT, ML Future Growth |
| **F2: Đường đi Tiến hóa** | [src/f2_lineage_dag.py](src/f2_lineage_dag.py) | ✅ Hoàn thành | ✅ PASSED | ⏳ Chờ F3 full | Xóa Survey chống leak, cầu nối 2-hop `G_core`, Log-SPC, Top-K |
| **F4: Gợi ý Bản nháp** | [src/f4_draft_recommend.py](src/f4_draft_recommend.py) | ✅ Hoàn thành | ✅ PASSED | ⏳ Chờ F3 full | Local Ego-PPR (<40ms), IDF proxy, LambdaMART + Submodular |
| **F5: Multi-Hop Graph-RAG** | [src/f5_graph_rag.py](src/f5_graph_rag.py) | ✅ Hoàn thành | ✅ PASSED | ⏳ Chờ F3 full | HippoRAG-2 Filter, Regularized LTR, bảo vệ `title-only`, ALCE |
| **QA, Ablation & SHAP** | [notebooks/01_ablation_and_wilcoxon.ipynb](notebooks/01_ablation_and_wilcoxon.ipynb) | ✅ Hoàn thành | — | ⏳ Chờ artifacts | Ablation K-core, Wilcoxon Signed-Rank, SHAP summary plot |

---

## 2. Kết quả Kiểm kê Dữ liệu Gốc Thực tế (`data/raw/`)

Trước khi thiết kế mã nguồn, toàn bộ dữ liệu gốc trong `data/raw/` đã được quét kiểm tra thực tế:

- **`data/raw/papers_final.jsonl`** (221.3 MB):
  - Tổng số bài báo in-corpus (`in_official_list: true`): **130,694 bài** (năm xuất bản **2010–2026**, không có giá trị năm bị `None`).
  - Phân bố theo 8 hội nghị/tạp chí: **NeurIPS** (27,000), **AAAI** (23,372), **CVPR** (22,753), **ICML** (19,473), **ICLR** (15,427), **ECCV** (9,895), **ICCV** (9,487), **JMLR** (3,287).
  - Tỷ lệ dữ liệu văn bản: **128,703 bài** có `abstract >= 20` ký tự; **1,991 bài** thiếu tóm tắt (`title-only`).
- **`data/raw/references_final.jsonl`** (248.1 MB):
  - Tổng số bản ghi danh sách tham khảo: **130,694 dòng**, chứa tổng cộng **5,510,628 liên kết trích dẫn**.
  - Trong đó: **2,471,854 cạnh nội bộ (in-corpus)** nối giữa 130,694 bài báo và **3,038,774 cạnh trỏ ra ngoài (outside-corpus)** tới **634,210 ID bên ngoài**.
  - Cấu hình `configs/config.yaml` hiện giữ `include_external_nodes: false` để chạy sạch trên 130,694 bài in-corpus (và sẵn sàng bật ghép thêm `optional_external_papers` nếu nhóm bổ sung metadata của tập outside-corpus sau này).

---

## 3. Quy ước Ánh xạ & Đồng bộ giữa Các Mô-đun

1. **Single Source of Truth (`data/processed/`):**
   - `nodes.parquet`, `edges_cite.parquet`, `edges_flow.parquet`, `embeddings_specter128.npy` (từ F0).
   - `f1_node_oof.parquet`, `f1_edge_oof.parquet` (từ F1 OOF).
   - `f3_scores_{2021,2023,2026}.parquet` (từ F3 theo lát cắt thời gian `obs_year = T`).
2. **Ánh xạ biến F3 mới sang F4 và F5:**
   - `S_window(v, T)` trong `f3_scores_{T}.parquet` $\rightarrow$ đặc trưng `c12` (F4) và `r12` (F5).
   - `S_seminal_cohort(v, T)` trong `f3_scores_{T}.parquet` $\rightarrow$ đặc trưng `c13` (F4) và `r13` (F5).
3. **Chuẩn hóa Chống Rò rỉ Dữ liệu (Anti-Leakage):**
   - Cắt lát năm `year <= T` cho cả hai đầu mút cạnh khi tính điểm đồ thị lịch sử.
   - F1 dùng `GroupKFold` theo `src_old` để tạo đầu ra OOF.
   - F2 bắt buộc xóa bài Survey tạo truy vấn khỏi đồ thị con trước khi chạy `DAG-Viterbi`.
   - F5 tách riêng nút `title-only` ra khỏi nội dung tóm tắt đưa cho LLM, chỉ ghi nhận vai trò cầu nối cấu trúc.

---

## 4. Kiểm tra Ghi chú Môi trường Python

- Lệnh `python` mặc định hệ thống trỏ tới Python 3.13 (chưa cài gói khoa học dữ liệu).
- Môi trường có đầy đủ thư viện cốt lõi (`numpy`, `pandas`, `scipy`, `scikit-learn`, `lightgbm`, `networkx`, `datasketch`, `pyarrow`, `PyYAML`, `optuna`, `shap`, `pytest`) là **Python 3.10**:
  `C:\Users\NCPC\AppData\Local\Programs\Python\Python310\python.exe`
- Do `torch` trên Python 3.10 hiện thiếu thư viện CUDA (`cufftw64_11.dll`) và các gói tùy chọn (`sentence_transformers`, `faiss`, `rank_bm25`, `pcst_fast`) chưa được cài, toàn bộ hệ thống đã được thiết kế **cơ chế fallback tự động thuần NumPy/SciPy/scikit-learn** (vẫn tự động kích hoạt SPECTER/FAISS/RankBM25 ngay khi máy có sẵn).

---

## 5. Việc cần Làm Tiếp theo (Action Items cho Nhóm)

- [ ] **Ground Truth F1 (`data/ground_truth/f1_edge_audit_gold.csv`):** Hai thành viên độc lập gán nhãn tay 210–500 cạnh ngẫu nhiên phân tầng (`0=Background`, `1=Compares`, `2=Core_Extends`), kiểm tra Cohen's Kappa $\ge 0.80$.
- [ ] **Ground Truth F3 3 tầng:** Thu thập và điền danh sách bài giải thưởng vào `f3_tot_awards.csv`, `f3_best_papers.csv`, và `f3_oral_vs_poster.csv`.
- [ ] **Ground Truth F5 (`data/ground_truth/f5_multihop_qa_150.json`):** Hoàn thiện 150 câu hỏi Multi-Hop QA (100 Train/Val + 50 Test, chỉ dùng bài có `has_abstract == true`).
- [ ] **Chạy Full Pipeline 130,694 bài:** Chạy `python -m src.run_pipeline --config configs/config.yaml --stage all` (nên cài `torch` CPU/GPU tương thích nếu muốn dùng embedding `allenai-specter` thay vì TF-IDF + SVD fallback).
- [ ] **Tổng hợp Báo cáo Hội đồng:** Mở [notebooks/01_ablation_and_wilcoxon.ipynb](notebooks/01_ablation_and_wilcoxon.ipynb) để xuất bảng Ablation, p-value Wilcoxon Signed-Rank Test và biểu đồ SHAP.

---

## 6. Nhật ký Thay đổi (Changelog)

- **2026-12-06 (Khởi tạo kiến trúc & đồng bộ F0–F5):**
  - Kiểm kê schema thực tế của `papers_final.jsonl` (130,694 bài) và `references_final.jsonl` (5,510,628 trích dẫn).
  - Thiết lập `configs/config.yaml`, `requirements.txt`, cập nhật `.gitignore`, và khởi tạo 5 template Ground Truth trong `data/ground_truth/`.
  - Hoàn thiện `src/utils/` (`config_loader`, `text_utils`, `graph_utils`, `eval_utils`) và 6 mô-đun `f0_preprocess.py`, `f1_salience_roles.py`, `f3_foundational.py`, `f2_lineage_dag.py`, `f4_draft_recommend.py`, `f5_graph_rag.py`, `run_pipeline.py`.
  - Mọi file mã nguồn đều có comment đầu file giải thích chi tiết ở mức học sinh cấp 3 có thể hiểu.
  - Tạo bài kiểm thử end-to-end `tests/test_pipeline_smoke.py` (đã chạy `pytest` **PASSED**) và notebook `notebooks/01_ablation_and_wilcoxon.ipynb`.
  - Chạy kiểm chứng F0 trên 500 dòng dữ liệu thật từ `papers_final.jsonl` & `references_final.jsonl` thành công (500 bài, 94 cạnh trích dẫn, loại 2 cạnh chu trình cùng năm -> 92 cạnh DAG, xuất đủ Parquet & `.npy`).
