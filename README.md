# Unified Citation Graph ML & Multi-Hop Graph-RAG (F0–F5)

Hệ thống phân tích mạng lưới trích dẫn khoa học hợp nhất theo kiến trúc **Single Source of Truth**:
- **F0 (`src/f0_preprocess.py`)**: Khử trùng lặp bằng MinHash LSH, gắn cờ thiếu dữ liệu (`has_abstract`, `has_refs`), sinh embedding 128 chiều, xây dựng `G_cite` và đồ thị không chu trình `G_flow` bằng **Tarjan SCC**.
- **F1 (`src/f1_salience_roles.py`)**: Phân loại vai trò bài báo (`P_survey`, `domain_tags`) và chấm điểm độ mạnh kế thừa cạnh `w_salience` bằng **LightGBM 5-Fold OOF** (`GroupKFold` theo `src_old`), giữ nguyên `NaN` bản địa cho dữ liệu khuyết.
- **F3 (`src/f3_foundational.py`)**: Khung **Explainable Authority + Foundation** tham số hóa theo lát cắt thời gian `obs_year = T` (`2021`, `2023`, `2026`), kèm **Ground Truth 3 tầng** (Test-of-Time, Best Paper, Oral/Highlight vs. Poster) và nhánh **ML Future Growth**.
- **F2 (`src/f2_lineage_dag.py`)**: Trích xuất chuỗi tiến hóa cột mốc bằng **DAG-Viterbi**, **Averaged Structured Perceptron**, **Log-SPC**, cầu nối 2-hop trên `G_core` và **Top-K Diverse Paths**.
- **F4 (`src/f4_draft_recommend.py`)**: Gợi ý tài liệu tham khảo cho bản nháp mới (**Cold-Start**) bằng truy xuất 2 kênh + **Local CSR Ego-PPR** (< 40ms/query), IDF-weighted proxy anchors, **LambdaMART** và **Submodular Diversification**.
- **F5 (`src/f5_graph_rag.py`)**: Hỏi đáp học thuật đa bước (**HippoRAG-2 Recognition Filter** + **Salience-PPR** + **Regularized LTR** + nối liên thông **PCST/Shortest-Path** bảo vệ nút `title-only` + hậu kiểm **ALCE Citation F1**).

## Cấu trúc Thư mục

```text
20261_Group12_Intro2DataScience/
├── configs/config.yaml              # Cấu hình trung tâm
├── data/
│   ├── raw/                         # papers_final.jsonl, references_final.jsonl
│   ├── ground_truth/                # 5 tệp chuẩn vàng kiểm định (F1, F3, F5)
│   └── processed/                   # Đầu ra trung gian .parquet và .npy
├── src/
│   ├── utils/                       # config_loader, text_utils, graph_utils, eval_utils
│   ├── f0_preprocess.py
│   ├── f1_salience_roles.py
│   ├── f3_foundational.py
│   ├── f2_lineage_dag.py
│   ├── f4_draft_recommend.py
│   ├── f5_graph_rag.py
│   └── run_pipeline.py              # CLI điều phối toàn bộ pipeline
├── notebooks/01_ablation_and_wilcoxon.ipynb
├── tests/test_pipeline_smoke.py
├── Progress.md                      # Báo cáo chi tiết tiến độ dự án
└── requirements.txt
```

## Môi trường & Cách chạy

> **Lưu ý môi trường:** Trên máy hiện tại, bộ thư viện ML (`lightgbm`, `networkx`, `scipy`, `scikit-learn`, `datasketch`, `pyarrow`, `shap`, `optuna`, `pytest`) được cài sẵn trên **Python 3.10**:
> `C:\Users\NCPC\AppData\Local\Programs\Python\Python310\python.exe`

1. **Chạy kiểm thử tự động (Smoke Test toàn pipeline F0–F5):**
   ```powershell
   C:\Users\NCPC\AppData\Local\Programs\Python\Python310\python.exe -m pytest tests/test_pipeline_smoke.py -v
   ```

2. **Chạy thử nghiệm trên một phần dữ liệu thật (VD: 1,000 bài đầu ở F0):**
   ```powershell
   C:\Users\NCPC\AppData\Local\Programs\Python\Python310\python.exe -m src.run_pipeline --config configs/config.yaml --stage f0 --limit 1000
   ```

3. **Chạy toàn bộ pipeline theo đúng thứ tự phụ thuộc (`F0 -> F1 -> F3 -> F2 -> F4 -> F5`):**
   ```powershell
   C:\Users\NCPC\AppData\Local\Programs\Python\Python310\python.exe -m src.run_pipeline --config configs/config.yaml --stage all
   ```
