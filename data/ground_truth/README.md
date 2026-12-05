# Hướng dẫn Bộ dữ liệu Kiểm định Độc lập (Ground Truth)

Thư mục này chứa 5 tệp chuẩn vàng (Ground Truth) dùng để đánh giá khách quan các mô-đun **F1**, **F3** và **F5** mà không bị phụ thuộc vòng lặp vào nhãn tự động (Silver Labels).

## 1. `f1_edge_audit_gold.csv` (Tác vụ F1 - Audit Cạnh kế thừa)
- **Mục tiêu:** Gán nhãn tay **210–500 cạnh** ngẫu nhiên phân tầng từ `edges_flow.parquet` (nên chọn cân bằng giữa cặp có abstract và cặp thiếu abstract/refs).
- **Quy ước nhãn (`gold_label`, `annotator_1`, `annotator_2`):**
  - `0` = **Background**: Chỉ nhắc qua để giới thiệu ngữ cảnh, thuật ngữ chung.
  - `1` = **Compares**: So sánh thực nghiệm/đối chiếu baseline hoặc dùng lại một phần công cụ.
  - `2` = **Core_Extends**: Bài mới phát triển trực tiếp, sửa đổi hoặc mở rộng ý tưởng/kiến trúc lõi từ bài cũ.
- **Chuẩn kiểm định:** Hai thành viên gán nhãn độc lập (`annotator_1`, `annotator_2`), tính **Cohen's Kappa >= 0.80**, sau đó thống nhất `gold_label`.

## 2. `f3_tot_awards.csv` (Tác vụ F3 - Tầng 1: Test-of-Time Awards)
- **Nguồn thu thập:** Danh sách ~80–150 bài nhận giải Test-of-Time (ToT) từ NeurIPS, ICML, CVPR (Longuet-Higgins Prize), ICCV (Helmholtz Prize), ACL, SIGKDD.
- **Cột bắt buộc:** `title,norm_title,venue,paper_year,award_year,award_name`.
- **Chỉ số đo:** Recall@100, Recall@500, MRR, Mean Percentile Rank trên `S_seminal` và `S_seminal_cohort`.

## 3. `f3_best_papers.csv` (Tác vụ F3 - Tầng 2: Best / Outstanding Papers)
- **Nguồn thu thập:** Best Paper / Outstanding Paper của NeurIPS, ICML, ICLR, CVPR, ICCV, ACL, EMNLP (2014–2021).
- **Cột bắt buộc:** `title,norm_title,venue,year,award_type`.
- **Chỉ số đo:** NDCG@20, Recall@50, Mean Cohort Percentile trên `S_window` (5-year early impact).

## 4. `f3_oral_vs_poster.csv` (Tác vụ F3 - Tầng 3: Oral/Highlight vs. Poster)
- **Nguồn thu thập:** Nhãn trình bày (`Oral`, `Highlight`, `Spotlight`, `Poster`) từ OpenReview (ICLR, NeurIPS) hoặc CVF (CVPR) giai đoạn 2018–2021.
- **Cột bắt buộc:** `title,norm_title,venue,year,tier`.
- **Chỉ số đo:** ROC-AUC và Mann-Whitney U test (p-value) theo từng cặp `(venue, year)`.

## 5. `f5_multihop_qa_150.json` (Tác vụ F5 - 150 Câu hỏi Multi-Hop QA)
- **Cấu trúc:** 100 câu Train/Val + 50 câu Test, chia đều 4 loại (`lineage_chain`, `branch_comparison`, `cross_domain_bridge`, `filtered_synthesis`).
- **Ràng buộc:** Tất cả bài báo trong `gold_paper_ids` bắt buộc phải có `has_abstract == true`. Câu trả lời mẫu `reference_answer` gắn trích dẫn chuẩn dạng `[paper_id]`.
