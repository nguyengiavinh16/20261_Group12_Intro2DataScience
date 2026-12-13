"""Generate a complete, compilation-ready Vietnamese LaTeX report for F3 (obs_year=2025) from artifacts/f3_final_2026-12-13."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd


def _tex_escape(val: Any) -> str:
    s = str(val or "")
    # Clean raw latex-like tokens or special unicode in paper titles before escaping
    s = s.replace("\\textquotesingle", "'")
    s = s.replace("…", "...").replace("–", "--").replace("—", "---")
    s = s.replace("’", "'").replace("‘", "`").replace("“", "``").replace("”", "''")
    s = s.replace("−", "-").replace("×", "x").replace("≥", ">=").replace("≤", "<=")
    s = s.replace("ﬃ", "ffi").replace("ﬀ", "ff").replace("ﬁ", "fi").replace("ﬂ", "fl")
    # Strip any remaining non-Latin/non-Vietnamese exotic symbols safely
    out_chars = []
    for ch in s:
        if ch == "\\":
            out_chars.append(r"\textbackslash{}")
        elif ch in "&%$#_{}":
            out_chars.append("\\" + ch)
        elif ch == "~":
            out_chars.append(r"\textasciitilde{}")
        elif ch == "^":
            out_chars.append(r"\textasciicircum{}")
        elif ord(ch) < 128 or (0x00C0 <= ord(ch) <= 0x1EF9):
            out_chars.append(ch)
        else:
            out_chars.append(" ")
    res = "".join(out_chars)
    return re.sub(r"\s+", " ", res).strip()


def _fmt_int(v: Any) -> str:
    return f"{int(v):,}".replace(",", "{,}")


def _fmt_float(v: Any, digits: int = 4) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"{float(v):.{digits}f}"


def _fmt_signed(v: Any, digits: int = 4) -> str:
    if v is None or pd.isna(v):
        return "n/a"
    return f"{float(v):+.{digits}f}"


def _short_title(t: str, max_len: int = 78) -> str:
    s = str(t or "").strip()
    if len(s) > max_len:
        s = s[: max_len - 3].rstrip() + "..."
    return _tex_escape(s)


def build_tex(pkg_dir: Path, fig_prefix: str = "figures/") -> str:
    report = json.loads((pkg_dir / "f3_eval_report.json").read_text(encoding="utf-8"))
    gold = json.loads((pkg_dir / "gold" / "gold_eval_results.json").read_text(encoding="utf-8"))
    sens = json.loads((pkg_dir / "cluster_and_sensitivity.json").read_text(encoding="utf-8"))

    t1 = pd.read_csv(pkg_dir / "tables" / "table1_dataset_and_eligibility.csv")
    t1b = pd.read_csv(pkg_dir / "tables" / "table1b_edge_funnel.csv")
    t2 = pd.read_csv(pkg_dir / "tables" / "table2_clusters_summary.csv")
    t2b = pd.read_csv(pkg_dir / "tables" / "table2b_closest_centroids.csv")
    t3 = pd.read_csv(pkg_dir / "tables" / "table3_edge_evidence.csv")
    t3b = pd.read_csv(pkg_dir / "tables" / "table3b_edge_signal_spearman.csv", index_col=0)
    t4 = pd.read_csv(pkg_dir / "tables" / "table4_metrics_summary.csv")
    t4b = pd.read_csv(pkg_dir / "tables" / "table4b_spearman_matrix.csv", index_col=0)
    t5a = pd.read_csv(pkg_dir / "tables" / "table5a_top10_per_score.csv")
    t5b = pd.read_csv(pkg_dir / "tables" / "table5b_top3_per_cluster.csv")
    t5c = pd.read_csv(pkg_dir / "tables" / "table5c_cohort_and_quadrant.csv")

    diag = report["diagnostics"]
    cs = diag["corpus_stats"]
    cq = report["cluster_quality"]
    ev = report["edge_evidence_stats"]
    ari = sens["ari_stability"]

    pct_yxc = 100.0 * diag["cohort_level_counts"].get("year_x_cluster", 0) / max(1, diag["n_eligible"])
    pct_desc0 = 100.0 * diag["pct_eligible_desc_zero"]

    parts: List[str] = []
    parts.append(r"""\documentclass[11pt,a4paper]{article}

\usepackage{iftex}
\ifPDFTeX
  \usepackage[utf8]{inputenc}
  \usepackage[T5]{fontenc}
  \usepackage[vietnamese]{babel}
  \usepackage{lmodern}
\else
  \usepackage{fontspec}
  \usepackage[vietnamese]{babel}
\fi

\usepackage[a4paper,top=2.2cm,bottom=2.2cm,left=2.0cm,right=2.0cm]{geometry}
\usepackage{setspace}
\setstretch{1.15}
\setlength{\parskip}{0.35em}

\usepackage{amsmath,amssymb,amsfonts}
\usepackage{booktabs,array,tabularx,longtable,multirow,makecell}
\usepackage{graphicx,float,caption}
\usepackage{enumitem}
\usepackage[table]{xcolor}

\definecolor{navyblue}{RGB}{20,54,93}
\definecolor{tealgreen}{RGB}{15,118,110}
\definecolor{slatebg}{RGB}{244,247,250}
\definecolor{bordergray}{RGB}{203,213,225}
\definecolor{warnbg}{RGB}{254,242,242}
\definecolor{warnborder}{RGB}{185,28,28}

\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\fancyhead[L]{\small\color{gray} Nhóm 12 -- F3 Foundational Paper Ranking}
\fancyhead[R]{\small\color{gray} Bản chạy chính thức (\texttt{obs\_year = 2025})}
\fancyfoot[C]{\thepage}
\renewcommand{\headrulewidth}{0.4pt}

\usepackage[unicode,colorlinks=true,linkcolor=navyblue,citecolor=tealgreen,urlcolor=navyblue,bookmarksnumbered=true]{hyperref}

\newcolumntype{L}[1]{>{\raggedright\arraybackslash}p{#1}}
\newcolumntype{Y}{>{\raggedright\arraybackslash}X}

\begin{document}

\begin{titlepage}
  \centering
  \vspace*{0.8cm}
  {\large\bfseries\color{navyblue} BÁO CÁO KỸ THUẬT VÀ TỔNG HỢP SỐ LIỆU CHÍNH THỨC\par}
  \vspace{0.2cm}
  {\normalsize MÔ-ĐUN F3: XẾP HẠNG CÔNG TRÌNH NỀN TẢNG \& ĐÁNH GIÁ CHUẨN VÀNG 3 TẦNG\par}
  \vspace{0.5cm}
  \rule{\textwidth}{1.4pt}\\[0.5cm]
  {\LARGE\bfseries\color{navyblue}
    BÁO CÁO THỰC NGHIỆM F3 TRÊN LÁT CẮT \texttt{obs\_year = 2025}\par}
  \vspace{0.3cm}
  {\large\itshape Dữ liệu corpus 2010--2025, Phân cụm $k=20$, Bằng chứng cạnh, Thiên kiến tuổi, Xếp hạng, Gold 3 tầng và Độ nhạy\par}
  \vspace{0.5cm}
  \rule{\textwidth}{1.4pt}\\[1.0cm]

  \begin{minipage}{0.92\textwidth}
    \centering
    \renewcommand{\arraystretch}{1.28}
    \begin{tabular}{@{}ll@{}}
      \textbf{Gói bàn giao chuẩn:} & \texttt{artifacts/f3\_final\_2026-12-13/} \\
      \textbf{Mốc quan sát chính thức:} & \texttt{obs\_year = 2025} (các mốc phụ: $2021, 2023$) \\
      \textbf{Quy mô lát cắt 2025:} & """ + _fmt_int(cs["n_nodes_snapshot"]) + r""" bài \textit{in-corpus} $\mid$ """ + _fmt_int(cs["n_edges_flow_snapshot"]) + r""" cạnh $G_{\text{flow}}$ \\
      \textbf{Số bài đủ điều kiện:} & """ + _fmt_int(cs["n_eligible_global"]) + r""" (\textit{global/cohort}) $\mid$ """ + _fmt_int(cs["n_eligible_window"]) + r""" (\textit{5-year window}) \\
      \textbf{Ngày cập nhật:} & 13/12/2026 \\
    \end{tabular}
  \end{minipage}

  \vfill

  \fcolorbox{warnborder}{warnbg}{%
    \begin{minipage}{0.92\textwidth}
      \vspace{0.25cm}
      \small
      \textbf{Cảnh báo phiên bản số liệu:} Toàn bộ bảng số và biểu đồ trong báo cáo này được trích trực tiếp từ bản chạy chính thức \texttt{obs\_year = 2025} (\texttt{k = 20}, \texttt{longevity} chỉ tính trích dẫn sau năm xuất bản \texttt{yr[citing] > yr[cited]}, KMeans fit trên bài \textit{in-corpus} có \texttt{abstract >= 50} ký tự). Tuyệt đối \textbf{không} sử dụng số liệu từ các bản chạy nháp trước đó tại \texttt{obs\_year = 2026} (năm 2026 thiếu dữ liệu cuối năm như NeurIPS 2026 và tính gộp trích dẫn cùng năm vào \texttt{longevity}).
      \vspace{0.25cm}
    \end{minipage}%
  }

  \vspace{0.8cm}
\end{titlepage}

\tableofcontents
\listoftables
\listoffigures
\newpage

\section{Phạm vi Nghiên cứu, Tham số Chính thức và Đặc điểm Môi trường}
\label{sec:scope}

Mô-đun \textbf{F3} (\texttt{src/f3\_foundational.py}) định lượng các \textit{ứng viên công trình nền tảng} (\textit{candidate foundational papers}) trong tập corpus chính thức tại lát cắt thời gian \texttt{obs\_year = 2025}, không dự đoán tương lai và tuyệt đối không sử dụng thông tin sau mốc quan sát.

\begin{itemize}[leftmargin=*]
  \item \textbf{Phạm vi corpus thực tế:} Dữ liệu hợp nhất từ F0 (\texttt{data/processed/nodes.parquet}) gồm \textbf{130{,}680} bài báo sạch thuộc 8 hội nghị/tạp chí AI/ML/CV hàng đầu (2010--2026), tất cả đều mang cờ \texttt{in\_corpus = True} (\texttt{outside = 0} do \texttt{include\_external\_nodes = false} trong \texttt{configs/config.yaml}). Khi cắt tại \texttt{obs\_year = 2025}, các bài năm 2026 (18{,}836 bài) bị loại hoàn toàn, còn \textbf{""" + _fmt_int(cs["n_nodes_snapshot"]) + r"""} bài.
  \item \textbf{Biểu diễn ngữ nghĩa (Embedding):} Tái sử dụng ma trận 128 chiều chuẩn hóa $L_2$ từ \texttt{data/processed/embeddings\_specter128.npy} được sinh ở F0 bằng nhánh dự phòng \texttt{tfidf\_svd} (do máy trạm thiếu \texttt{torch} CUDA / \texttt{sentence\_transformers}).
  \item \textbf{Ba điểm đánh giá bổ sung:} $S_{\text{seminal}}$ (tích lũy toàn cục), $S_{\text{seminal\_cohort}}$ (chuẩn hóa phân vị trong cohort $\text{năm} \times \text{cụm}$ để khử thiên kiến tuổi), và $S_{\text{window}}$ (thuần 5 chỉ số trong cửa sổ $W = 5$ năm đầu đời sau năm xuất bản).
\end{itemize}

\begin{table}[htbp]
  \centering
  \caption{Bảng tham số chính thức của mô-đun F3 trong \texttt{config\_used.yaml}.}
  \label{tab:f3_params}
  \small
  \begin{tabularx}{\textwidth}{@{}llY@{}}
    \toprule
    \textbf{Nhóm} & \textbf{Tham số} & \textbf{Giá trị chính thức} \\
    \midrule
    Thời gian & \texttt{obs\_year} (\texttt{f3\_eval\_years}) & \texttt{2025} (các mốc phụ: \texttt{[2021, 2023, 2025]}) \\
    Phân cụm & \texttt{n\_clusters}, \texttt{min\_cluster\_size}, \texttt{cluster\_min\_abstract\_len} & $k = 20$, gộp cụm $< \max(10, 0.3\% N)$, chỉ fit trên bài \texttt{in\_corpus} có \texttt{abstract >= 50} ký tự \\
    Đủ điều kiện & \texttt{min\_age}, \texttt{min\_citers}, \texttt{min\_cohort} & $\text{age} \ge 2$ năm, $\text{in\_degree} \ge 5$, cỡ cohort $\ge 30$ \\
    Cửa sổ & \texttt{window\_years} ($W$) & $5$ năm ($y_{\text{citing}} \in [y_v+1, y_v+5]$, yêu cầu $y_v + 5 \le 2025$ tức $y_v \le 2020$) \\
    Trọng số & \texttt{w\_auth}, \texttt{authority\_weights}, \texttt{foundation\_weights} & $w_{\text{auth}} = 0.50$; Authority $[0.20, 0.35, 0.35, 0.10]$; Foundation $[0.30, 0.30, 0.20, 0.20]$ \\
    Khử Survey & \texttt{survey\_prob\_thresh}, \texttt{survey\_min\_out\_deg}, \texttt{survey\_penalty} & $P_{\text{survey}} \ge 0.50$ hoặc regex tiêu đề kèm $d_{\text{out}} \ge 15$; hệ số phạt $0.50$ (chỉ áp lên cột downstream) \\
    \bottomrule
  \end{tabularx}
\end{table}

\section{Dữ liệu, Phễu Lọc Cạnh và Tập Đủ Điều kiện (Mục 5.3.1)}
\label{sec:data_funnel}

Bảng~\ref{tab:dataset_stats} tổng hợp toàn bộ quy mô dữ liệu corpus, độ phủ văn bản/tham khảo và số lượng bài báo theo từng trạng thái đủ điều kiện tại \texttt{obs\_year = 2025}. Bảng~\ref{tab:edge_funnel} trình bày chi tiết phễu lọc đỉnh và cạnh qua từng bước từ dữ liệu gốc (5{,}510{,}628 liên kết thô trong kiểm kê F0) đến đồ thị cắt lát 2025.

\begin{table}[htbp]
  \centering
  \caption{Thống kê dữ liệu corpus và tập đủ điều kiện tại \texttt{obs\_year = 2025} (tính riêng cho \textit{in-corpus}).}
  \label{tab:dataset_stats}
  \small
  \begin{tabular}{@{}lr@{}}
    \toprule
    \textbf{Hạng mục} & \textbf{Số lượng} \\
    \midrule
""")
    for r in t1.itertuples(index=False):
        parts.append(f"    {_tex_escape(r.item)} & {_fmt_int(r.value)} \\\\\n")
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Phễu lọc đỉnh và cạnh trích dẫn từ đầu vào thô F0 tới lát cắt \texttt{obs\_year = 2025}.}
  \label{tab:edge_funnel}
  \small
  \begin{tabularx}{\textwidth}{@{}lrrY@{}}
    \toprule
    \textbf{Bước lọc} & \textbf{Số lượng} & \textbf{Loại / Biến động} & \textbf{Ghi chú kỹ thuật} \\
    \midrule
    Raw papers (\texttt{papers\_final.jsonl}) & 130{,}694 & --- & Toàn bộ là bài \textit{in-corpus} \\
    LSH deduplication (F0) & 130{,}680 & $-14$ & Khử trùng lặp MinHash LSH + Cosine \\
    Raw references (\texttt{references\_final.jsonl}) & 5{,}510{,}628 & --- & Liên kết trích dẫn thô trong corpus \\
    Outside-corpus references bị bỏ (F0) & 2{,}471{,}854 & $-3{,}038{,}774$ & Do \texttt{include\_external\_nodes = false} \\
""")
    for r in t1b.itertuples(index=False):
        d_str = f"${int(r.delta):+,}$".replace(",", "{,}") if int(r.delta) != 0 else "---"
        parts.append(f"    {_tex_escape(r.stage)} & {_fmt_int(r.count)} & {d_str} & {_tex_escape(r.note)} \\\\\n")
    parts.append(r"""    \bottomrule
  \end{tabularx}
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.72\textwidth]{""" + fig_prefix + r"""fig1_indegree_loglog.png}
  \caption{Phân phối bậc vào (log-log CCDF) của các bài báo có $\ge 1$ trích dẫn nội bộ tại \texttt{obs\_year = 2025} (nguồn: \texttt{f3\_scores.csv}).}
  \label{fig:indegree_loglog}
\end{figure}

\section{Phân cụm Chủ đề, Độ ổn định và Đặt tên Cụm (Mục 5.3.2)}
\label{sec:clusters}

Thuật toán KMeans ($k = 20$, \texttt{seed = 42}) được fit \textbf{chỉ trên """ + _fmt_int(cq.get("n_corpus_fit", 0)) + r""" bài \textit{in-corpus} có độ dài \texttt{abstract >= 50} ký tự}, sau đó gán toàn bộ """ + _fmt_int(cq.get("n_valid", 0)) + r""" bài trong lát cắt 2025 vào tâm gần nhất. Không có cụm nào dưới ngưỡng $\max(10, 0.3\% N) = 335$ nên số cụm cuối giữ nguyên \textbf{$k_{\text{final}} = """ + str(cq.get("k_final", 20)) + r"""$}.

\begin{itemize}[leftmargin=*]
  \item \textbf{Chất lượng hình học cụm:} \texttt{silhouette\_cosine} $= """ + _fmt_float(cq.get("silhouette_cosine"), 4) + r"""$, chỉ số \texttt{davies\_bouldin} $= """ + _fmt_float(cq.get("davies_bouldin"), 3) + r"""$. Giá trị silhouette thấp phản ánh sự giao thoa liên tục giữa các tiểu lĩnh vực AI/ML trong không gian embedding.
  \item \textbf{Độ ổn định đa seed (5 seed: 42, 0, 1, 2, 3):} Chỉ số Adjusted Rand Index (ARI) giữa 10 cặp seed đạt trung bình \textbf{""" + _fmt_float(ari["mean_ari"], 4) + r"""} $\pm$ """ + _fmt_float(ari["std_ari"], 4) + r""" (min """ + _fmt_float(ari["min_ari"], 4) + r""", max """ + _fmt_float(ari["max_ari"], 4) + r""").
  \item \textbf{Độ chính xác tên cụm (kiểm định thủ công):} Đã xuất sẵn phiếu kiểm định gồm 400 bài ngẫu nhiên (20 bài/cụm) trong \texttt{cluster\_name\_validation\_sample.csv} kèm tên đề xuất dạng \textit{``Lĩnh vực: chủ đề con''} ($\le 5$ từ); \textbf{đang chờ thành viên nhóm chấm độc lập} để điền tỷ lệ chính xác trung bình.
\end{itemize}

\begin{table}[htbp]
  \centering
  \caption{Tổng hợp 20 cụm chủ đề tại \texttt{obs\_year = 2025} (\texttt{silhouette = """ + _fmt_float(cq.get("silhouette_cosine"), 4) + r"""}, \texttt{ARI = """ + _fmt_float(ari["mean_ari"], 4) + r"""}).}
  \label{tab:clusters_summary}
  \scriptsize
  \begin{tabularx}{\textwidth}{@{}rL{3.9cm}rrrL{4.8cm}r@{}}
    \toprule
    \textbf{ID} & \textbf{Tên cụm đề xuất} & \textbf{Size} & \textbf{\texttt{n\_corpus}} & \textbf{\texttt{n\_elig}} & \textbf{Từ khóa c-TF-IDF tiêu biểu} & \textbf{Năm TV} \\
    \midrule
""")
    for r in t2.itertuples(index=False):
        nm = getattr(r, "final_name", "") or r.suggested_name
        kws = ", ".join(str(r.keywords).split(", ")[:6])
        parts.append(
            f"    {int(r.cluster)} & {_tex_escape(nm)} & {_fmt_int(r.size)} & {_fmt_int(r.n_corpus)} & "
            f"{_fmt_int(r.n_eligible)} & {_tex_escape(kws)} & {int(round(r.year_median))} \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabularx}
  \vspace{0.3em}
  {\footnotesize \textit{Ghi chú:} Cột \textit{Độ chính xác tên cụm (20 bài ngẫu nhiên/cụm)} hiện để trạng thái \textbf{Chờ chấm thủ công} trên \texttt{cluster\_name\_validation\_sample.csv}.}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Top 10 cặp tâm cụm gần nhau nhất theo độ tương đồng Cosine.}
  \label{tab:closest_centroids}
  \small
  \begin{tabular}{@{}rllr@{}}
    \toprule
    \textbf{Cụm A} & \textbf{Tên cụm A} & \textbf{Tên cụm B (Cụm B)} & \textbf{Cosine Sim} \\
    \midrule
""")
    for r in t2b.itertuples(index=False):
        parts.append(
            f"    {int(r.cluster_a)} & {_tex_escape(r.name_a)} & {_tex_escape(r.name_b)} (C{int(r.cluster_b)}) & {_fmt_float(r.cosine_sim, 4)} \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.88\textwidth]{""" + fig_prefix + r"""fig5_cluster_sizes.png}
  \caption{Quy mô 20 cụm chủ đề theo tổng số bài \textit{in-corpus} và số bài \textit{eligible} tại \texttt{obs\_year = 2025} (nguồn: \texttt{f3\_clusters.csv}).}
  \label{fig:cluster_sizes}
\end{figure}

\section{Bằng chứng Cạnh Trích dẫn và Luật Strong Edge (Mục 5.3.3)}
\label{sec:edge_evidence}

Trên """ + _fmt_int(ev.get("n_edges_flow", 0)) + r""" cạnh của đồ thị dòng chảy tri thức $G_{\text{flow}}$ (\texttt{year <= 2025}), ba tín hiệu đối chiếu chéo $s_1$ (xếp hạng ngữ nghĩa trong ref list $\ge 0.75$), $s_2$ (Bibliographic Coupling Jaccard $\ge 0.05$) và $s_3$ (lặp lại cụm thuật ngữ $\ge 0.10$) có thống kê độ phủ, tỷ lệ dương tính và phân bố tầng như Bảng~\ref{tab:edge_evidence} và Bảng~\ref{tab:edge_spearman}.

\begin{itemize}[leftmargin=*]
  \item \textbf{Số cạnh \textit{strong}:} Theo luật đồng thuận $\ge 2/3$ tín hiệu dương tính (\texttt{silver\_label == 2}) có \textbf{""" + _fmt_int(ev.get("tier_counts", {}).get("strong_silver2", 0)) + r"""} cạnh (""" + _fmt_float(100.0 * ev.get("tier_counts", {}).get("strong_silver2", 0) / max(1, ev.get("n_edges_flow", 1)), 2) + r"""\%); theo cờ \texttt{is\_strong\_edge} từ F1 có \textbf{""" + _fmt_int(ev.get("n_is_strong_edge", 0)) + r"""} cạnh (""" + _fmt_float(100.0 * ev.get("is_strong_edge_rate", 0.0), 2) + r"""\%).
  \item \textbf{Trạng thái kiểm chứng thủ công:} \textit{Luật strong edge hiện chưa được kiểm chứng thủ công.} Nhóm đã trích xuất và đóng băng mẫu mù 210 cạnh (70 \texttt{strong} / 70 \texttt{mid} / 70 \texttt{weak}, hai đầu mút có \texttt{abstract > 200} ký tự và $\ge 2$ tín hiệu khả dụng) tại \texttt{audit/edge\_audit\_sample.csv} kèm công cụ chấm \texttt{eval\_f3\_edge\_audit.py} cho bước tiếp theo.
\end{itemize}

\begin{table}[htbp]
  \centering
  \caption{Độ phủ, tỷ lệ dương tính của $s_1, s_2, s_3$, phân bố số tín hiệu dương và các tầng cạnh trên $G_{\text{flow}}$ (2025).}
  \label{tab:edge_evidence}
  \small
  \begin{tabular}{@{}lrrrr@{}}
    \toprule
    \textbf{Chỉ mục} & \textbf{Số cạnh dương / thuộc tầng} & \textbf{Số cạnh khả dụng} & \textbf{Độ phủ (\%)} & \textbf{Tỷ lệ / Khả dụng (\%)} \\
    \midrule
""")
    for r in t3.itertuples(index=False):
        parts.append(
            f"    {_tex_escape(r.metric)} & {_fmt_int(r.count)} & {_fmt_int(r.n_available)} & "
            f"{_fmt_float(100.0 * r.coverage, 2)}\\% & {_fmt_float(100.0 * r.rate_given_avail, 2)}\\% \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Ma trận tương quan Spearman giữa các tín hiệu nhị phân ($s_1, s_2, s_3$) và giá trị liên tục trên $G_{\text{flow}}$ (2025).}
  \label{tab:edge_spearman}
  \small
  \begin{tabular}{@{}lrrrrrr@{}}
    \toprule
    \textbf{Biến} & \texttt{s1} & \texttt{s2} & \texttt{s3} & \texttt{E2\_s1\_pct} & \texttt{E10\_bib} & \texttt{E6\_term} \\
    \midrule
""")
    sig_cols = ["s1", "s2", "s3", "E2_s1_ref_pct", "E10_bib_jaccard", "E6_term_overlap"]
    sig_short = {"s1": "s1", "s2": "s2", "s3": "s3", "E2_s1_ref_pct": "E2_s1_pct", "E10_bib_jaccard": "E10_bib", "E6_term_overlap": "E6_term"}
    for c1 in sig_cols:
        vals_s = " & ".join(_fmt_float(t3b.loc[c1, c2], 3) for c2 in sig_cols)
        parts.append(f"    \\texttt{{{_tex_escape(sig_short[c1])}}} & {vals_s} \\\\\n")
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.90\textwidth]{""" + fig_prefix + r"""fig6_edge_signals_dist.png}
  \caption{Độ phủ và tỷ lệ dương tính của từng tín hiệu $s_1, s_2, s_3$ (trái) cùng phân bố số lượng tín hiệu dương trên mỗi cạnh $G_{\text{flow}}$ (phải).}
  \label{fig:edge_signals}
\end{figure}

\section{Phân bố Chỉ số, Ma trận Spearman và Thiên kiến Tuổi (Mục 5.3.4)}
\label{sec:metrics_bias}

Bảng~\ref{tab:metrics_summary} báo cáo phân bố (\texttt{mean}, \texttt{median}, \texttt{p90}, \texttt{p99}, \texttt{max}) cùng hệ số tương quan tuổi $\rho(\text{year})$ trên tập \textit{eligible} (bao gồm đầy đủ \texttt{breadth}, \texttt{breadth\_venue}, \texttt{breadth\_entropy}). Tương quan giữa điểm Uy tín và điểm Nền tảng là $\text{Spearman}(A_{\text{score\_strict}}, F_{\text{score\_strict}}) = \mathbf{""" + _fmt_float(diag["spearman_A_F"], 4) + r"""}$. Ma trận Spearman đầy đủ 13$\times$13 được trình bày ở Bảng~\ref{tab:spearman_13x13} và minh họa tại Hình~\ref{fig:age_bias}--\ref{fig:spearman_heatmap}.

\begin{table}[htbp]
  \centering
  \caption{Thống kê phân bố và thiên kiến tuổi $\rho(\text{year})$ của từng chỉ số thành phần và điểm F3 (\texttt{obs\_year = 2025}).}
  \label{tab:metrics_summary}
  \scriptsize
  \begin{tabular}{@{}lrrrrrrr@{}}
    \toprule
    \textbf{Chỉ số / Điểm} & \textbf{n} & \textbf{Mean} & \textbf{Median} & \textbf{P90} & \textbf{P99} & \textbf{Max} & $\boldsymbol{\rho(\text{year})}$ \\
    \midrule
""")
    for r in t4.itertuples(index=False):
        parts.append(
            f"    \\texttt{{{_tex_escape(r.metric)}}} & {_fmt_int(r.n)} & {_fmt_float(r.mean, 4)} & "
            f"{_fmt_float(r.median, 4)} & {_fmt_float(r.p90, 4)} & {_fmt_float(r.p99, 4)} & "
            f"{_fmt_float(r.max, 4)} & {_fmt_signed(r.rho_year, 4)} \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabular}
  \vspace{0.25em}
  {\footnotesize \textit{Bổ sung chỉ số phụ:} $\rho(\text{year})$ của \texttt{breadth\_entropy} $= """ + _fmt_signed(diag["age_bias_rho"].get("breadth_entropy"), 4) + r"""$; \texttt{max\_longevity} $= """ + str(int(diag["max_longevity_all"])) + r"""$ năm (2010 $\rightarrow$ 2025, loại trừ cùng năm).}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Ma trận tương quan Spearman giữa 13 chỉ số và điểm F3 trên tập bài đủ điều kiện (\texttt{obs\_year = 2025}).}
  \label{tab:spearman_13x13}
  \tiny
  \setlength{\tabcolsep}{3pt}
  \resizebox{\textwidth}{!}{%
  \begin{tabular}{@{}l*{13}{r}@{}}
    \toprule
""")
    short_m = {
        "in_degree": "inDeg",
        "pagerank": "PR",
        "hits_authority": "HITS",
        "k_core": "kCore",
        "breadth": "Brd",
        "longevity": "Long",
        "desc_3hop": "D3h",
        "credit_evidence": "Cred",
        "A_score_strict": "A",
        "F_score_strict": "F",
        "S_seminal_strict": "S_sem",
        "S_seminal_cohort_strict": "S_coh",
        "S_window_strict": "S_win",
    }
    m_cols = list(short_m.keys())
    hdr = " & ".join(f"\\textbf{{{short_m[c]}}}" for c in m_cols)
    parts.append(f"    \\textbf{{Biến}} & {hdr} \\\\\n    \\midrule\n")
    for c1 in m_cols:
        row_vals = " & ".join(_fmt_float(t4b.loc[c1, c2], 2) for c2 in m_cols)
        parts.append(f"    \\textbf{{{short_m[c1]}}} & {row_vals} \\\\\n")
    parts.append(r"""    \bottomrule
  \end{tabular}%
  }
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.78\textwidth]{""" + fig_prefix + r"""fig2_age_bias_rho.png}
  \caption{Hệ số tương quan Spearman $\rho(\text{year})$ trên tập \textit{eligible} cho từng chỉ số thành phần (bao gồm \texttt{breadth}) và ba điểm F3 (nguồn: \texttt{f3\_eval\_report.json}).}
  \label{fig:age_bias}
\end{figure}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.84\textwidth]{""" + fig_prefix + r"""fig4_metric_spearman_heatmap.png}
  \caption{Heatmap tương quan Spearman giữa các chỉ số Authority, Foundation và điểm F3 trên tập \textit{eligible} (nguồn: \texttt{f3\_eval\_report.json}).}
  \label{fig:spearman_heatmap}
\end{figure}

\section{Kết quả Xếp hạng, Phân bố Cohort và Quadrant (Mục 5.3.5)}
\label{sec:rankings}

Bảng~\ref{tab:cohort_quadrant} trình bày phân bố bài báo theo mức cohort (tỷ lệ mức \texttt{year\_x\_cluster} đạt \textbf{""" + _fmt_float(pct_yxc, 2) + r"""\%} trên tổng số bài \textit{eligible}, vượt xa ngưỡng 95\%) và phân bố góc phần tư \texttt{quadrant} theo ngưỡng điểm tuyệt đối $\ge 0.90$ trên $(S_{\text{seminal\_strict}}, S_{\text{seminal\_cohort\_strict}})$.

\begin{itemize}[leftmargin=*]
  \item \textbf{Quy tắc xếp hạng:} Chỉ dùng Top-10 toàn cục cho $S_{\text{seminal\_strict}}$ và $S_{\text{window\_strict}}$ (Bảng~\ref{tab:top10_scores}). Không lập Top-10 toàn cục cho $S_{\text{seminal\_cohort\_strict}}$ vì phân vị cohort chỉ mang ý nghĩa tương đối trong từng nhóm $\text{năm} \times \text{cụm}$; thay vào đó, Bảng~\ref{tab:top3_clusters} liệt kê Top-3 bài tiêu biểu trong từng cụm theo $S_{\text{seminal\_cohort\_strict}}$.
\end{itemize}

\begin{table}[htbp]
  \centering
  \caption{Số lượng bài báo theo mức chuẩn hóa \texttt{cohort\_level} và phân vùng \texttt{quadrant} (ngưỡng điểm $\ge 0.90$).}
  \label{tab:cohort_quadrant}
  \small
  \begin{tabular}{@{}llr@{}}
    \toprule
    \textbf{Nhóm} & \textbf{Nhãn phân loại} & \textbf{Số bài báo} \\
    \midrule
""")
    for r in t5c.itertuples(index=False):
        parts.append(f"    \\texttt{{{_tex_escape(r.group)}}} & \\texttt{{{_tex_escape(r.label)}}} & {_fmt_int(r.count)} \\\\\n")
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Top 10 bài báo dẫn đầu theo $S_{\text{seminal\_strict}}$ và $S_{\text{window\_strict}}$ tại \texttt{obs\_year = 2025}.}
  \label{tab:top10_scores}
  \scriptsize
  \begin{tabularx}{\textwidth}{@{}lrrrYr@{}}
    \toprule
    \textbf{Thước đo} & \textbf{Hạng} & \textbf{Năm} & \textbf{Venue} & \textbf{Tiêu đề bài báo} & \textbf{Điểm (InDeg)} \\
    \midrule
""")
    for r in t5a.itertuples(index=False):
        sc_lbl = "S\\_sem" if r.score_col == "S_seminal_strict" else "S\\_win"
        parts.append(
            f"    \\texttt{{{sc_lbl}}} & {int(r.rank)} & {int(r.year)} & {_tex_escape(r.venue)} & "
            f"{_short_title(r.title, 76)} & {_fmt_float(r.score_value, 4)} ({_fmt_int(r.in_degree)}) \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabularx}
\end{table}

\begin{figure}[htbp]
  \centering
  \includegraphics[width=0.78\textwidth]{""" + fig_prefix + r"""fig3_top100_year_dist.png}
  \caption{Phân bố năm xuất bản của Top-100 bài báo theo từng điểm F3 tại \texttt{obs\_year = 2025} (nguồn: \texttt{f3\_scores.csv}).}
  \label{fig:top100_years}
\end{figure}

{\scriptsize
\begin{longtable}{@{}rL{3.5cm}rrlL{5.6cm}r@{}}
  \caption{Top 3 bài báo theo từng cụm chủ đề (sắp xếp theo $S_{\text{seminal\_cohort\_strict}}$).}
  \label{tab:top3_clusters} \\
  \toprule
  \textbf{Cụm} & \textbf{Tên cụm} & \textbf{Hạng} & \textbf{Năm} & \textbf{Venue} & \textbf{Tiêu đề bài báo} & \textbf{$S_{\text{coh}}$ (InDeg)} \\
  \midrule
  \endfirsthead
  \toprule
  \textbf{Cụm} & \textbf{Tên cụm} & \textbf{Hạng} & \textbf{Năm} & \textbf{Venue} & \textbf{Tiêu đề bài báo} & \textbf{$S_{\text{coh}}$ (InDeg)} \\
  \midrule
  \endhead
  \bottomrule
  \endfoot
""")
    for r in t5b.itertuples(index=False):
        parts.append(
            f"  {int(r.cluster)} & {_tex_escape(r.cluster_name)} & {int(r.rank)} & {int(r.year)} & "
            f"{_tex_escape(r.venue)} & {_short_title(r.title, 66)} & {_fmt_float(r.S_seminal_cohort_strict, 4)} ({_fmt_int(r.in_degree)}) \\\\\n"
        )
    parts.append(r"""\end{longtable}
}

\section{Đánh giá Ground Truth 3 Tầng (Mục 5.3.6)}
\label{sec:gold_eval}

Toàn bộ ba tệp chuẩn vàng đã được đối chiếu chặt chẽ với \texttt{nodes.parquet} qua bộ ba $(\text{norm\_title}, \text{venue}, \text{year})$ (đạt 100\% khớp chính xác trên các dòng CSV: 47/47 ToT, 123/123 Best Paper, 12{,}979/12{,}979 Oral/Spotlight/Poster) và gắn mã \texttt{paper\_id} cùng \texttt{source\_url}. Giao nhau giữa các tầng gồm: ToT $\cap$ Best $= """ + str(gold["cross_tier_overlaps"]["tot_and_best"]) + r"""$, ToT $\cap$ Oral/Poster $= """ + str(gold["cross_tier_overlaps"]["tot_and_oral"]) + r"""$, Best $\cap$ Oral/Poster $= """ + str(gold["cross_tier_overlaps"]["best_and_oral"]) + r"""$.

\begin{table}[htbp]
  \centering
  \caption{Phễu lọc mẫu chuẩn vàng 3 tầng từ đầu vào thô đến tập \textit{eligible} (\texttt{obs\_year = 2025}).}
  \label{tab:gold_funnel}
  \small
  \begin{tabular}{@{}lrrrrrrr@{}}
    \toprule
    \textbf{Tầng chuẩn vàng} & \textbf{Đầu vào thô} & \textbf{CSV sạch} & \textbf{Khớp node} & \textbf{In-corpus} & \textbf{Năm $\le 2025$} & \textbf{Elig. Global} & \textbf{Elig. Window} \\
    \midrule
""")
    for k_t, lbl in (
        ("tier1_tot", "Tầng 1: Test-of-Time"),
        ("tier2_best", "Tầng 2: Best/Outstanding"),
        ("tier3_oral_poster", "Tầng 3: Oral/Spotlight vs Poster"),
    ):
        fn = gold["funnel"][k_t]
        parts.append(
            f"    {lbl} & {_fmt_int(fn['raw_input_total'])} & {_fmt_int(fn['unique_csv_rows'])} & "
            f"{_fmt_int(fn['matched_nodes'])} & {_fmt_int(fn['in_corpus'])} & {_fmt_int(fn['year_le_2025'])} & "
            f"{_fmt_int(fn['eligible_global'])} & {_fmt_int(fn['eligible_window'])} \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Kết quả Tầng 1 (Test-of-Time, $n = 46$ bài \textit{eligible}) so sánh trên cùng tập bài với các baseline.}
  \label{tab:gold_t1}
  \scriptsize
  \begin{tabular}{@{}llrrrrrr@{}}
    \toprule
    \textbf{Tập đánh giá} & \textbf{Phương pháp} & \textbf{n} & \textbf{R@100} & \textbf{R@500} & \textbf{Median Pct [95\% CI]} & \textbf{Mean Pct [95\% CI]} \\
    \midrule
""")
    for pool_lbl, block in (
        ("Global eligible", gold["tier1_global_eligible"]["metrics"]),
        ("Window eligible", gold["tier1_window_eligible"]["metrics"]),
    ):
        for col, m in block.items():
            r100 = _fmt_float(m["recall_100"], 3) if m["recall_100"] is not None else "N/A (cohort)"
            r500 = _fmt_float(m["recall_500"], 3) if m["recall_500"] is not None else "N/A (cohort)"
            parts.append(
                f"    {pool_lbl} & \\texttt{{{_tex_escape(col)}}} & {m['n_gold_eval']} & {r100} & {r500} & "
                f"{m['median_percentile']:.2f} [{m['median_ci95'][0]:.2f}, {m['median_ci95'][1]:.2f}] & "
                f"{m['mean_percentile']:.2f} [{m['mean_ci95'][0]:.2f}, {m['mean_ci95'][1]:.2f}] \\\\\n"
            )
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Kết quả Tầng 2 (Best/Outstanding Paper): phân vị trong từng năm (\textit{within-year percentile}) trên tập \textit{window eligible} ($n = 92$, và $n = 90$ sau khi loại 2 bài trùng ToT).}
  \label{tab:gold_t2}
  \scriptsize
  \begin{tabular}{@{}lrrrr@{}}
    \toprule
    \textbf{Phương pháp} & \textbf{n} & \textbf{Median Pct [95\% CI] (Full)} & \textbf{Mean Pct [95\% CI] (Full)} & \textbf{Median Pct (Loại trùng ToT, $n=90$)} \\
    \midrule
""")
    t2_full = gold["tier2_window_eligible"]["metrics"]
    t2_dedup = gold["tier2_dedup_window_eligible"]["metrics"]
    for col, m in t2_full.items():
        md_d = t2_dedup[col]["median_percentile"]
        parts.append(
            f"    \\texttt{{{_tex_escape(col)}}} & {m['n_gold_eval']} & "
            f"{m['median_percentile']:.2f} [{m['median_ci95'][0]:.2f}, {m['median_ci95'][1]:.2f}] & "
            f"{m['mean_percentile']:.2f} [{m['mean_ci95'][0]:.2f}, {m['mean_ci95'][1]:.2f}] & "
            f"{md_d:.2f} \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Kết quả Tầng 3 (Oral + Spotlight vs. Poster): ROC-AUC phân tầng theo $(\text{venue}, \text{year})$ và hiệu chỉnh đa kiểm định Holm / FDR.}
  \label{tab:gold_t3}
  \scriptsize
  \begin{tabular}{@{}llrrrrrr@{}}
    \toprule
    \textbf{Tập đánh giá} & \textbf{Phương pháp} & \textbf{n} & \textbf{Strata} & \textbf{Macro AUC [95\% CI]} & \textbf{Weighted AUC [95\% CI]} & \textbf{Holm $<.05$} & \textbf{FDR $<.05$} \\
    \midrule
""")
    for pool_lbl, block in (
        ("Window (2018--2020)", gold["tier3_window_eligible"]["by_score"]),
        ("Global (2018--2021)", gold["tier3_global_eligible"]["by_score"]),
    ):
        for col, m in block.items():
            if "macro_auc" not in m:
                continue
            parts.append(
                f"    {pool_lbl} & \\texttt{{{_tex_escape(col)}}} & {_fmt_int(m['n_papers_eval'])} & {m['n_strata']} & "
                f"{m['macro_auc']:.4f} [{m['macro_auc_ci95'][0]:.4f}, {m['macro_auc_ci95'][1]:.4f}] & "
                f"{m['weighted_auc']:.4f} [{m['weighted_auc_ci95'][0]:.4f}, {m['weighted_auc_ci95'][1]:.4f}] & "
                f"{m['n_sig_holm_05']}/{m['n_strata']} & {m['n_sig_fdr_05']}/{m['n_strata']} \\\\\n"
            )
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\begin{table}[htbp]
  \centering
  \caption{Chi tiết Tầng 3 theo 9 phân tầng $(\text{venue}, \text{year})$ trên tập \textit{window eligible} đối với $S_{\text{window\_strict}}$ và $S_{\text{seminal\_cohort\_strict}}$.}
  \label{tab:gold_t3_strata}
  \scriptsize
  \begin{tabular}{@{}llrrrrrrr@{}}
    \toprule
    \textbf{Venue} & \textbf{Năm} & \textbf{Oral/Spot.} & \textbf{Poster} & \textbf{AUC ($S_{\text{win}}$)} & \textbf{95\% CI ($S_{\text{win}}$)} & \textbf{$p_{\text{Holm}}$ ($S_{\text{win}}$)} & \textbf{$p_{\text{FDR}}$ ($S_{\text{win}}$)} & \textbf{AUC ($S_{\text{coh}}$)} \\
    \midrule
""")
    coh_strata = {(r["venue"], r["year"]): r for r in gold["tier3_window_eligible"]["by_score"]["S_seminal_cohort_strict"]["strata"]}
    for r in gold["tier3_window_eligible"]["by_score"]["S_window_strict"]["strata"]:
        cs_r = coh_strata.get((r["venue"], r["year"]), {})
        parts.append(
            f"    {_tex_escape(r['venue'])} & {int(r['year'])} & {int(r['n_pos'])} & {int(r['n_neg'])} & "
            f"{r['roc_auc']:.4f} & [{r['ci95'][0]:.4f}, {r['ci95'][1]:.4f}] & "
            f"{r['p_holm']:.2e} & {r['p_fdr_bh']:.2e} & {cs_r.get('roc_auc', float('nan')):.4f} \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\noindent\textbf{Diễn giải trung thực kết quả chuẩn vàng:}
\begin{itemize}[leftmargin=*]
  \item \textbf{Tầng 1 (ToT):} Hội đồng giải thưởng Test-of-Time xét mạnh đến mức độ ảnh hưởng trích dẫn, nên \texttt{pagerank} ($R@500 = 0.783$) và \texttt{in\_degree} đạt kết quả tương đương hoặc cao hơn nhẹ so với $S_{\text{seminal}}$ ($R@500 = 0.674$, median percentile $99.70$). Tầng 1 đóng vai trò kiểm tra độ hợp lý (\textit{sanity check}).
  \item \textbf{Tầng 2 (Best Paper):} Phản ánh \textit{chất lượng được công nhận sớm lúc xuất bản}, không đồng nghĩa tuyệt đối với tính nền tảng về sau; độ tách biệt ổn định ở mức median $79.62$--$83.11$ trong từng năm.
  \item \textbf{Tầng 3 (Oral/Spotlight vs. Poster):} Nhãn Oral tạo lợi thế phơi bày (\textit{visibility bias}) khiến bài nhận thêm trích dẫn, do đó AUC ($0.583$--$0.608$) phản ánh cả hiệu ứng phơi bày lẫn chất lượng công trình. Với $7{,}566$--$10{,}053$ mẫu, $p$-value nhỏ là tất yếu nên kết luận dựa trên kích thước hiệu ứng ROC-AUC kèm 95\% CI.
\end{itemize}

\section{Phân tích Độ nhạy, Hạn chế và Các Hạng mục Tiếp theo (Mục 5.3 \& 5.5)}
\label{sec:sensitivity_limitations}

Bảng~\ref{tab:sensitivity} tóm tắt phân tích độ nhạy khi thay đổi số cụm $k \in \{10, 20, 30, 40\}$, trọng số $w_{\text{auth}} \in \{0.3, 0.5, 0.7\}$, và cắt bỏ luân phiên hai thành phần nền tảng (\texttt{desc\_3hop} và \texttt{credit\_evidence}).

\begin{table}[htbp]
  \centering
  \caption{Phân tích độ nhạy theo $k$, $w_{\text{auth}}$ và thành phần \texttt{desc\_3hop} vs. \texttt{credit\_evidence}.}
  \label{tab:sensitivity}
  \scriptsize
  \begin{tabular}{@{}llrrrrrr@{}}
    \toprule
    \textbf{Trục thử nghiệm} & \textbf{Cấu hình} & \textbf{\% \texttt{year\_x\_cluster}} & $\boldsymbol{\rho_{\text{year}}(\text{coh})}$ & \textbf{T1 Med (coh)} & \textbf{T2 Med (win)} & \textbf{T3 AUC (win)} \\
    \midrule
""")
    for r in sens["k_sensitivity"]:
        parts.append(
            f"    Số cụm $k$ & $k={r['k_init']}$ (sil={r['silhouette_cosine']:.3f}) & {100.0*r['pct_year_x_cluster']:.1f}\\% & "
            f"{r['rho_year_cohort']:+.4f} & {r['t1_med_pct_cohort']:.2f} & {r['t2_med_pct_window']:.2f} & {r['t3_macro_auc_window']:.4f} \\\\\n"
        )
    for r in sens["w_auth_sensitivity"]:
        parts.append(
            f"    Trọng số $w_{{\\text{{auth}}}}$ & $w_{{\\text{{auth}}}} = {r['w_auth']:.1f}$ & 98.2\\% & "
            f"{r['rho_year_cohort']:+.4f} & {r['t1_med_pct_cohort']:.2f} & {r['t2_med_pct_window']:.2f} & {r['t3_macro_auc_window']:.4f} \\\\\n"
        )
    for r in sens["foundation_signal_ablation"]:
        parts.append(
            f"    Ablation F & {_tex_escape(r['variant'])} & 98.2\\% & "
            f"{r['rho_year_cohort']:+.4f} & {r['t1_med_pct_cohort']:.2f} & {r['t2_med_pct_window']:.2f} & {r['t3_macro_auc_window']:.4f} \\\\\n"
        )
    parts.append(r"""    \bottomrule
  \end{tabular}
\end{table}

\subsection{Hạn chế Đã biết (Số liệu Thực đo)}
\begin{enumerate}[leftmargin=*]
  \item \textbf{Phân cụm ngữ nghĩa:} \texttt{silhouette\_cosine} $= """ + _fmt_float(cq.get("silhouette_cosine"), 4) + r"""$ (thấp do các chủ đề AI chồng lấn tự nhiên) và dùng \texttt{tfidf\_svd} thay cho SPECTER. Tại $k=40$, tỷ lệ cohort mức \texttt{year\_x\_cluster} giảm xuống $94.9\%$ ($<95\%$), củng cố lựa chọn $k=20$ ($98.2\%$).
  \item \textbf{Thiên kiến chỉ số thành phần:} \texttt{k\_core} có $\rho(\text{year}) = +0.3161$ và đạt trần $40$; \texttt{breadth} có $\rho(\text{year}) = -0.1742$ (và tương quan yếu với các chỉ số quyền lực, $\rho(\text{in\_degree}, \text{breadth}) = 0.02$); \texttt{desc\_3hop} $= 0$ ở """ + _fmt_float(pct_desc0, 2) + r"""\% bài \textit{eligible}.
  \item \textbf{Chuẩn hóa cohort:} $\rho(\text{year})$ của $S_{\text{seminal\_cohort\_strict}}$ bằng $""" + _fmt_signed(diag["age_bias_rho"].get("S_seminal_cohort_strict"), 4) + r"""$ là hệ quả trực tiếp của phép xếp hạng theo nhóm năm--cụm.
  \item \textbf{Phạm vi đồ thị:} Bậc vào chỉ đếm trích dẫn nội bộ trong 8 hội nghị/tạp chí; năm 2026 bị loại khỏi bản chốt do thiếu dữ liệu cuối năm.
\end{enumerate}

\subsection{Các Việc Nhóm Cần Bổ sung Thủ công}
\begin{itemize}[leftmargin=*]
  \item \textbf{Chấm tay 210 cạnh Audit:} Đã đóng băng tại \texttt{audit/edge\_audit\_sample.csv}; khi chấm xong chạy \texttt{audit/eval\_f3\_edge\_audit.py} để kiểm chứng luật \textit{strong edge} (kèm Wilson CI, Fisher test và Cohen's $\kappa$).
  \item \textbf{Chấm độ chính xác tên cụm:} Hai thành viên chốt 20 tên cụm cuối và điền cột \texttt{matches\_cluster\_name} trên 400 mẫu trong \texttt{cluster\_name\_validation\_sample.csv}.
  \item \textbf{Nguồn dữ liệu \& Tài liệu tham khảo:} Nhóm bổ sung mô tả chi tiết quá trình crawl Semantic Scholar / OpenAlex và danh sách \texttt{.bib} vào báo cáo tổng hợp.
\end{itemize}

\end{document}
""")
    return "".join(parts)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate F3 Vietnamese LaTeX report")
    parser.add_argument("--pkg-dir", default="artifacts/f3_final_2026-12-13")
    parser.add_argument("--out-pkg-tex", default="artifacts/f3_final_2026-12-13/f3_report.tex")
    parser.add_argument("--out-report-tex", default="report/f3_final_report.tex")
    args = parser.parse_args()

    pkg_dir = Path(args.pkg_dir)
    tex_pkg = build_tex(pkg_dir, fig_prefix="figures/")
    Path(args.out_pkg_tex).write_text(tex_pkg, encoding="utf-8")

    tex_rep = build_tex(pkg_dir, fig_prefix="../artifacts/f3_final_2026-12-13/figures/")
    Path(args.out_report_tex).write_text(tex_rep, encoding="utf-8")
    print(f"Generated LaTeX reports:\n  {args.out_pkg_tex}\n  {args.out_report_tex}")


if __name__ == "__main__":
    main()
