"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Nhạc trưởng điều phối toàn bộ hệ thống" (CLI Runner chạy F0 -> F1 -> F3 -> F2 -> F4 -> F5).

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Dự án của chúng ta có 6 mô-đun nối tiếp và phụ thuộc lẫn nhau:
    F0 (Sơ chế) -> F1 (Phân loại cạnh/node) -> F3 (Chấm điểm nền tảng theo thời gian)
    -> chạy song song F2 (Đường đi tiến hóa), F4 (Gợi ý bản nháp), và F5 (Hỏi đáp RAG).
    Thay vì phải nhớ lệnh gọi từng file một, bạn chỉ cần gọi file `run_pipeline.py`
    này và chọn chạy một giai đoạn (`--stage f0`) hoặc chạy hết toàn bộ (`--stage all`).

ĐẦU VÀO (Input):
    - `--config`: đường dẫn tệp cấu hình (mặc định `configs/config.yaml`).
    - `--stage`: chọn `f0`, `f1`, `f3`, `f2`, `f4`, `f5`, hoặc `all`.
    - `--limit`: (tùy chọn) giới hạn số dòng JSONL ở F0 để chạy thử nghiệm nhanh.

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Đọc cấu hình từ `configs/config.yaml`.
    2. Gọi đúng thứ tự phụ thuộc: F0 -> F1 -> F3 -> F2 -> F4 -> F5.
    3. Tổng hợp báo cáo trạng thái vào `artifacts/pipeline_summary.json`.

ĐẦU RA (Output):
    - Tạo toàn bộ file trung gian trong `data/processed/` và báo cáo trong `artifacts/`.

CÁCH CHẠY NHANH:
    python -m src.run_pipeline --config configs/config.yaml --stage all
    python -m src.run_pipeline --config configs/config.yaml --stage all --limit 1000
================================================================================
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, Optional

from src.f0_preprocess import run_f0_pipeline
from src.f1_salience_roles import run_f1_pipeline
from src.f2_lineage_dag import run_f2_pipeline
from src.f3_foundational import run_f3_pipeline
from src.f4_draft_recommend import run_f4_pipeline
from src.f5_graph_rag import run_f5_pipeline
from src.utils.config_loader import ensure_dirs, load_config, setup_logging

LOGGER = setup_logging()


def run_stages(cfg: Dict[str, Any], stage: str = "all", limit: Optional[int] = None) -> Dict[str, Any]:
    """Điều phối chạy từng mô-đun hoặc toàn bộ pipeline F0->F1->F3->F2->F4->F5."""
    ensure_dirs(cfg)
    results: Dict[str, Any] = {}
    order = ["f0", "f1", "f3", "f2", "f4", "f5"] if stage == "all" else [stage]

    for st in order:
        LOGGER.info("========== BẮT ĐẦU GIAI ĐOẠN %s ==========", st.upper())
        if st == "f0":
            results["f0"] = run_f0_pipeline(cfg, limit=limit)
        elif st == "f1":
            results["f1"] = run_f1_pipeline(cfg)
        elif st == "f3":
            results["f3"] = run_f3_pipeline(cfg)
        elif st == "f2":
            results["f2"] = run_f2_pipeline(cfg)
        elif st == "f4":
            results["f4"] = run_f4_pipeline(cfg)
        elif st == "f5":
            results["f5"] = run_f5_pipeline(cfg)
        else:
            raise ValueError(f"Giai đoạn không hợp lệ: {st}")

    artifacts_dir = Path(cfg["resolved_paths"]["artifacts_dir"])
    with open(artifacts_dir / "pipeline_summary.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    LOGGER.info("Đã hoàn thành pipeline (%s).", ",".join(order))
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Chạy Pipeline Citation Graph ML & Graph-RAG (F0–F5)")
    parser.add_argument("--config", default="configs/config.yaml", help="Đường dẫn tới file config.yaml")
    parser.add_argument(
        "--stage",
        default="all",
        choices=["f0", "f1", "f3", "f2", "f4", "f5", "all"],
        help="Chọn mô-đun muốn chạy",
    )
    parser.add_argument("--limit", type=int, default=None, help="Giới hạn số dòng đọc từ raw JSONL ở F0")
    args = parser.parse_args()

    cfg = load_config(args.config)
    run_stages(cfg, stage=args.stage, limit=args.limit)


if __name__ == "__main__":
    main()
