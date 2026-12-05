"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    "Người quản lý bản thiết lập" (Config Loader) dùng chung cho toàn bộ dự án F0–F5.

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Trong dự án này có rất nhiều con số quan trọng như: mốc năm cắt dữ liệu
    (2021, 2023, 2026), đường dẫn tới file dữ liệu, hay số lượng bài báo cần lấy.
    Thay vì giấu các con số này rải rác trong từng file code (rất dễ quên và sửa
    nhầm), tất cả được ghi vào 1 file duy nhất là `configs/config.yaml`.
    File này đóng vai trò như "người đọc bảng nội quy" — giúp mọi mô-đun lấy đúng
    đường dẫn thư mục, tạo thư mục lưu kết quả nếu chưa có, và khóa số ngẫu nhiên
    (seed) để hôm nay chạy và ngày mai chạy đều ra cùng một kết quả giống hệt nhau.

ĐẦU VÀO (Input):
    - Đường dẫn tới file cấu hình YAML (mặc định: `configs/config.yaml`).

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Đọc file YAML thành một từ điển (dictionary) Python.
    2. Ghép đường dẫn tương đối với thư mục gốc dự án để chạy ở đâu cũng tìm đúng file.
    3. Tự động tạo các thư mục đầu ra (`data/processed`, `artifacts`) nếu chưa có.
    4. Cố định `random` và `numpy.random` theo `seed` để tái lập kết quả.

ĐẦU RA (Output):
    - Trả về cấu hình dạng `dict` cùng các đường dẫn tuyệt đối sẵn sàng sử dụng.
================================================================================
"""

from __future__ import annotations

import logging
import os
import random
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import yaml

LOGGER = logging.getLogger("citation_graph")


def setup_logging(level: int = logging.INFO) -> logging.Logger:
    """Thiết lập định dạng log rõ ràng, dễ theo dõi tiến trình."""
    if not logging.getLogger().handlers:
        logging.basicConfig(
            level=level,
            format="[%(asctime)s] %(levelname)s - %(message)s",
            datefmt="%H:%M:%S",
        )
    return LOGGER


def get_project_root() -> Path:
    """Trả về đường dẫn thư mục gốc của dự án."""
    return Path(__file__).resolve().parents[2]


def resolve_path(path_str: str | Path, project_root: Optional[Path] = None) -> Path:
    """Chuyển đường dẫn tương đối thành đường dẫn tuyệt đối dựa theo gốc dự án."""
    root = project_root or get_project_root()
    p = Path(path_str)
    return p if p.is_absolute() else (root / p).resolve()


def load_config(config_path: str | Path = "configs/config.yaml") -> Dict[str, Any]:
    """Đọc file cấu hình YAML và chuẩn hóa các đường dẫn quan trọng."""
    root = get_project_root()
    cfg_file = resolve_path(config_path, root)
    with open(cfg_file, "r", encoding="utf-8") as f:
        cfg: Dict[str, Any] = yaml.safe_load(f)

    cfg["_project_root"] = str(root)
    paths = cfg.get("paths", {})
    resolved_paths: Dict[str, Optional[str]] = {}
    for k, v in paths.items():
        if v is None:
            resolved_paths[k] = None
        else:
            resolved_paths[k] = str(resolve_path(v, root))
    cfg["resolved_paths"] = resolved_paths
    return cfg


def ensure_dirs(cfg: Dict[str, Any]) -> None:
    """Tạo sẵn các thư mục chứa dữ liệu đã xử lý và báo cáo nếu chưa tồn tại."""
    rpaths = cfg.get("resolved_paths", {})
    for key in ("processed_dir", "ground_truth_dir", "artifacts_dir"):
        p = rpaths.get(key)
        if p:
            os.makedirs(p, exist_ok=True)


def set_seed(seed: int = 42) -> None:
    """Khóa hạt giống ngẫu nhiên để kết quả chạy lại luôn giống nhau."""
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
