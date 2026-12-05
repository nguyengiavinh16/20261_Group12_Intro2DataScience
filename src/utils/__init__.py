"""
================================================================================
VAI TRÒ TRONG DỰ ÁN:
    Tệp đánh dấu thư mục `src/utils/` là một gói con chứa các công cụ dùng chung.

FILE NÀY LÀM GÌ? (Giải thích cho học sinh cấp 3):
    Trong một dự án lớn gồm 6 phần (F0 đến F5), nhiều phần đều cần làm những việc
    giống nhau (như đọc file cấu hình, dọn dẹp chữ viết, tính toán trên mạng lưới).
    Thay vì viết đi viết lại cùng một đoạn code ở 6 chỗ khác nhau, ta gom các
    công cụ đó vào hộp `src/utils/` và dùng file `__init__.py` này để Python nhận ra
    đây là hộp "đồ nghề dùng chung".

ĐẦU VÀO (Input):
    Không có đầu vào trực tiếp.

CÁCH HOẠT ĐỘNG TỪNG BƯỚC:
    1. Đánh dấu `src/utils` là Python sub-package.
    2. Xuất sẵn tên các mô-đun con (`config_loader`, `text_utils`, `graph_utils`,
       `eval_utils`) để dễ gọi.

ĐẦU RA (Output):
    Giúp các mô-đun F0–F5 import tiện ích nhanh chóng.
================================================================================
"""

from . import config_loader, eval_utils, graph_utils, text_utils

__all__ = ["config_loader", "text_utils", "graph_utils", "eval_utils"]
