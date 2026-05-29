"""
utils.py
--------
Hằng số cấu hình toàn cục và các hàm tiện ích dùng chung
cho toàn bộ project.
"""

import os
import logging


# ─────────────────────────────────────────────
# Đường dẫn thư mục
# ─────────────────────────────────────────────

# Thư mục gốc của project (thư mục chứa src/)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATASET_DIR  = os.path.join(PROJECT_ROOT, "dataset")
MODELS_DIR   = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR  = os.path.join(PROJECT_ROOT, "outputs")

MODEL_PATH   = os.path.join(MODELS_DIR, "svm_model.pkl")
ENCODER_PATH = os.path.join(MODELS_DIR, "label_encoder.pkl")
FEATURES_CSV = os.path.join(OUTPUTS_DIR, "features.csv")


# ─────────────────────────────────────────────
# Cấu hình audio
# ─────────────────────────────────────────────

SAMPLE_RATE = 22050   # Hz — tần số lấy mẫu tiêu chuẩn của librosa
DURATION    = 5.0     # giây — độ dài cố định mỗi clip
N_MFCC      = 19      # số hệ số MFCC


# ─────────────────────────────────────────────
# Cấu hình train / test
# ─────────────────────────────────────────────

TEST_SIZE    = 0.20   # 20% dữ liệu dành cho test
RANDOM_STATE = 42     # seed để kết quả tái lập được


# ─────────────────────────────────────────────
# Mapping class
# ─────────────────────────────────────────────

# Tên class nội bộ của project (cũng là tên thư mục)
TARGET_CLASSES = [
    "sneezing",
    "breathing",
    "coughing",
    "laughing",
    "snoring",
    "drinking_sipping",
]

# Map từ tên category trong esc50.csv → tên class nội bộ
# Key: category đã normalize (lower, replace space/dash → _)
ESC50_CLASS_MAP = {
    "sneezing":          "sneezing",
    "breathing":         "breathing",
    "coughing":          "coughing",
    "laughing":          "laughing",
    "snoring":           "snoring",
    "drinking_sipping":  "drinking_sipping",
    # ESC-50 đôi khi dùng "drinking" hoặc "sipping" riêng
    "drinking":          "drinking_sipping",
    "sipping":           "drinking_sipping",
}


# ─────────────────────────────────────────────
# Logger
# ─────────────────────────────────────────────

def setup_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Tạo logger với format đẹp, in ra console.

    Args:
        name: Tên module (hiển thị trong log)
        level: Mức log (mặc định INFO)

    Returns:
        logging.Logger
    """
    logger = logging.getLogger(name)

    # Tránh tạo handler trùng lặp nếu gọi nhiều lần
    if logger.handlers:
        return logger

    logger.setLevel(level)

    handler = logging.StreamHandler()
    handler.setLevel(level)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(name)-18s | %(levelname)-7s | %(message)s",
        datefmt="%H:%M:%S",
    )
    handler.setFormatter(formatter)
    logger.addHandler(handler)

    return logger


# ─────────────────────────────────────────────
# Tiện ích file
# ─────────────────────────────────────────────

def ensure_dir(path: str) -> None:
    """
    Tạo thư mục (và các thư mục cha) nếu chưa tồn tại.

    Args:
        path: Đường dẫn thư mục cần tạo
    """
    if path and not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)