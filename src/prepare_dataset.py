"""
prepare_dataset.py
------------------
Đọc file esc50.csv, lọc 6 class yêu cầu,
tạo thư mục dataset và copy file audio vào đúng vị trí.

Cách dùng:
    python src/prepare_dataset.py \
        --esc50_dir /path/to/ESC-50 \
        [--dataset_dir ./dataset]
"""

import os
import sys
import shutil
import argparse
import pandas as pd

# Thêm thư mục gốc vào sys.path để import utils
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    setup_logger,
    ensure_dir,
    TARGET_CLASSES,
    ESC50_CLASS_MAP,
    DATASET_DIR,
)

logger = setup_logger("prepare_dataset")


# ─────────────────────────────────────────────
# Hàm chính
# ─────────────────────────────────────────────

def create_class_folders(dataset_dir: str) -> None:
    """
    Tạo thư mục cho từng class trong dataset.

    Args:
        dataset_dir: Thư mục gốc của dataset
    """
    logger.info("Tạo thư mục cho các class...")
    for cls in TARGET_CLASSES:
        folder = os.path.join(dataset_dir, cls)
        ensure_dir(folder)
        logger.info(f"  ✓ {folder}")


def load_esc50_metadata(esc50_dir: str) -> pd.DataFrame:
    """
    Đọc file esc50.csv và trả về DataFrame.

    Args:
        esc50_dir: Thư mục gốc của ESC-50

    Returns:
        pd.DataFrame: DataFrame chứa metadata

    Raises:
        FileNotFoundError: Nếu esc50.csv không tồn tại
    """
    csv_path = os.path.join(esc50_dir, "meta", "esc50.csv")

    if not os.path.isfile(csv_path):
        raise FileNotFoundError(
            f"Không tìm thấy file metadata: {csv_path}\n"
            f"Hãy chắc chắn rằng ESC-50 đã được giải nén đúng cách."
        )

    logger.info(f"Đọc metadata từ: {csv_path}")
    df = pd.read_csv(csv_path)
    logger.info(f"  Tổng số file trong ESC-50: {len(df)}")
    return df


def filter_target_classes(df: pd.DataFrame) -> pd.DataFrame:
    """
    Lọc chỉ giữ lại các hàng thuộc 6 class mục tiêu.

    Args:
        df: DataFrame metadata gốc

    Returns:
        pd.DataFrame: DataFrame đã lọc
    """
    # Các tên class trong ESC-50 cần tìm
    esc50_names = list(ESC50_CLASS_MAP.keys())

    # Chuẩn hoá cột category (chữ thường, thay khoảng trắng bằng _)
    df["category_normalized"] = (
        df["category"]
        .str.lower()
        .str.replace(" ", "_")
        .str.replace("-", "_")
    )

    filtered = df[df["category_normalized"].isin(esc50_names)].copy()

    logger.info(f"Số file sau khi lọc 6 class: {len(filtered)}")

    # Cảnh báo nếu class nào không có file
    found_classes = set(filtered["category_normalized"].unique())
    for cls in TARGET_CLASSES:
        if cls not in found_classes:
            logger.warning(
                f"⚠ Class '{cls}' không tìm thấy trong ESC-50! "
                f"Thư mục sẽ được tạo nhưng để trống."
            )

    return filtered


def copy_audio_files(
    df: pd.DataFrame,
    esc50_dir: str,
    dataset_dir: str,
) -> dict:
    """
    Copy file audio vào đúng thư mục class.

    Args:
        df: DataFrame đã lọc
        esc50_dir: Thư mục gốc ESC-50
        dataset_dir: Thư mục đích

    Returns:
        dict: Thống kê số file mỗi class
    """
    audio_src_dir = os.path.join(esc50_dir, "audio")
    stats = {cls: 0 for cls in TARGET_CLASSES}

    logger.info("Bắt đầu copy file audio...")

    for _, row in df.iterrows():
        filename    = row["filename"]
        cat_norm    = row["category_normalized"]
        target_cls  = ESC50_CLASS_MAP.get(cat_norm)

        if target_cls is None:
            # Không nằm trong mapping → bỏ qua
            continue

        src_path = os.path.join(audio_src_dir, filename)
        dst_path = os.path.join(dataset_dir, target_cls, filename)

        if not os.path.isfile(src_path):
            logger.warning(f"  File không tồn tại, bỏ qua: {src_path}")
            continue

        shutil.copy2(src_path, dst_path)
        stats[target_cls] += 1

    return stats


def print_dataset_stats(stats: dict) -> None:
    """
    In thống kê số lượng file mỗi class ra console.

    Args:
        stats: Dict {class_name: count}
    """
    logger.info("=" * 45)
    logger.info("THỐNG KÊ DATASET")
    logger.info("=" * 45)
    total = 0
    for cls, count in stats.items():
        logger.info(f"  {cls:<22}: {count:>4} files")
        total += count
    logger.info("-" * 45)
    logger.info(f"  {'TỔNG CỘNG':<22}: {total:>4} files")
    logger.info("=" * 45)


def prepare_dataset(esc50_dir: str, dataset_dir: str = DATASET_DIR) -> None:
    """
    Hàm pipeline chính: tạo dataset từ ESC-50.

    Args:
        esc50_dir: Đường dẫn đến thư mục ESC-50 đã giải nén
        dataset_dir: Đường dẫn thư mục dataset của project
    """
    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║     BƯỚC 1: CHUẨN BỊ DATASET            ║")
    logger.info("╚══════════════════════════════════════════╝")

    # 1. Tạo thư mục
    create_class_folders(dataset_dir)

    # 2. Đọc metadata
    df = load_esc50_metadata(esc50_dir)

    # 3. Lọc class mục tiêu
    df_filtered = filter_target_classes(df)

    # 4. Copy file
    stats = copy_audio_files(df_filtered, esc50_dir, dataset_dir)

    # 5. In thống kê
    print_dataset_stats(stats)

    logger.info("✓ Chuẩn bị dataset hoàn tất!\n")


# ─────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Chuẩn bị dataset từ ESC-50 cho bài toán phân loại âm thanh"
    )
    parser.add_argument(
        "--esc50_dir",
        type=str,
        required=True,
        help="Đường dẫn đến thư mục ESC-50 (chứa audio/ và meta/)",
    )
    parser.add_argument(
        "--dataset_dir",
        type=str,
        default=DATASET_DIR,
        help=f"Thư mục đích chứa dataset (mặc định: {DATASET_DIR})",
    )
    args = parser.parse_args()

    prepare_dataset(
        esc50_dir=args.esc50_dir,
        dataset_dir=args.dataset_dir,
    )