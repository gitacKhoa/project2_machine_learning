"""
main.py
-------
Entry point cho toàn bộ pipeline phân loại âm thanh môi trường / con người.

Pipeline:
  Bước 1 → Chuẩn bị dataset  (prepare_dataset)
  Bước 2 → Tiền xử lý        (preprocess  — tích hợp trong extract_features)
  Bước 3 → Trích xuất đặc trưng (extract_features — MFCC + ZCR + RMS + Chroma...)
  Bước 4 → Train SVM          (train_model — GridSearchCV + Pipeline)
  Bước 5 → Đánh giá           (evaluate_model — accuracy, F1, confusion matrix)

Cách dùng:
    # Chạy toàn bộ pipeline từ đầu
    python main.py --esc50_dir /path/to/ESC-50

    # Bỏ qua bước chuẩn bị dataset (dataset/ đã có sẵn)
    python main.py --skip_prepare

    # Bỏ qua prepare + extract (features.csv đã có)
    python main.py --skip_prepare --skip_extract

    # Chỉ train lại (bỏ qua prepare, extract, evaluate)
    python main.py --skip_prepare --skip_extract --skip_evaluate

    # Dự đoán một file audio sau khi đã train
    python main.py --predict /path/to/audio.wav
    python main.py --predict /path/to/audio.wav --top_k 3
"""

import os
import sys
import argparse
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.utils import (
    setup_logger,
    ensure_dir,
    DATASET_DIR,
    MODELS_DIR,
    OUTPUTS_DIR,
    FEATURES_CSV,
    MODEL_PATH,
    ENCODER_PATH,
    N_MFCC,
    DURATION,
    TEST_SIZE,
    RANDOM_STATE,
)

logger = setup_logger("main")


# ─────────────────────────────────────────────
# Banner
# ─────────────────────────────────────────────

BANNER = r"""
╔══════════════════════════════════════════════════════════╗
║                                                          ║
║   Environmental / Human Sound Classification             ║
║   Dataset   : ESC-50 (6 classes)                         ║
║   Features  : MFCC + ZCR + RMS + Chroma (~65 dims)       ║
║   Classifier: SVM (RBF kernel + GridSearchCV)            ║
║                                                          ║
╚══════════════════════════════════════════════════════════╝
"""


# ─────────────────────────────────────────────
# Khởi tạo thư mục
# ─────────────────────────────────────────────

def init_directories() -> None:
    """Tạo các thư mục cần thiết nếu chưa tồn tại."""
    for d in [DATASET_DIR, MODELS_DIR, OUTPUTS_DIR]:
        ensure_dir(d)
    logger.info("✓ Thư mục project sẵn sàng.")


# ─────────────────────────────────────────────
# Bước 1: Chuẩn bị dataset
# ─────────────────────────────────────────────

def step_prepare(esc50_dir: str) -> None:
    """
    Đọc ESC-50, lọc 6 class mục tiêu, copy file audio vào dataset/.

    Args:
        esc50_dir: Thư mục gốc của ESC-50 (chứa audio/ và meta/)
    """
    from src.prepare_dataset import prepare_dataset
    prepare_dataset(esc50_dir=esc50_dir, dataset_dir=DATASET_DIR)


# ─────────────────────────────────────────────
# Bước 2 + 3: Tiền xử lý + Trích xuất đặc trưng
# ─────────────────────────────────────────────

def step_extract() -> None:
    """
    Với mỗi file audio:
      preprocess (mono → resample → normalize → trim → fix_length)
      → trích xuất vector đặc trưng ~65 chiều
         (MFCC mean/std/delta + ZCR + RMS + Spectral Centroid/Rolloff + Chroma)
      → lưu features.csv

    Đồng thời tạo MFCC visualization cho mẫu đại diện mỗi class.
    """
    from src.extract_features import extract_and_save
    extract_and_save(
        dataset_dir=DATASET_DIR,
        features_path=FEATURES_CSV,
        outputs_dir=OUTPUTS_DIR,
        n_mfcc=N_MFCC,
        duration=DURATION,
    )


# ─────────────────────────────────────────────
# Bước 4: Train model
# ─────────────────────────────────────────────

def step_train() -> tuple:
    """
    Load features.csv → chia train/test (stratified) →
    GridSearchCV (C, gamma) → SVM Pipeline (StandardScaler + SVC) → lưu model.

    Returns:
        tuple: (model, label_encoder, X_test, y_test)
    """
    from src.train_model import train_and_save
    return train_and_save(
        features_path=FEATURES_CSV,
        model_path=MODEL_PATH,
        encoder_path=ENCODER_PATH,
        n_mfcc=N_MFCC,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )


# ─────────────────────────────────────────────
# Bước 5: Đánh giá model
# ─────────────────────────────────────────────

def step_evaluate() -> dict:
    """
    Load model + test set →
    tính accuracy, precision, recall, F1-score, confusion matrix →
    lưu confusion_matrix.png, accuracy.txt, classification_report.txt vào outputs/.

    Returns:
        dict chứa kết quả đánh giá (accuracy, confusion_matrix, report, ...)
    """
    from src.evaluate_model import evaluate_and_save
    return evaluate_and_save(
        features_path=FEATURES_CSV,
        model_path=MODEL_PATH,
        encoder_path=ENCODER_PATH,
        outputs_dir=OUTPUTS_DIR,
        n_mfcc=N_MFCC,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )


# ─────────────────────────────────────────────
# Dự đoán một file audio
# ─────────────────────────────────────────────

def step_predict(audio_path: str, top_k: int = 1) -> None:
    """
    Dự đoán nhãn cho một file audio và in kết quả ra console.

    Args:
        audio_path: Đường dẫn file .wav cần dự đoán
        top_k: Số nhãn top-k muốn hiển thị (mặc định 1)
    """
    if top_k > 1:
        from src.predict import predict_top_k
        results = predict_top_k(
            audio_path=audio_path,
            top_k=top_k,
            model_path=MODEL_PATH,
            encoder_path=ENCODER_PATH,
        )
        print(f"\nTop-{top_k} dự đoán cho: {audio_path}")
        for i, r in enumerate(results, 1):
            print(f"  {i}. {r['label']:<22} ({r['confidence']*100:.2f}%)")
    else:
        from src.predict import predict_single
        result = predict_single(
            audio_path=audio_path,
            model_path=MODEL_PATH,
            encoder_path=ENCODER_PATH,
        )
        print(f"\nKết quả: {result['label']}  ({result['confidence']*100:.2f}%)")


# ─────────────────────────────────────────────
# Pipeline tổng
# ─────────────────────────────────────────────

def run_pipeline(
    esc50_dir: str | None = None,
    skip_prepare: bool = False,
    skip_extract: bool = False,
    skip_train: bool = False,
    skip_evaluate: bool = False,
) -> None:
    """
    Chạy toàn bộ pipeline end-to-end: prepare → extract → train → evaluate.

    Args:
        esc50_dir: Thư mục ESC-50 (bắt buộc nếu skip_prepare=False)
        skip_prepare: Bỏ qua bước chuẩn bị dataset
        skip_extract: Bỏ qua bước trích xuất đặc trưng
        skip_train: Bỏ qua bước train model
        skip_evaluate: Bỏ qua bước đánh giá
    """
    print(BANNER)
    t_start = time.time()
    init_directories()

    # ── Bước 1: Chuẩn bị dataset ────────────────────────────────────
    if skip_prepare:
        logger.info("[ Bước 1 ] BỎ QUA chuẩn bị dataset (--skip_prepare)")
        if not os.path.isdir(DATASET_DIR) or not os.listdir(DATASET_DIR):
            raise FileNotFoundError(
                f"Thư mục dataset trống hoặc không tồn tại: {DATASET_DIR}\n"
                "Bỏ --skip_prepare và truyền --esc50_dir để chuẩn bị dataset."
            )
    else:
        if not esc50_dir:
            raise ValueError(
                "Cần truyền --esc50_dir khi không dùng --skip_prepare.\n"
                "Ví dụ: python main.py --esc50_dir /path/to/ESC-50"
            )
        logger.info("[ Bước 1 ] Chuẩn bị dataset...")
        step_prepare(esc50_dir)

    # ── Bước 2 + 3: Tiền xử lý + Trích xuất đặc trưng ──────────────
    if skip_extract:
        logger.info("[ Bước 3 ] BỎ QUA trích xuất đặc trưng (--skip_extract)")
        if not os.path.isfile(FEATURES_CSV):
            raise FileNotFoundError(
                f"Không tìm thấy file đặc trưng: {FEATURES_CSV}\n"
                "Bỏ --skip_extract để trích xuất lại từ dataset."
            )
    else:
        logger.info("[ Bước 2-3 ] Tiền xử lý + trích xuất đặc trưng (~65 dims)...")
        step_extract()

    # ── Bước 4: Train model ──────────────────────────────────────────
    if skip_train:
        logger.info("[ Bước 4 ] BỎ QUA train model (--skip_train)")
        if not os.path.isfile(MODEL_PATH):
            raise FileNotFoundError(
                f"Không tìm thấy model: {MODEL_PATH}\n"
                "Bỏ --skip_train để train lại."
            )
    else:
        logger.info("[ Bước 4 ] Train SVM (GridSearchCV — có thể mất vài phút)...")
        step_train()

    # ── Bước 5: Đánh giá ────────────────────────────────────────────
    if skip_evaluate:
        logger.info("[ Bước 5 ] BỎ QUA đánh giá (--skip_evaluate)")
    else:
        logger.info("[ Bước 5 ] Đánh giá model trên tập test...")
        results = step_evaluate()
        logger.info(
            f"\n{'='*55}\n"
            f"  ACCURACY CUỐI CÙNG: {results['accuracy']*100:.2f}%\n"
            f"{'='*55}"
        )

    # ── Tổng kết ────────────────────────────────────────────────────
    elapsed = time.time() - t_start
    logger.info(f"\n✓ Pipeline hoàn tất trong {elapsed:.1f} giây.")
    logger.info(f"  Kết quả  : {OUTPUTS_DIR}")
    logger.info(f"  Model    : {MODELS_DIR}\n")


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Pipeline phân loại âm thanh ESC-50 (SVM + MFCC)",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Ví dụ:
  # Chạy toàn bộ pipeline
  python main.py --esc50_dir /path/to/ESC-50

  # Bỏ qua augmentation, dùng dataset đã có
  python main.py --skip_prepare

  # Chỉ train lại (features.csv đã có)
  python main.py --skip_prepare --skip_extract

  # Dự đoán một file audio
  python main.py --predict /path/to/sound.wav
  python main.py --predict /path/to/sound.wav --top_k 3
        """,
    )

    # Pipeline flags
    parser.add_argument(
        "--esc50_dir",
        type=str,
        default=None,
        metavar="PATH",
        help="Đường dẫn thư mục ESC-50 (chứa audio/ và meta/)",
    )
    parser.add_argument(
        "--skip_prepare",
        action="store_true",
        help="Bỏ qua bước 1: chuẩn bị dataset (nếu dataset/ đã có)",
    )
    parser.add_argument(
        "--skip_extract",
        action="store_true",
        help="Bỏ qua bước 2-3: trích xuất đặc trưng (nếu features.csv đã có)",
    )
    parser.add_argument(
        "--skip_train",
        action="store_true",
        help="Bỏ qua bước 4: train model (nếu model đã có)",
    )
    parser.add_argument(
        "--skip_evaluate",
        action="store_true",
        help="Bỏ qua bước 5: đánh giá model",
    )

    # Predict mode
    parser.add_argument(
        "--predict",
        type=str,
        default=None,
        metavar="AUDIO_PATH",
        help="Chế độ dự đoán: đường dẫn file .wav cần phân loại",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=1,
        metavar="K",
        help="Hiển thị top-K nhãn có xác suất cao nhất (mặc định: 1)",
    )

    args = parser.parse_args()

    # ── Chế độ dự đoán ───────────────────────────────────────────────
    if args.predict:
        step_predict(audio_path=args.predict, top_k=args.top_k)

    # ── Chế độ pipeline ──────────────────────────────────────────────
    else:
        run_pipeline(
            esc50_dir=args.esc50_dir,
            skip_prepare=args.skip_prepare,
            skip_extract=args.skip_extract,
            skip_train=args.skip_train,
            skip_evaluate=args.skip_evaluate,
        )
