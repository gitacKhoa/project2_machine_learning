"""
predict.py
----------
Dự đoán loại âm thanh cho một file audio bất kỳ.
Load model đã train, trích xuất MFCC, trả về nhãn + xác suất.

Cách dùng:
    python src/predict.py --audio_path /path/to/audio.wav
    python src/predict.py --audio_path /path/to/audio.wav --top_k 3
"""

import os
import sys
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    setup_logger,
    MODEL_PATH,
    ENCODER_PATH,
    SAMPLE_RATE,
    N_MFCC,
    DURATION,
)
from src.preprocess import preprocess_audio
from src.extract_features import extract_mfcc
from src.train_model import load_model

logger = setup_logger("predict")


# ─────────────────────────────────────────────
# Hàm dự đoán
# ─────────────────────────────────────────────

def predict_single(
    audio_path: str,
    model_path: str = MODEL_PATH,
    encoder_path: str = ENCODER_PATH,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    duration: float = DURATION,
) -> dict:
    """
    Dự đoán nhãn cho một file audio.

    Pipeline:
    1. Load & tiền xử lý audio
    2. Trích xuất MFCC
    3. Dự đoán bằng SVM
    4. Trả về nhãn và xác suất

    Args:
        audio_path: Đường dẫn file audio (.wav)
        model_path: Đường dẫn model đã lưu
        encoder_path: Đường dẫn label encoder
        sample_rate: Sample rate
        n_mfcc: Số MFCC
        duration: Độ dài clip (giây)

    Returns:
        dict: {
            "label": tên class dự đoán (str),
            "confidence": xác suất cao nhất (float),
            "probabilities": {class: prob} cho tất cả class,
            "audio_path": đường dẫn file
        }

    Raises:
        FileNotFoundError: File audio hoặc model không tồn tại
        RuntimeError: File audio không đọc được
    """
    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║     DỰ ĐOÁN ÂM THANH                    ║")
    logger.info("╚══════════════════════════════════════════╝")

    # ── 1. Kiểm tra file ───────────────────────
    if not os.path.isfile(audio_path):
        raise FileNotFoundError(f"Không tìm thấy file audio: {audio_path}")

    logger.info(f"  File  : {audio_path}")

    # ── 2. Load model ──────────────────────────
    model, le = load_model(model_path, encoder_path)
    logger.info(f"  Model : {model_path}")
    logger.info(f"  Classes: {list(le.classes_)}")

    # ── 3. Tiền xử lý audio ───────────────────
    logger.info("Đang xử lý audio...")
    try:
        y, sr = preprocess_audio(audio_path, sample_rate, duration)
    except (FileNotFoundError, RuntimeError) as e:
        raise RuntimeError(f"Lỗi khi xử lý audio: {e}") from e

    # ── 4. Trích xuất MFCC ────────────────────
    features = extract_mfcc(y, sr, n_mfcc)          # shape (n_mfcc,)
    X = features.reshape(1, -1)                      # shape (1, n_mfcc)

    # ── 5. Dự đoán ────────────────────────────
    y_pred_enc = model.predict(X)[0]                 # số nguyên
    predicted_label = le.inverse_transform([y_pred_enc])[0]

    # Xác suất cho từng class (nếu model hỗ trợ)
    prob_dict: dict = {}
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X)[0]            # shape (n_classes,)
        prob_dict = {
            cls: float(round(prob, 4))
            for cls, prob in zip(le.classes_, probs)
        }
        confidence = float(max(probs))
    else:
        confidence = 1.0
        prob_dict = {cls: 0.0 for cls in le.classes_}
        prob_dict[predicted_label] = 1.0

    # ── 6. In kết quả ─────────────────────────
    logger.info(f"\n{'='*45}")
    logger.info(f"  KẾT QUẢ DỰ ĐOÁN")
    logger.info(f"{'='*45}")
    logger.info(f"  ► Nhãn dự đoán : {predicted_label.upper()}")
    logger.info(f"  ► Độ tin cậy   : {confidence*100:.2f}%")
    logger.info(f"\n  XÁC SUẤT TỪNG CLASS:")
    for cls, prob in sorted(prob_dict.items(), key=lambda x: -x[1]):
        bar = "█" * int(prob * 20)
        logger.info(f"    {cls:<22}: {prob*100:6.2f}%  {bar}")
    logger.info(f"{'='*45}\n")

    return {
        "label": predicted_label,
        "confidence": confidence,
        "probabilities": prob_dict,
        "audio_path": audio_path,
    }


def predict_top_k(
    audio_path: str,
    top_k: int = 3,
    model_path: str = MODEL_PATH,
    encoder_path: str = ENCODER_PATH,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    duration: float = DURATION,
) -> list:
    """
    Trả về top-k nhãn có xác suất cao nhất.

    Args:
        audio_path: Đường dẫn file audio
        top_k: Số nhãn muốn lấy
        (các args còn lại giống predict_single)

    Returns:
        list of dict: [{"label": ..., "confidence": ...}, ...]
        Sắp xếp giảm dần theo confidence.
    """
    result = predict_single(
        audio_path, model_path, encoder_path,
        sample_rate, n_mfcc, duration
    )
    probs = result["probabilities"]

    top = sorted(probs.items(), key=lambda x: -x[1])[:top_k]
    return [{"label": cls, "confidence": prob} for cls, prob in top]


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Dự đoán loại âm thanh từ file .wav"
    )
    parser.add_argument(
        "--audio_path",
        type=str,
        required=True,
        help="Đường dẫn đến file audio (.wav)",
    )
    parser.add_argument(
        "--model_path",
        type=str,
        default=MODEL_PATH,
        help=f"Đường dẫn model (mặc định: {MODEL_PATH})",
    )
    parser.add_argument(
        "--encoder_path",
        type=str,
        default=ENCODER_PATH,
        help=f"Đường dẫn label encoder (mặc định: {ENCODER_PATH})",
    )
    parser.add_argument(
        "--top_k",
        type=int,
        default=1,
        help="Hiển thị top-k nhãn (mặc định: 1)",
    )
    args = parser.parse_args()

    if args.top_k > 1:
        top_results = predict_top_k(
            args.audio_path,
            top_k=args.top_k,
            model_path=args.model_path,
            encoder_path=args.encoder_path,
        )
        print(f"\nTop-{args.top_k} dự đoán:")
        for i, r in enumerate(top_results, 1):
            print(f"  {i}. {r['label']:<22} ({r['confidence']*100:.2f}%)")
    else:
        result = predict_single(
            args.audio_path,
            model_path=args.model_path,
            encoder_path=args.encoder_path,
        )
        print(f"\nKết quả: {result['label']}  ({result['confidence']*100:.2f}%)")