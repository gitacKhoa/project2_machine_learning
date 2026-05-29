"""
evaluate_model.py
-----------------
Đánh giá model SVM: accuracy, precision, recall, F1-score,
confusion matrix. Lưu toàn bộ kết quả vào outputs/.

Cách dùng:
    python src/evaluate_model.py
"""

import os
import sys
import argparse
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    setup_logger,
    ensure_dir,
    OUTPUTS_DIR,
    MODEL_PATH,
    ENCODER_PATH,
    FEATURES_CSV,
    N_MFCC,
    TEST_SIZE,
    RANDOM_STATE,
)
from src.train_model import load_model, load_and_split

logger = setup_logger("evaluate_model")


# ─────────────────────────────────────────────
# Đánh giá
# ─────────────────────────────────────────────

def evaluate(
    model,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder,
) -> dict:
    """
    Tính toán các chỉ số đánh giá.

    Args:
        model: Model đã train
        X_test: Ma trận đặc trưng test
        y_test: Nhãn thực test (dạng số)
        label_encoder: LabelEncoder để map số → tên class

    Returns:
        dict: Kết quả đánh giá
    """
    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║     BƯỚC 5: ĐÁNH GIÁ MODEL              ║")
    logger.info("╚══════════════════════════════════════════╝")

    y_pred = model.predict(X_test)

    # Accuracy tổng
    acc = accuracy_score(y_test, y_pred)

    # Class names
    class_names = list(label_encoder.classes_)

    # Classification report (precision, recall, F1)
    report = classification_report(
        y_test, y_pred,
        target_names=class_names,
    )

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)

    # In kết quả
    logger.info(f"\n{'='*45}")
    logger.info(f"  ACCURACY : {acc*100:.2f}%")
    logger.info(f"{'='*45}")
    logger.info(f"\nCLASSIFICATION REPORT:\n{report}")

    return {
        "accuracy": acc,
        "y_pred": y_pred,
        "y_test": y_test,
        "report": report,
        "confusion_matrix": cm,
        "class_names": class_names,
    }


# ─────────────────────────────────────────────
# Vẽ confusion matrix
# ─────────────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: list,
    save_path: str,
    accuracy: float,
) -> None:
    """
    Vẽ heatmap confusion matrix và lưu thành ảnh.

    Confusion Matrix giải thích:
    - Hàng = nhãn thực (True label)
    - Cột = nhãn dự đoán (Predicted label)
    - Đường chéo = dự đoán đúng
    - Ô khác 0 ngoài đường chéo = dự đoán nhầm

    Args:
        cm: Ma trận confusion
        class_names: Danh sách tên class
        save_path: Đường dẫn lưu ảnh
        accuracy: Accuracy tổng
    """
    # Normalize confusion matrix về %
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f"Confusion Matrix — Accuracy: {accuracy*100:.2f}%",
        fontsize=14, fontweight="bold", y=1.02
    )

    # --- Raw counts ---
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[0],
        linewidths=0.5,
    )
    axes[0].set_title("Số lượng (raw counts)")
    axes[0].set_xlabel("Dự đoán (Predicted)", fontsize=11)
    axes[0].set_ylabel("Thực tế (True Label)", fontsize=11)
    axes[0].tick_params(axis="x", rotation=30)
    axes[0].tick_params(axis="y", rotation=0)

    # --- Normalized (%) ---
    sns.heatmap(
        cm_norm,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        xticklabels=class_names,
        yticklabels=class_names,
        ax=axes[1],
        linewidths=0.5,
        vmin=0,
        vmax=1,
    )
    axes[1].set_title("Tỉ lệ (normalized 0-1)")
    axes[1].set_xlabel("Dự đoán (Predicted)", fontsize=11)
    axes[1].set_ylabel("Thực tế (True Label)", fontsize=11)
    axes[1].tick_params(axis="x", rotation=30)
    axes[1].tick_params(axis="y", rotation=0)

    plt.tight_layout()
    ensure_dir(os.path.dirname(save_path))
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
    logger.info(f"  ✓ Confusion matrix lưu tại: {save_path}")


# ─────────────────────────────────────────────
# Lưu kết quả
# ─────────────────────────────────────────────

def save_text_results(
    accuracy: float,
    report: str,
    outputs_dir: str = OUTPUTS_DIR,
) -> None:
    """
    Lưu accuracy và classification report ra file text.

    Args:
        accuracy: Điểm accuracy
        report: Chuỗi classification report
        outputs_dir: Thư mục outputs
    """
    ensure_dir(outputs_dir)

    # Lưu accuracy
    acc_path = os.path.join(outputs_dir, "accuracy.txt")
    with open(acc_path, "w", encoding="utf-8") as f:
        f.write(f"ACCURACY: {accuracy*100:.4f}%\n")
        f.write(f"ACCURACY (decimal): {accuracy:.6f}\n")
    logger.info(f"  ✓ Accuracy lưu tại: {acc_path}")

    # Lưu classification report
    report_path = os.path.join(outputs_dir, "classification_report.txt")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=" * 50 + "\n")
        f.write("CLASSIFICATION REPORT\n")
        f.write("Environmental / Human Sound Classifier\n")
        f.write("=" * 50 + "\n\n")
        f.write(report)
        f.write(f"\n\nACCURACY: {accuracy*100:.4f}%\n")
    logger.info(f"  ✓ Classification report lưu tại: {report_path}")


# ─────────────────────────────────────────────
# Pipeline chính
# ─────────────────────────────────────────────

def evaluate_and_save(
    features_path: str = FEATURES_CSV,
    model_path: str = MODEL_PATH,
    encoder_path: str = ENCODER_PATH,
    outputs_dir: str = OUTPUTS_DIR,
    n_mfcc: int = N_MFCC,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> dict:
    """
    Pipeline đầy đủ: load model → evaluate → lưu kết quả.

    Args:
        features_path: Đường dẫn CSV đặc trưng
        model_path: Đường dẫn model
        encoder_path: Đường dẫn encoder
        outputs_dir: Thư mục lưu kết quả
        n_mfcc: Số MFCC
        test_size: Tỉ lệ test
        random_state: Seed

    Returns:
        dict: Kết quả đánh giá
    """
    # Load model
    model, le = load_model(model_path, encoder_path)
    logger.info(f"  ✓ Đã load model từ: {model_path}")

    # Load lại dữ liệu test (cùng random_state → cùng split)
    _, X_test, _, y_test, _ = load_and_split(
        features_path, n_mfcc, test_size, random_state
    )

    # Đánh giá
    results = evaluate(model, X_test, y_test, le)

    # Lưu confusion matrix
    cm_path = os.path.join(outputs_dir, "confusion_matrix.png")
    plot_confusion_matrix(
        cm=results["confusion_matrix"],
        class_names=results["class_names"],
        save_path=cm_path,
        accuracy=results["accuracy"],
    )

    # Lưu text results
    save_text_results(results["accuracy"], results["report"], outputs_dir)

    logger.info(f"\n✓ Đánh giá hoàn tất! Kết quả lưu tại: {outputs_dir}\n")
    return results


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Đánh giá model SVM")
    parser.add_argument("--features_path", default=FEATURES_CSV)
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--encoder_path", default=ENCODER_PATH)
    parser.add_argument("--outputs_dir", default=OUTPUTS_DIR)
    args = parser.parse_args()

    evaluate_and_save(
        features_path=args.features_path,
        model_path=args.model_path,
        encoder_path=args.encoder_path,
        outputs_dir=args.outputs_dir,
    )