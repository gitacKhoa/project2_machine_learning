"""
train_model.py
--------------
Train SVM classifier trên đặc trưng MFCC.
Lưu model và label encoder bằng joblib.

Cách dùng:
    python src/train_model.py [--features_path ./outputs/features.csv]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import joblib
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.model_selection import GridSearchCV, StratifiedKFold

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    setup_logger,
    ensure_dir,
    FEATURES_CSV,
    MODELS_DIR,
    MODEL_PATH,
    ENCODER_PATH,
    TEST_SIZE,
    RANDOM_STATE,
    N_MFCC,
)

logger = setup_logger("train_model")


# ─────────────────────────────────────────────
# Chuẩn bị dữ liệu
# ─────────────────────────────────────────────

def load_and_split(
    features_path: str = FEATURES_CSV,
    n_mfcc: int = N_MFCC,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple:
    """
    Load features CSV, encode nhãn, chia train/test.

    Args:
        features_path: Đường dẫn CSV đặc trưng
        n_mfcc: Số MFCC features
        test_size: Tỉ lệ test (0-1)
        random_state: Seed ngẫu nhiên

    Returns:
        tuple: (X_train, X_test, y_train, y_test, label_encoder)
    """
    if not os.path.isfile(features_path):
        raise FileNotFoundError(
            f"Không tìm thấy file đặc trưng: {features_path}\n"
            "Hãy chạy extract_features.py trước."
        )

    logger.info(f"Load đặc trưng từ: {features_path}")
    df = pd.read_csv(features_path)

    # Các cột đặc trưng
    # feature_cols = [f"mfcc_{i}" for i in range(n_mfcc)]

    # SAU (ĐÚNG) — đọc tất cả cột mfcc_* có trong CSV
    feature_cols = [c for c in df.columns if c.startswith("mfcc_")]
    # Kiểm tra cột tồn tại
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Thiếu cột đặc trưng: {missing}")

    X = df[feature_cols].values
    y_raw = df["label"].values

    logger.info(f"  Tổng số samples: {len(X)}")
    logger.info(f"  Số features (MFCC): {X.shape[1]}")

    # Thống kê từng class
    unique, counts = np.unique(y_raw, return_counts=True)
    for cls, cnt in zip(unique, counts):
        logger.info(f"    {cls:<22}: {cnt} samples")

    # Encode nhãn → số nguyên
    le = LabelEncoder()
    y = le.fit_transform(y_raw)
    logger.info(f"  Classes: {list(le.classes_)}")

    # Chia train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,          # Đảm bảo tỉ lệ class đều nhau
    )

    logger.info(f"  Train: {len(X_train)} samples | Test: {len(X_test)} samples")

    return X_train, X_test, y_train, y_test, le


def find_best_params(X_train, y_train):
    """Tự động tìm C và gamma tốt nhất bằng cross-validation."""
    param_grid = {
        "svm__C":     [0.1, 1, 10, 100],
        "svm__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
    }
    pipeline = build_svm_pipeline()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="accuracy",
        n_jobs=-1,    # dùng tất cả CPU core
        verbose=1,
    )
    search.fit(X_train, y_train)

    logger.info(f"Best params : {search.best_params_}")
    logger.info(f"Best CV acc : {search.best_score_*100:.2f}%")
    return search.best_estimator_

# ─────────────────────────────────────────────
# Xây dựng và train model
# ─────────────────────────────────────────────

def build_svm_pipeline() -> Pipeline:
    """
    Tạo pipeline gồm StandardScaler + SVM.

    Pipeline:
    1. StandardScaler: Chuẩn hoá đặc trưng (mean=0, std=1)
       → SVM nhạy với scale của dữ liệu, bước này quan trọng!
    2. SVC (Support Vector Classifier):
       - kernel='rbf': Radial Basis Function kernel
         Phù hợp khi ranh giới phân loại không tuyến tính
       - C=10: Tham số regularization (cứng mềm của margin)
       - gamma='scale': Tự tính gamma theo số features
       - probability=True: Cho phép xuất xác suất dự đoán

    Returns:
        sklearn.pipeline.Pipeline
    """
    pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            kernel="rbf",
            C=10,
            gamma="scale",
            probability=True,
            random_state=RANDOM_STATE,
        )),
    ])
    return pipeline


def train(
    X_train: np.ndarray,
    y_train: np.ndarray,
) -> Pipeline:
    """
    Train SVM model.

    Args:
        X_train: Ma trận đặc trưng train
        y_train: Nhãn train

    Returns:
        Pipeline: Model đã train
    """
    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║     BƯỚC 4: TRAIN MODEL SVM              ║")
    logger.info("╚══════════════════════════════════════════╝")
    logger.info("Cấu hình SVM:")
    logger.info("  Kernel  : RBF (Radial Basis Function)")
    logger.info("  C       : 10")
    logger.info("  Gamma   : scale")
    logger.info("  Scaler  : StandardScaler")
    logger.info("")
    logger.info("Đang train... (có thể mất vài giây)")

    model = build_svm_pipeline()
    model.fit(X_train, y_train)



    logger.info("✓ Train model hoàn tất!")
    return model


# ─────────────────────────────────────────────
# Lưu model
# ─────────────────────────────────────────────

def save_model(
    model: Pipeline,
    label_encoder: LabelEncoder,
    model_path: str = MODEL_PATH,
    encoder_path: str = ENCODER_PATH,
) -> None:
    """
    Lưu model và label encoder bằng joblib.

    Args:
        model: Pipeline đã train
        label_encoder: LabelEncoder đã fit
        model_path: Đường dẫn lưu model
        encoder_path: Đường dẫn lưu encoder
    """
    ensure_dir(os.path.dirname(model_path))

    joblib.dump(model, model_path)
    logger.info(f"  ✓ Model lưu tại: {model_path}")

    joblib.dump(label_encoder, encoder_path)
    logger.info(f"  ✓ Label encoder lưu tại: {encoder_path}")


def load_model(
    model_path: str = MODEL_PATH,
    encoder_path: str = ENCODER_PATH,
) -> tuple:
    """
    Load model và label encoder từ file.

    Args:
        model_path: Đường dẫn model
        encoder_path: Đường dẫn encoder

    Returns:
        tuple: (model, label_encoder)

    Raises:
        FileNotFoundError: Nếu chưa train model
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"Chưa có model: {model_path}\n"
            "Hãy chạy train_model.py trước."
        )
    if not os.path.isfile(encoder_path):
        raise FileNotFoundError(
            f"Chưa có label encoder: {encoder_path}\n"
            "Hãy chạy train_model.py trước."
        )

    model = joblib.load(model_path)
    label_encoder = joblib.load(encoder_path)
    return model, label_encoder


# ─────────────────────────────────────────────
# Pipeline chính
# ─────────────────────────────────────────────

def train_and_save(
    features_path: str = FEATURES_CSV,
    model_path: str = MODEL_PATH,
    encoder_path: str = ENCODER_PATH,
    n_mfcc: int = N_MFCC,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple:
    """
    Pipeline đầy đủ: load data → train → save.

    Returns:
        tuple: (model, label_encoder, X_test, y_test)
    """
    # Load và chia dữ liệu
    X_train, X_test, y_train, y_test, le = load_and_split(
        features_path, n_mfcc, test_size, random_state
    )

    # Train
    
    # Thay dòng này:
    # model = train(X_train, y_train)

    # Bằng dòng này:
    model = find_best_params(X_train, y_train)

    train_acc = model.score(X_train, y_train)
    test_acc = model.score(X_test, y_test)

    logger.info(f"Train Accuracy : {train_acc:.4f}")
    logger.info(f"Test Accuracy  : {test_acc:.4f}")

    # Lưu
    save_model(model, le, model_path, encoder_path)

    logger.info("✓ Bước train hoàn tất!\n")
    return model, le, X_test, y_test


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SVM model")
    parser.add_argument("--features_path", default=FEATURES_CSV)
    parser.add_argument("--model_path", default=MODEL_PATH)
    parser.add_argument("--encoder_path", default=ENCODER_PATH)
    parser.add_argument("--test_size", type=float, default=TEST_SIZE)
    args = parser.parse_args()

    train_and_save(
        features_path=args.features_path,
        model_path=args.model_path,
        encoder_path=args.encoder_path,
        test_size=args.test_size,
    )