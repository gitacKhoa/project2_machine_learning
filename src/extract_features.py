"""
extract_features.py
--------------------
Trích xuất đặc trưng MFCC từ tất cả file audio trong dataset.
Lưu kết quả vào features.csv để train nhanh hơn.

Cách dùng:
    python src/extract_features.py [--dataset_dir ./dataset]
"""

import os
import sys
import argparse
import numpy as np
import pandas as pd
import librosa
import matplotlib
matplotlib.use("Agg")          # Không cần màn hình
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import (
    setup_logger,
    ensure_dir,
    TARGET_CLASSES,
    DATASET_DIR,
    OUTPUTS_DIR,
    FEATURES_CSV,
    SAMPLE_RATE,
    N_MFCC,
    DURATION,
)
from src.preprocess import preprocess_audio

logger = setup_logger("extract_features")


# ─────────────────────────────────────────────
# Trích xuất MFCC
# ─────────────────────────────────────────────

def extract_mfcc(y: np.ndarray, sr: int, n_mfcc: int = N_MFCC) -> np.ndarray:
    """
    Trích xuất MFCC và lấy mean theo trục thời gian.

    MFCC (Mel-Frequency Cepstral Coefficients):
    - Biểu diễn phổ tần số của âm thanh theo thang đo Mel
    - Phù hợp với cách tai người nghe âm thanh
    - Dùng n_mfcc=13 → vector 13 chiều cho mỗi file

    Args:
        y: Tín hiệu audio đã xử lý
        sr: Sample rate
        n_mfcc: Số hệ số MFCC

    Returns:
        np.ndarray: Vector MFCC shape (n_mfcc,)
    """
    # # Tính ma trận MFCC shape (n_mfcc, time_frames)
    # # mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)

    # # # Lấy mean theo chiều time → vector 1D (n_mfcc,)
    # # mfcc_mean = np.mean(mfcc, axis=1)

    # # return mfcc_mean

    # mfcc = librosa.feature.mfcc(
    #     y=y,
    #     sr=sr,
    #     n_mfcc=n_mfcc
    # )

    # # Mean
    # mfcc_mean = np.mean(mfcc, axis=1)

    # # Standard deviation
    # mfcc_std = np.std(mfcc, axis=1)

    # # Delta MFCC
    # delta = librosa.feature.delta(mfcc)
    # delta_mean = np.mean(delta, axis=1)

    # # Combine all features
    # features = np.concatenate([
    #     mfcc_mean,
    #     mfcc_std,
    #     delta_mean
    # ])

    # return features

def extract_mfcc(y: np.ndarray, sr: int, n_mfcc: int = N_MFCC) -> np.ndarray:
    """
    Trích xuất vector đặc trưng đầy đủ — 6 nhóm, tổng 55 chiều.
    """
    features = []

    # ── 1. MFCC mean + std + delta (39 chiều) ─────────────────────
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
    features.append(np.mean(mfcc, axis=1))          # 13
    features.append(np.std(mfcc, axis=1))            # 13
    features.append(np.mean(librosa.feature.delta(mfcc), axis=1))  # 13

    # ── 2. Zero Crossing Rate (2 chiều) ───────────────────────────
    zcr = librosa.feature.zero_crossing_rate(y)
    features.append([np.mean(zcr), np.std(zcr)])    # 2

    # ── 3. RMS Energy (2 chiều) ───────────────────────────────────
    rms = librosa.feature.rms(y=y)
    features.append([np.mean(rms), np.std(rms)])    # 2

    # ── 4. Spectral Centroid (2 chiều) ────────────────────────────
    cent = librosa.feature.spectral_centroid(y=y, sr=sr)
    features.append([np.mean(cent), np.std(cent)])  # 2

    # ── 5. Spectral Rolloff (2 chiều) ─────────────────────────────
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    features.append([np.mean(rolloff), np.std(rolloff)])  # 2

    # ── 6. Chroma STFT (24 chiều) ─────────────────────────────────
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    features.append(np.mean(chroma, axis=1))        # 12
    features.append(np.std(chroma, axis=1))          # 12

    return np.concatenate(features)  # tổng ~65 chiều


def extract_features_from_file(
    file_path: str,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    duration: float = DURATION,
) -> np.ndarray | None:
    """
    Xử lý và trích xuất MFCC từ một file audio.

    Args:
        file_path: Đường dẫn file
        sample_rate: Sample rate
        n_mfcc: Số MFCC
        duration: Độ dài clip (giây)

    Returns:
        np.ndarray hoặc None nếu lỗi
    """
    try:
        y, sr = preprocess_audio(file_path, sample_rate, duration)
        features = extract_mfcc(y, sr, n_mfcc)
        return features

    except FileNotFoundError as e:
        logger.warning(f"File không tìm thấy: {e}")
        return None

    except RuntimeError as e:
        logger.warning(f"Lỗi khi xử lý file: {e}")
        return None

    except Exception as e:
        logger.warning(f"Lỗi không xác định '{file_path}': {e}")
        return None


# ─────────────────────────────────────────────
# Xây dựng dataset đặc trưng
# ─────────────────────────────────────────────

def build_feature_dataset(
    dataset_dir: str = DATASET_DIR,
    n_mfcc: int = N_MFCC,
    duration: float = DURATION,
) -> pd.DataFrame:
    """
    Duyệt toàn bộ dataset, trích xuất MFCC từng file.

    Args:
        dataset_dir: Thư mục dataset
        n_mfcc: Số hệ số MFCC
        duration: Độ dài clip (giây)

    Returns:
        pd.DataFrame: Bảng đặc trưng (mỗi hàng = 1 file)
    """
    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║     BƯỚC 3: TRÍCH XUẤT ĐẶC TRƯNG MFCC  ║")
    logger.info("╚══════════════════════════════════════════╝")

    records = []
    class_counts = {cls: 0 for cls in TARGET_CLASSES}
    skipped = 0

    for cls in TARGET_CLASSES:
        class_dir = os.path.join(dataset_dir, cls)

        if not os.path.isdir(class_dir):
            logger.warning(f"Thư mục không tồn tại: {class_dir}")
            continue

        wav_files = [f for f in os.listdir(class_dir) if f.endswith(".wav")]

        if not wav_files:
            logger.warning(f"Class '{cls}' không có file .wav nào!")
            continue

        logger.info(f"Xử lý class '{cls}' ({len(wav_files)} files)...")

        for fname in wav_files:
            file_path = os.path.join(class_dir, fname)
            features = extract_features_from_file(file_path, N_SAMPLE_RATE, n_mfcc, duration)

            if features is None:
                skipped += 1
                continue

            # Tạo dict: mfcc_0, mfcc_1, ..., mfcc_12, label
            # record = {f"mfcc_{i}": features[i] for i in range(n_mfcc)}

            # SAU (ĐÚNG) — lưu đủ 39 features
            n_features = len(features)  # = 39 (13 mean + 13 std + 13 delta)
            record = {f"mfcc_{i}": features[i] for i in range(n_features)}
            
            record["label"]    = cls
            record["filename"] = fname
            records.append(record)
            class_counts[cls] += 1

    if not records:
        raise ValueError(
            "Không trích xuất được đặc trưng nào! "
            "Hãy chạy prepare_dataset.py trước."
        )

    df = pd.DataFrame(records)

    logger.info(f"  ✓ Tổng số samples: {len(df)}")
    logger.info(f"  ✗ Skipped (lỗi): {skipped}")
    for cls, count in class_counts.items():
        logger.info(f"    {cls:<22}: {count} samples")

    return df


# Tránh lỗi NameError khi import
N_SAMPLE_RATE = SAMPLE_RATE


# ─────────────────────────────────────────────
# Lưu và load features
# ─────────────────────────────────────────────

def save_features(df: pd.DataFrame, output_path: str = FEATURES_CSV) -> None:
    """
    Lưu DataFrame đặc trưng ra file CSV.

    Args:
        df: DataFrame đặc trưng
        output_path: Đường dẫn CSV
    """
    ensure_dir(os.path.dirname(output_path))
    df.to_csv(output_path, index=False)
    logger.info(f"  ✓ Đặc trưng đã lưu tại: {output_path}")


def load_features(features_path: str = FEATURES_CSV) -> pd.DataFrame:
    """
    Load DataFrame đặc trưng từ CSV.

    Args:
        features_path: Đường dẫn CSV

    Returns:
        pd.DataFrame: Bảng đặc trưng

    Raises:
        FileNotFoundError: Nếu chưa chạy extract
    """
    if not os.path.isfile(features_path):
        raise FileNotFoundError(
            f"Chưa có file đặc trưng: {features_path}\n"
            f"Hãy chạy: python src/extract_features.py"
        )
    return pd.read_csv(features_path)


# ─────────────────────────────────────────────
# Visualization MFCC
# ─────────────────────────────────────────────

def visualize_mfcc(
    file_path: str,
    save_path: str,
    sample_rate: int = SAMPLE_RATE,
    n_mfcc: int = N_MFCC,
    duration: float = DURATION,
) -> None:
    """
    Vẽ waveform và heatmap MFCC cho một file audio.

    Args:
        file_path: Đường dẫn file audio
        save_path: Đường dẫn lưu ảnh
        sample_rate: Sample rate
        n_mfcc: Số MFCC
        duration: Độ dài clip
    """
    try:
        y, sr = preprocess_audio(file_path, sample_rate, duration)
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=n_mfcc)
        fname = os.path.basename(file_path)
        class_name = os.path.basename(os.path.dirname(file_path))

        fig, axes = plt.subplots(2, 1, figsize=(12, 7))
        fig.suptitle(
            f"Visualisation MFCC\nClass: {class_name} | File: {fname}",
            fontsize=13, fontweight="bold"
        )

        # --- Waveform ---
        t = np.linspace(0, duration, len(y))
        axes[0].plot(t, y, color="#2E86AB", linewidth=0.6)
        axes[0].set_title("Waveform (sau preprocessing)")
        axes[0].set_xlabel("Thời gian (giây)")
        axes[0].set_ylabel("Biên độ")
        axes[0].set_xlim([0, duration])
        axes[0].grid(alpha=0.3)

        # --- MFCC Heatmap ---
        img = librosa.display.specshow(
            mfcc, sr=sr, x_axis="time", ax=axes[1], cmap="viridis"
        )
        fig.colorbar(img, ax=axes[1], label="Magnitude")
        axes[1].set_title(f"MFCC ({n_mfcc} coefficients theo thời gian)")
        axes[1].set_xlabel("Thời gian (giây)")
        axes[1].set_ylabel("MFCC Index")

        plt.tight_layout()
        ensure_dir(os.path.dirname(save_path))
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"  ✓ MFCC visualization lưu tại: {save_path}")

    except Exception as e:
        logger.warning(f"Không thể tạo MFCC visualization: {e}")


def visualize_sample_per_class(
    dataset_dir: str = DATASET_DIR,
    outputs_dir: str = OUTPUTS_DIR,
) -> None:
    """
    Vẽ MFCC cho 1 mẫu đại diện của mỗi class.

    Args:
        dataset_dir: Thư mục dataset
        outputs_dir: Thư mục lưu ảnh
    """
    for cls in TARGET_CLASSES:
        class_dir = os.path.join(dataset_dir, cls)
        if not os.path.isdir(class_dir):
            continue

        wav_files = [f for f in os.listdir(class_dir) if f.endswith(".wav")]
        if not wav_files:
            continue

        sample_file = os.path.join(class_dir, sorted(wav_files)[0])
        save_path = os.path.join(outputs_dir, f"mfcc_{cls}.png")
        visualize_mfcc(sample_file, save_path)


# ─────────────────────────────────────────────
# Pipeline chính
# ─────────────────────────────────────────────

def extract_and_save(
    dataset_dir: str = DATASET_DIR,
    features_path: str = FEATURES_CSV,
    outputs_dir: str = OUTPUTS_DIR,
    n_mfcc: int = N_MFCC,
    duration: float = DURATION,
) -> pd.DataFrame:
    """
    Trích xuất đặc trưng toàn bộ dataset và lưu ra CSV.

    Args:
        dataset_dir: Thư mục dataset
        features_path: Đường dẫn lưu CSV
        outputs_dir: Thư mục outputs
        n_mfcc: Số MFCC
        duration: Độ dài clip

    Returns:
        pd.DataFrame: Bảng đặc trưng
    """
    df = build_feature_dataset(dataset_dir, n_mfcc, duration)
    save_features(df, features_path)

    # Vẽ MFCC visualization cho 1 mẫu mỗi class
    logger.info("Tạo MFCC visualization cho từng class...")
    visualize_sample_per_class(dataset_dir, outputs_dir)

    # Lưu 1 ảnh tổng hợp đại diện
    first_class = TARGET_CLASSES[0]
    sample_dir = os.path.join(dataset_dir, first_class)
    if os.path.isdir(sample_dir):
        wavs = [f for f in os.listdir(sample_dir) if f.endswith(".wav")]
        if wavs:
            first_file = os.path.join(sample_dir, sorted(wavs)[0])
            visualize_mfcc(
                first_file,
                os.path.join(outputs_dir, "mfcc_visualization.png"),
            )

    logger.info("✓ Trích xuất đặc trưng hoàn tất!\n")
    return df


# ─────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Trích xuất MFCC từ dataset")
    parser.add_argument("--dataset_dir", default=DATASET_DIR)
    parser.add_argument("--features_path", default=FEATURES_CSV)
    parser.add_argument("--outputs_dir", default=OUTPUTS_DIR)
    parser.add_argument("--n_mfcc", type=int, default=N_MFCC)
    args = parser.parse_args()

    extract_and_save(
        dataset_dir=args.dataset_dir,
        features_path=args.features_path,
        outputs_dir=args.outputs_dir,
        n_mfcc=args.n_mfcc,
    )