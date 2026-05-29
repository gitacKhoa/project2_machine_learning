"""
preprocess.py
-------------
Xử lý âm thanh thô: load, convert mono, resample,
normalize âm lượng, trim silence.

Được gọi bởi extract_features.py trước khi trích xuất MFCC.
"""

import os
import sys
import numpy as np
import librosa

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.utils import setup_logger, SAMPLE_RATE, DURATION

logger = setup_logger("preprocess")


# ─────────────────────────────────────────────
# Hàm xử lý audio
# ─────────────────────────────────────────────

def load_audio(file_path: str, sample_rate: int = SAMPLE_RATE) -> tuple:
    """
    Load file audio bằng librosa.

    Args:
        file_path: Đường dẫn đến file .wav
        sample_rate: Tần số lấy mẫu mục tiêu (Hz)

    Returns:
        tuple: (y, sr) - mảng numpy và sample rate

    Raises:
        FileNotFoundError: Nếu file không tồn tại
        RuntimeError: Nếu file lỗi/không đọc được
    """
    if not os.path.isfile(file_path):
        raise FileNotFoundError(f"File audio không tồn tại: {file_path}")

    try:
        # mono=True → tự convert sang mono
        # sr=sample_rate → tự resample
        y, sr = librosa.load(file_path, sr=sample_rate, mono=True)
        return y, sr

    except Exception as e:
        raise RuntimeError(f"Không thể đọc file audio '{file_path}': {e}")


def convert_to_mono(y: np.ndarray) -> np.ndarray:
    """
    Đảm bảo tín hiệu audio là mono (1 kênh).
    librosa.load với mono=True đã xử lý việc này,
    hàm này là lớp bảo vệ bổ sung.

    Args:
        y: Mảng numpy chứa tín hiệu audio

    Returns:
        np.ndarray: Tín hiệu audio mono
    """
    if y.ndim > 1:
        y = np.mean(y, axis=0)
    return y


def normalize_volume(y: np.ndarray) -> np.ndarray:
    """
    Chuẩn hoá biên độ về [-1, 1].
    Giúp các file có âm lượng khác nhau đồng đều hơn.

    Args:
        y: Tín hiệu audio

    Returns:
        np.ndarray: Tín hiệu đã normalize
    """
    max_val = np.max(np.abs(y))
    if max_val > 0:
        y = y / max_val
    return y


def trim_silence(y: np.ndarray, top_db: int = 20) -> np.ndarray:
    """
    Cắt bỏ khoảng im lặng ở đầu và cuối.
    top_db: Ngưỡng (dB) để coi là im lặng.

    Args:
        y: Tín hiệu audio
        top_db: Ngưỡng dB (default 20)

    Returns:
        np.ndarray: Tín hiệu sau khi trim
    """
    y_trimmed, _ = librosa.effects.trim(y, top_db=top_db)

    # Nếu sau trim không còn gì → trả về gốc
    if len(y_trimmed) == 0:
        return y

    return y_trimmed


def fix_length(y: np.ndarray, sr: int, duration: float = DURATION) -> np.ndarray:
    """
    Cắt hoặc padding tín hiệu về độ dài cố định.
    Giúp tất cả samples có cùng số chiều đặc trưng.

    Args:
        y: Tín hiệu audio
        sr: Sample rate
        duration: Độ dài mục tiêu (giây)

    Returns:
        np.ndarray: Tín hiệu có độ dài cố định
    """
    target_length = int(sr * duration)
    current_length = len(y)

    if current_length > target_length:
        # Cắt bỏ phần thừa
        y = y[:target_length]
    elif current_length < target_length:
        # Padding bằng zeros
        pad_width = target_length - current_length
        y = np.pad(y, (0, pad_width), mode="constant")

    return y


def preprocess_audio(
    file_path: str,
    sample_rate: int = SAMPLE_RATE,
    duration: float = DURATION,
) -> tuple:
    """
    Pipeline xử lý âm thanh hoàn chỉnh:
    1. Load audio
    2. Convert mono
    3. Normalize âm lượng
    4. Trim silence
    5. Fix length

    Args:
        file_path: Đường dẫn file audio
        sample_rate: Sample rate mục tiêu
        duration: Độ dài tín hiệu (giây)

    Returns:
        tuple: (y, sr) sau khi xử lý

    Raises:
        FileNotFoundError, RuntimeError nếu file lỗi
    """
    # Bước 1 & 2: Load + mono + resample (librosa lo)
    y, sr = load_audio(file_path, sample_rate)

    # Bước 3: Đảm bảo mono (lớp bảo vệ)
    y = convert_to_mono(y)

    # Bước 4: Normalize âm lượng
    y = normalize_volume(y)

    # Bước 5: Trim silence
    y = trim_silence(y)

    # Bước 6: Cố định độ dài
    y = fix_length(y, sr, duration)

    return y, sr