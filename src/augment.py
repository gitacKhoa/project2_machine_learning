"""
augment.py — Tạo thêm mẫu âm thanh bằng các phép biến đổi ngẫu nhiên.
Chạy một lần trước khi extract_features để tăng dataset từ 240 → ~960 mẫu.
"""
import os, numpy as np, librosa, soundfile as sf
from utils import TARGET_CLASSES, DATASET_DIR, setup_logger

logger = setup_logger("augment")

def augment_file(y, sr):
    """Tạo 3 biến thể từ 1 file audio gốc."""
    variants = []

    # 1. Time stretch (nhanh hơn 10%)
    variants.append(librosa.effects.time_stretch(y, rate=1.1))

    # 2. Pitch shift (+2 semitone)
    variants.append(librosa.effects.pitch_shift(y, sr=sr, n_steps=2))

    # 3. Thêm nhiễu Gaussian nhẹ (SNR ~25dB)
    noise = np.random.normal(0, 0.008, len(y))
    variants.append(np.clip(y + noise, -1.0, 1.0))

    return variants

def augment_dataset(dataset_dir=DATASET_DIR):
    for label in TARGET_CLASSES:
        class_dir = os.path.join(dataset_dir, label)
        wav_files  = [f for f in os.listdir(class_dir) if f.endswith(".wav")]
        logger.info(f"Augmenting '{label}': {len(wav_files)} → {len(wav_files)*4} files")

        for fname in wav_files:
            fpath = os.path.join(class_dir, fname)
            y, sr = librosa.load(fpath, sr=22050, mono=True)
            stem  = os.path.splitext(fname)[0]

            for i, aug_y in enumerate(augment_file(y, sr)):
                out_path = os.path.join(class_dir, f"{stem}_aug{i}.wav")
                if not os.path.exists(out_path):      # không tạo lại nếu đã có
                    sf.write(out_path, aug_y, sr)

    logger.info("Augmentation hoàn tất!")

if __name__ == "__main__":
    augment_dataset()