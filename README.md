# 🎵 Environmental / Human Sound Classification

Hệ thống phân loại âm thanh môi trường và âm thanh con người sử dụng **SVM (Support Vector Machine)** với vector đặc trưng âm học đa chiều (~65 dims) trích xuất từ dataset **ESC-50**.

---

## 📋 Mục lục

- [Tổng quan](#-tổng-quan)
- [Các class phân loại](#-các-class-phân-loại)
- [Cấu trúc project](#-cấu-trúc-project)
- [Cài đặt](#-cài-đặt)
- [Sử dụng](#-sử-dụng)
- [Pipeline chi tiết](#-pipeline-chi-tiết)
- [Kết quả](#-kết-quả)
- [Cấu hình](#-cấu-hình)

---

## 🎯 Tổng quan

| Thành phần | Chi tiết |
|---|---|
| **Dataset** | ESC-50 (6 classes được chọn lọc) |
| **Đặc trưng** | MFCC (mean/std/delta) + ZCR + RMS + Spectral Centroid/Rolloff + Chroma (~65 dims) |
| **Classifier** | SVM với RBF kernel, tối ưu bằng GridSearchCV (5-fold CV) |
| **Preprocessing** | Mono → Resample 22050Hz → Normalize → Trim Silence → Fix 5s |
| **Augmentation** | Time stretch × Pitch shift × Gaussian noise → ×4 samples |

---

## 🏷️ Các class phân loại

| Class | Mô tả |
|---|---|
| `sneezing` | Tiếng hắt hơi |
| `breathing` | Tiếng thở |
| `coughing` | Tiếng ho |
| `laughing` | Tiếng cười |
| `snoring` | Tiếng ngáy |
| `drinking_sipping` | Tiếng uống/nhấp nước |

---

## 📁 Cấu trúc project

```
project/
├── main.py                  # Entry point — chạy toàn bộ pipeline
├── requirements.txt
│
├── src/
│   ├── utils.py             # Hằng số cấu hình & tiện ích dùng chung
│   ├── prepare_dataset.py   # Bước 1: Lọc & tổ chức ESC-50
│   ├── augment.py           # Bước 1.5 (tuỳ chọn): Tăng cường dữ liệu
│   ├── preprocess.py        # Bước 2: Tiền xử lý audio
│   ├── extract_features.py  # Bước 3: Trích xuất đặc trưng MFCC + âm học
│   ├── train_model.py       # Bước 4: Train SVM + GridSearchCV
│   ├── evaluate_model.py    # Bước 5: Đánh giá & vẽ confusion matrix
│   └── predict.py           # Dự đoán file audio mới
│
├── dataset/                 # Dữ liệu đã tổ chức (tạo bởi prepare_dataset)
│   ├── sneezing/
│   ├── breathing/
│   ├── coughing/
│   ├── laughing/
│   ├── snoring/
│   └── drinking_sipping/
│
├── models/                  # Model và encoder đã train
│   ├── svm_model.pkl
│   └── label_encoder.pkl
│
└── outputs/                 # Kết quả đánh giá & visualizations
    ├── features.csv
    ├── confusion_matrix.png
    ├── accuracy.txt
    ├── classification_report.txt
    └── mfcc_*.png
```

---

## ⚙️ Cài đặt

### Yêu cầu hệ thống

- Python ≥ 3.10
- [ESC-50 dataset](https://github.com/karolpiczak/ESC-50) (tải về và giải nén)

### Cài đặt dependencies

```bash
pip install -r requirements.txt
```

**`requirements.txt`**:
```
librosa>=0.10.0
soundfile>=0.12.0
numpy>=1.24.0
pandas>=2.0.0
scikit-learn>=1.3.0
matplotlib>=3.7.0
seaborn>=0.12.0
joblib>=1.3.0
```

---

## 🚀 Sử dụng

### Chạy toàn bộ pipeline (từ đầu)

```bash
python main.py --esc50_dir /path/to/ESC-50
```

### Bỏ qua bước chuẩn bị (dataset đã có)

```bash
python main.py --skip_prepare
```

### Bỏ qua prepare + extract (features.csv đã có)

```bash
python main.py --skip_prepare --skip_extract
```

### Chỉ train lại model

```bash
python main.py --skip_prepare --skip_extract --skip_evaluate
```

### Dự đoán file audio mới

```bash
# Dự đoán nhãn tốt nhất
python main.py --predict /path/to/audio.wav

# Hiển thị top-3 nhãn
python main.py --predict /path/to/audio.wav --top_k 3

# Hoặc dùng trực tiếp script predict
python src/predict.py --audio_path /path/to/audio.wav --top_k 3
```

### Tăng cường dữ liệu (tuỳ chọn, chạy trước extract)

```bash
python src/augment.py
```
Mỗi file gốc sẽ tạo ra 3 biến thể → tổng dataset tăng ×4 (240 → ~960 samples).

---

## 🔄 Pipeline chi tiết

```
ESC-50 raw
    │
    ▼ prepare_dataset.py
  dataset/          ← 6 class folders, ~240 files .wav
    │
    ▼ augment.py  (tuỳ chọn)
  dataset/          ← ~960 files .wav
    │
    ▼ preprocess.py (tích hợp trong extract_features)
  y, sr             ← mono, 22050Hz, normalized, trimmed, 5s fixed
    │
    ▼ extract_features.py
  features.csv      ← ~65 cột đặc trưng + label + filename
    │
    ▼ train_model.py
  svm_model.pkl     ← Pipeline(StandardScaler + SVC), best params từ GridSearchCV
  label_encoder.pkl
    │
    ▼ evaluate_model.py
  confusion_matrix.png
  classification_report.txt
  accuracy.txt
```

### Vector đặc trưng (~65 chiều)

| Nhóm | Số chiều | Mô tả |
|---|---|---|
| MFCC mean | 13 | Trung bình các hệ số Mel cepstral |
| MFCC std | 13 | Độ lệch chuẩn MFCC |
| MFCC delta | 13 | Đạo hàm bậc 1 MFCC (thay đổi theo thời gian) |
| ZCR | 2 | Zero Crossing Rate (mean, std) |
| RMS Energy | 2 | Root Mean Square energy (mean, std) |
| Spectral Centroid | 2 | Trọng tâm phổ (mean, std) |
| Spectral Rolloff | 2 | Ngưỡng 85% năng lượng phổ (mean, std) |
| Chroma STFT | 24 | 12 nốt nhạc (mean + std) |

---

## 📊 Kết quả

Sau khi chạy xong, kết quả được lưu tại `outputs/`:

- **`accuracy.txt`** — Accuracy trên tập test
- **`classification_report.txt`** — Precision, Recall, F1-score từng class
- **`confusion_matrix.png`** — Heatmap (raw counts + normalized)
- **`mfcc_*.png`** — MFCC visualization cho từng class (waveform + heatmap)
- **`features.csv`** — Bảng đặc trưng toàn bộ dataset

---

## 🔧 Cấu hình

Tất cả hằng số cấu hình nằm trong `src/utils.py`:

| Tham số | Giá trị | Mô tả |
|---|---|---|
| `SAMPLE_RATE` | 22050 | Tần số lấy mẫu (Hz) |
| `DURATION` | 5.0 | Độ dài clip cố định (giây) |
| `N_MFCC` | 19 | Số hệ số MFCC |
| `TEST_SIZE` | 0.20 | Tỉ lệ tập test |
| `RANDOM_STATE` | 42 | Seed ngẫu nhiên |

### Tham số SVM (GridSearchCV tự tìm)

| Tham số | Grid tìm kiếm | Mô tả |
|---|---|---|
| `C` | [0.1, 1, 10, 100] | Regularization parameter |
| `gamma` | ["scale", "auto", 0.001, 0.01, 0.1] | RBF kernel coefficient |
| `kernel` | RBF (cố định) | Radial Basis Function |
