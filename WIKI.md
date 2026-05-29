# 📖 WIKI — Environmental / Human Sound Classification

Wiki kỹ thuật đầy đủ về thiết kế, quyết định kỹ thuật, và cách hoạt động của từng module.

---

## Mục lục

1. [Kiến trúc tổng thể](#1-kiến-trúc-tổng-thể)
2. [Module: utils.py](#2-module-utilspy)
3. [Module: prepare_dataset.py](#3-module-prepare_datasetpy)
4. [Module: augment.py](#4-module-augmentpy)
5. [Module: preprocess.py](#5-module-preprocesspy)
6. [Module: extract_features.py](#6-module-extract_featurespy)
7. [Module: train_model.py](#7-module-train_modelpy)
8. [Module: evaluate_model.py](#8-module-evaluate_modelpy)
9. [Module: predict.py](#9-module-predictpy)
10. [Module: main.py](#10-module-mainpy)
11. [Luồng dữ liệu end-to-end](#11-luồng-dữ-liệu-end-to-end)
12. [Câu hỏi thường gặp & troubleshooting](#12-câu-hỏi-thường-gặp--troubleshooting)

---

## 1. Kiến trúc tổng thể

Project áp dụng kiến trúc **pipeline tuyến tính có checkpoint**, nghĩa là mỗi bước tạo ra một artifact trung gian (file) và bước sau load từ đó. Điều này cho phép:

- Chạy lại từng bước riêng lẻ mà không phải chạy lại toàn bộ
- Dễ debug: kiểm tra artifact của từng bước (`features.csv`, `.pkl`, `.png`)
- Tách biệt rõ ràng giữa data prep, feature engineering, training, và evaluation

```
┌────────────────────────────────────────────────────────────────┐
│                        ESC-50 Raw Data                         │
└──────────────────────────────┬─────────────────────────────────┘
                               │
                    ┌──────────▼──────────┐
                    │  prepare_dataset.py  │  → dataset/ (WAV files)
                    └──────────┬──────────┘
                               │ (tuỳ chọn)
                    ┌──────────▼──────────┐
                    │     augment.py       │  → dataset/ (×4 WAV files)
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │   preprocess.py      │  (embedded trong extract)
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │ extract_features.py  │  → outputs/features.csv
                    └──────────┬──────────┘
                               │
                    ┌──────────▼──────────┐
                    │    train_model.py    │  → models/svm_model.pkl
                    └──────────┬──────────┘         models/label_encoder.pkl
                               │
                    ┌──────────▼──────────┐
                    │  evaluate_model.py   │  → outputs/confusion_matrix.png
                    └─────────────────────┘         outputs/accuracy.txt
                                                    outputs/classification_report.txt
```

### Quy ước module

Mỗi module `src/X.py` tuân theo quy ước:
- **Hàm nhỏ, có docstring** với Args/Returns/Raises rõ ràng
- **Hàm pipeline** (`prepare_dataset`, `extract_and_save`, `train_and_save`, `evaluate_and_save`) là entry point chính
- **CLI block** `if __name__ == "__main__"` để chạy độc lập từng bước
- **Logger** riêng cho mỗi module thay vì `print`

---

## 2. Module: `utils.py`

### Mục đích

Module cấu hình trung tâm. **Không có logic nghiệp vụ**, chỉ chứa:
- Hằng số đường dẫn (tính từ PROJECT_ROOT)
- Hằng số cấu hình audio và training
- Mapping class ESC-50 → class nội bộ
- Logger factory
- `ensure_dir` utility

### Hằng số quan trọng

```python
SAMPLE_RATE = 22050   # Hz — chuẩn của librosa, đủ cho âm thanh <11kHz
DURATION    = 5.0     # giây — ESC-50 gốc là 5s, giữ nguyên
N_MFCC      = 19      # chỉ dùng cho tên cột trong CSV, vector thực tế ~65 chiều
TEST_SIZE   = 0.20    # 80/20 split, stratified theo class
RANDOM_STATE = 42     # seed cố định để tái lập kết quả
```

### ESC50_CLASS_MAP

Map từ tên category trong `esc50.csv` (sau khi normalize: lower + replace space/dash → `_`) sang tên class nội bộ của project. Xử lý cả trường hợp ESC-50 dùng `drinking` hoặc `sipping` riêng lẻ:

```python
ESC50_CLASS_MAP = {
    "drinking_sipping": "drinking_sipping",
    "drinking":         "drinking_sipping",   # alias
    "sipping":          "drinking_sipping",   # alias
    ...
}
```

### Logger pattern

```python
logger = setup_logger("module_name")
```

Mỗi module gọi một lần ở module level. `setup_logger` kiểm tra `logger.handlers` để tránh nhân đôi handler khi module được import nhiều lần.

---

## 3. Module: `prepare_dataset.py`

### Mục đích

Đọc `meta/esc50.csv` của ESC-50, lọc 6 class mục tiêu, copy file audio vào cấu trúc thư mục theo class.

### Quy trình

```
1. create_class_folders()   → tạo dataset/{class_name}/ cho 6 class
2. load_esc50_metadata()    → đọc meta/esc50.csv → DataFrame
3. filter_target_classes()  → lọc chỉ giữ 6 class, normalize tên category
4. copy_audio_files()       → copy từ ESC-50/audio/ → dataset/{class}/
5. print_dataset_stats()    → in thống kê số file mỗi class
```

### Normalize tên category

ESC-50 đôi khi dùng dấu cách hoặc dấu gạch ngang trong tên category. Hàm `filter_target_classes` normalize về chữ thường + `_` để match với `ESC50_CLASS_MAP`:

```python
df["category_normalized"] = (
    df["category"]
    .str.lower()
    .str.replace(" ", "_")
    .str.replace("-", "_")
)
```

### Output

```
dataset/
├── sneezing/        (40 files gốc)
├── breathing/       (40 files gốc)
├── coughing/        (40 files gốc)
├── laughing/        (40 files gốc)
├── snoring/         (40 files gốc)
└── drinking_sipping/(40 files gốc)
```

---

## 4. Module: `augment.py`

### Mục đích

Tăng số lượng training samples từ ~240 → ~960 bằng cách tạo 3 biến thể từ mỗi file gốc.

### 3 kỹ thuật augmentation

| Kỹ thuật | Tham số | Tác dụng |
|---|---|---|
| **Time Stretch** | rate=1.1 | Tăng tốc 10%, giữ nguyên pitch |
| **Pitch Shift** | n_steps=+2 | Tăng cao độ 2 semitone |
| **Gaussian Noise** | σ=0.008 (~25dB SNR) | Thêm nhiễu nền nhẹ |

### Tránh tạo lại file đã có

```python
if not os.path.exists(out_path):   # chỉ tạo nếu chưa có
    sf.write(out_path, aug_y, sr)
```

Điều này cho phép chạy lại `augment.py` nhiều lần mà không bị nhân đôi dữ liệu.

### Quy ước đặt tên

File gốc `sneeze_001.wav` → tạo ra:
- `sneeze_001_aug0.wav` (time stretch)
- `sneeze_001_aug1.wav` (pitch shift)
- `sneeze_001_aug2.wav` (gaussian noise)

### Lưu ý

`augment.py` được chạy **thủ công** trước `extract_features.py`. `main.py` không gọi augment tự động vì đây là bước tuỳ chọn và có thể mất nhiều thời gian.

---

## 5. Module: `preprocess.py`

### Mục đích

Chuẩn hoá tín hiệu audio thô về định dạng chuẩn trước khi trích xuất đặc trưng. Không được gọi trực tiếp từ CLI — được gọi bởi `extract_features.py`.

### Pipeline xử lý

```
load_audio()         → librosa.load(sr=22050, mono=True) → y, sr
convert_to_mono()    → np.mean(axis=0) nếu đa kênh (lớp bảo vệ)
normalize_volume()   → y / max(|y|) → biên độ [-1, 1]
trim_silence()       → librosa.effects.trim(top_db=20)
fix_length()         → cắt hoặc zero-pad về đúng sr×duration samples
```

### Tại sao cần `fix_length`?

ESC-50 đã có clip 5 giây đồng đều, nhưng sau `trim_silence` và augmentation, độ dài có thể thay đổi. `fix_length` đảm bảo tất cả samples có cùng số chiều khi trích xuất đặc trưng dựa trên thời gian (MFCC time frames).

### Error handling

`preprocess_audio` raise `FileNotFoundError` hoặc `RuntimeError` — được bắt trong `extract_features_from_file` và log warning thay vì crash toàn bộ pipeline.

---

## 6. Module: `extract_features.py`

### Mục đích

Trích xuất vector đặc trưng âm học từ mỗi file audio và lưu vào `features.csv`.

### Vector đặc trưng ~65 chiều

Hàm `extract_mfcc` (tên misleading — thực tế trích xuất nhiều hơn MFCC):

```
Nhóm 1: MFCC mean       (13 chiều) — biểu diễn phổ trung bình
Nhóm 2: MFCC std        (13 chiều) — mức biến thiên phổ
Nhóm 3: MFCC delta mean (13 chiều) — thay đổi phổ theo thời gian
Nhóm 4: ZCR             (2 chiều)  — tốc độ tín hiệu qua không (nhạy với noise)
Nhóm 5: RMS Energy      (2 chiều)  — năng lượng tổng thể
Nhóm 6: Spectral Centroid (2 chiều) — "trọng tâm" tần số (âm sáng/tối)
Nhóm 7: Spectral Rolloff  (2 chiều) — ngưỡng 85% năng lượng phổ
Nhóm 8: Chroma mean     (12 chiều) — 12 nốt nhạc chromatic
Nhóm 9: Chroma std      (12 chiều) — độ biến thiên chroma
                        ─────────
                        ≈ 71 chiều (tuỳ n_mfcc)
```

### Lý do chọn các đặc trưng này

- **MFCC**: Tiêu chuẩn vàng cho nhận dạng âm thanh, mô phỏng cách tai người xử lý âm
- **Delta MFCC**: Giúp model hiểu **sự thay đổi** theo thời gian, không chỉ trạng thái tĩnh
- **ZCR**: Phân biệt âm thanh nhiễu (sneezing, coughing) với âm ổn định (breathing, snoring)
- **RMS**: Đặc trưng về độ mạnh/yếu của âm
- **Spectral features**: Phân biệt âm tần cao (sneezing) với âm tần thấp (snoring)
- **Chroma**: Giúp khi âm thanh có tính nhạc (laughing, drinking)

### Lưu vào CSV

Mỗi file audio → 1 hàng trong CSV với cột `mfcc_0`, `mfcc_1`, ..., `mfcc_N`, `label`, `filename`.

Prefix `mfcc_` được dùng cho tất cả features (kể cả ZCR, RMS, Chroma) để đơn giản hoá code đọc trong `train_model.py`:

```python
feature_cols = [c for c in df.columns if c.startswith("mfcc_")]
```

### Visualization

`visualize_mfcc()` tạo 2 biểu đồ cho mỗi class:
- **Waveform**: Tín hiệu theo thời gian sau preprocessing
- **MFCC Heatmap**: Ma trận MFCC (n_mfcc × time_frames) — màu sắc thể hiện magnitude

---

## 7. Module: `train_model.py`

### Mục đích

Load `features.csv`, chia train/test, tìm hyperparameter tối ưu, train SVM, lưu model.

### Pipeline training

```
load_and_split()
  → đọc CSV, lấy cột mfcc_*
  → LabelEncoder: text labels → integers
  → train_test_split (stratified, 80/20)

find_best_params()  [thay vì train() tĩnh]
  → GridSearchCV over {C, gamma}
  → 5-fold StratifiedKFold
  → scoring="accuracy", n_jobs=-1
  → trả về best_estimator_ (đã fit)

save_model()
  → joblib.dump(model, svm_model.pkl)
  → joblib.dump(label_encoder, label_encoder.pkl)
```

### SVM Pipeline (StandardScaler + SVC)

```python
Pipeline([
    ("scaler", StandardScaler()),   # chuẩn hoá mean=0, std=1
    ("svm", SVC(
        kernel="rbf",               # RBF kernel: phi tuyến, phù hợp
        C=10,                       # giá trị mặc định, GridSearch sẽ override
        gamma="scale",              # = 1 / (n_features × X.var())
        probability=True,           # bật Platt scaling để xuất xác suất
        random_state=RANDOM_STATE,
    )),
])
```

**Tại sao cần StandardScaler?** SVM với RBF kernel cực kỳ nhạy với scale của features. Nếu không scale, feature có giá trị lớn (như Spectral Centroid ~1000-5000Hz) sẽ áp đảo feature nhỏ (như MFCC ~-5 đến +5).

**Tại sao dùng Pipeline thay vì scale thủ công?** Pipeline đảm bảo scaler chỉ fit trên `X_train`, không bị data leakage từ `X_test`. Khi deploy `predict.py`, chỉ cần load 1 object và gọi `model.predict(X)`.

### GridSearchCV

```python
param_grid = {
    "svm__C":     [0.1, 1, 10, 100],
    "svm__gamma": ["scale", "auto", 0.001, 0.01, 0.1],
}
```

Prefix `svm__` là syntax của sklearn Pipeline để truyền tham số vào step có tên `"svm"`.

**Thời gian chạy**: Với 4×5=20 combinations × 5-fold CV = 100 fits. Trên ~700-900 samples, mỗi fit mất < 1s → tổng ~1-3 phút.

### Tái lập kết quả

`random_state=RANDOM_STATE` được truyền vào cả `train_test_split` và `StratifiedKFold` → cùng seed luôn cho cùng split → kết quả tái lập được.

---

## 8. Module: `evaluate_model.py`

### Mục đích

Đánh giá model đã train trên tập test và lưu kết quả dạng có thể chia sẻ.

### Metrics

| Metric | Ý nghĩa |
|---|---|
| **Accuracy** | % samples dự đoán đúng tổng thể |
| **Precision** | Trong số dự đoán là class X, bao nhiêu % thực sự là X |
| **Recall** | Trong số thực sự là class X, bao nhiêu % được dự đoán đúng |
| **F1-score** | Harmonic mean của Precision và Recall |
| **Confusion Matrix** | Ma trận N×N: hàng = thực tế, cột = dự đoán |

### Confusion Matrix visualization

Tạo 2 heatmap song song:
- **Raw counts**: Số lượng tuyệt đối, dễ thấy class nào bị nhầm nhiều nhất
- **Normalized (0-1)**: Tỉ lệ trong từng class thực tế, loại bỏ ảnh hưởng của class imbalance

### Lưu ý quan trọng: cùng random_state

```python
_, X_test, _, y_test, _ = load_and_split(
    features_path, n_mfcc, test_size, random_state  # ← cùng seed với lúc train
)
```

Phải dùng cùng `random_state` với lúc train để `X_test` là đúng phần data chưa thấy khi train. Nếu seed khác nhau, model có thể bị đánh giá trên training data.

---

## 9. Module: `predict.py`

### Mục đích

Inference cho một file audio bất kỳ sau khi model đã được train.

### Quy trình

```
1. Kiểm tra file tồn tại
2. load_model() — joblib.load model + encoder
3. preprocess_audio() — pipeline preprocessing
4. extract_mfcc() — vector đặc trưng ~65 chiều
5. features.reshape(1, -1) — shape (1, n_features) cho sklearn
6. model.predict() — nhãn được mã hoá
7. le.inverse_transform() — decode về tên class
8. model.predict_proba() — xác suất từng class (Platt scaling)
```

### `predict_top_k`

Gọi `predict_single` và sort kết quả `probabilities` dict theo xác suất giảm dần, trả về k phần tử đầu.

### Xử lý model không có `predict_proba`

```python
if hasattr(model, "predict_proba"):
    probs = model.predict_proba(X)[0]
else:
    confidence = 1.0          # fallback nếu model không hỗ trợ
    prob_dict[predicted_label] = 1.0
```

`SVC(probability=True)` luôn có `predict_proba`, nhưng guard này bảo vệ nếu model được swap sang loại khác.

---

## 10. Module: `main.py`

### Mục đích

Orchestrator của toàn bộ pipeline. Không chứa logic nghiệp vụ — chỉ gọi các hàm từ `src/`.

### Hai chế độ hoạt động

**Chế độ Pipeline** (mặc định):
```bash
python main.py [--esc50_dir PATH] [--skip_*]
```

**Chế độ Predict** (khi có `--predict`):
```bash
python main.py --predict /path/to/audio.wav [--top_k K]
```

Hai chế độ **loại trừ nhau** — nếu `--predict` được truyền, pipeline không chạy.

### Skip flags và validation

Mỗi `--skip_X` flag đều kèm theo validation kiểm tra artifact của bước đó đã tồn tại chưa:

```python
if skip_extract:
    if not os.path.isfile(FEATURES_CSV):
        raise FileNotFoundError(...)   # fail sớm với thông báo rõ ràng
```

---

## 11. Luồng dữ liệu end-to-end

### Từ raw audio đến prediction

```
/path/to/ESC-50/audio/1-100032-A-0.wav   (raw ESC-50 file)
        │
        │ prepare_dataset.py
        ▼
dataset/breathing/1-100032-A-0.wav        (copy vào đúng class)
        │
        │ augment.py (tuỳ chọn)
        ▼
dataset/breathing/1-100032-A-0_aug0.wav  (time stretch variant)
dataset/breathing/1-100032-A-0_aug1.wav  (pitch shift variant)
dataset/breathing/1-100032-A-0_aug2.wav  (noise variant)
        │
        │ preprocess.py
        ▼
y = np.ndarray(110250,)  sr = 22050      (5s @ 22050Hz, normalized)
        │
        │ extract_features.py
        ▼
features = np.ndarray(~65,)              (vector đặc trưng)
        │
        │ → row trong features.csv
        ▼
mfcc_0=..., mfcc_1=..., ..., label="breathing", filename="..."
        │
        │ train_model.py
        ▼
Pipeline(StandardScaler → SVC)           (model đã train)
        │
        │ predict.py
        ▼
{"label": "breathing", "confidence": 0.87, "probabilities": {...}}
```

### Schema của features.csv

```
mfcc_0   mfcc_1   ...   mfcc_64   label             filename
------   ------         -------   -----             --------
-4.23    12.01    ...   0.003     breathing          1-100032-A-0.wav
-3.88    11.75    ...   0.007     breathing          1-100032-A-0_aug0.wav
...
```

Số cột mfcc_* phụ thuộc vào giá trị `N_MFCC` trong `utils.py` và số nhóm đặc trưng được trích xuất.

---

## 12. Câu hỏi thường gặp & Troubleshooting

### "Không tìm thấy file metadata: .../meta/esc50.csv"

ESC-50 chưa được giải nén đúng cách. Kiểm tra:
```bash
ls /path/to/ESC-50/
# Phải có: audio/   meta/   README.md
ls /path/to/ESC-50/meta/
# Phải có: esc50.csv
```

### "Không trích xuất được đặc trưng nào"

Thư mục `dataset/` trống hoặc không có file `.wav`. Chạy `prepare_dataset.py` trước, hoặc kiểm tra:
```bash
find dataset/ -name "*.wav" | wc -l
```

### Lỗi `ValueError: Thiếu cột đặc trưng`

`features.csv` được tạo bởi phiên bản cũ của code (chỉ có 13 MFCC) nhưng model mới expect ~65 features. Xoá `features.csv` và chạy lại `extract_features.py`.

### GridSearchCV mất quá lâu

Giảm số tổ hợp tham số trong `find_best_params()` trong `train_model.py`:
```python
param_grid = {
    "svm__C":     [1, 10],         # giảm từ 4 → 2 giá trị
    "svm__gamma": ["scale", 0.01], # giảm từ 5 → 2 giá trị
}
```

### Accuracy thấp

Các hướng cải thiện theo thứ tự khuyến nghị:
1. **Chạy augment.py** để tăng dataset từ 240 → 960 samples
2. **Tăng `N_MFCC`** (thử 26 hoặc 40) trong `utils.py` rồi re-extract
3. **Thử Random Forest** thay SVM (thường tốt hơn với ít data)
4. **Kiểm tra class imbalance** trong `classification_report.txt`

### `predict_proba` rất không chắc chắn (confidence thấp, phân bố đều)

Nguyên nhân: file audio test khác phân phối với training data (khác thiết bị ghi âm, khác codec, khác duration). Thử:
- Đảm bảo file test là `.wav`, mono, không nén lossy quá mạnh
- Xem `predict_single` có warning gì trong log không

### Import error khi chạy từ thư mục con

Các module dùng:
```python
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
```

Điều này thêm thư mục gốc của project vào `sys.path`. Luôn chạy từ thư mục gốc project:
```bash
cd /path/to/project
python main.py ...
# Không phải:
cd /path/to/project/src
python train_model.py ...  # ← có thể lỗi import
```

Hoặc chạy với `-m`:
```bash
python -m src.train_model
```
