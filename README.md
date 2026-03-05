## ViHealthBERT Triage – Project Overview

### 1. Mục tiêu dự án

- **Bài toán**: Chatbot điều phối Nhi khoa, phân loại:
  - **Khoa điều phối (`LABEL`)**: Dermatology, ENT, Gastroenterology, Others, Respiratory.
  - **Mức độ (`SEVERITY`)**: mild, moderate, severe.
- **Mô hình**: `demdecuong/vihealthbert-base-word` với kiến trúc **multi-task**:
  - Backbone BERT (ViHealthBERT).
  - 2 head tuyến tính: `head_label`, `head_severity` nhận vector `[CLS]`.

### 2. Cấu trúc thư mục chính

- `data/raw/Triage_Dataset_Augmented.csv`: dataset gốc (v1).
- `data/raw/Triage_Dataset_Augmented_v2.csv`: dataset đã gộp thêm noise (không dấu, sai chính tả, câu dài) từ `data/processed/v1/processed/er/*`.
- `data/processed/v1/processed/`:
  - `train.csv`, `val.csv`, `test.csv`: dữ liệu đã tách từ + mã hóa nhãn (lần train 1).
  - `label_mappings.json`: ánh xạ `LABEL`/`SEVERITY` ↔ id.
- `data/processed/v2/processed_v2/`:
  - `train.csv`, `val.csv`, `test.csv`, `label_mappings.json`: bộ đã preprocess từ v2 (10,000 dòng) – dùng cho train lần 2 local.
- `data/processed/v1/processed/er/`:
  - `khong_dau.csv`, `long.csv`, `sai_chinh_ta.csv`: các mẫu lỗi “phụ huynh nhắn sai / không dấu / câu dài”.
- `artifacts/checkpoints/local/checkpoints/best.pt`: checkpoint tốt nhất lần train local.
- `artifacts/kaggle_runs/`: artefact tải từ Kaggle (processed/checkpoints/evaluation...).
- Scripts chạy nằm trong `scripts/`:
  - `scripts/data_preprocessing.py`: tiền xử lý, tách từ, chia train/val/test.
  - `scripts/train_vihealthbert.py`: fine-tune (local).
  - `scripts/evaluate.py`: evaluate trên test ID.
  - `scripts/evaluate_synthetic.py`: evaluate trên `data/raw/synthetic_test.csv`.
  - `scripts/evaluate_checkpoint.py`: evaluate 1 checkpoint bất kỳ trên 1 thư mục processed.
  - `scripts/inference.py`: suy luận tương tác (CLI).
- `Cursor_Task_Spec.md`, `Cursor_Inference_Spec.md`, `Cursor_Evaluation_Spec.md`: đặc tả yêu cầu giảng viên.
- `Project_Status_RP3.md`: báo cáo tiến độ RP3 (Project Status).
- `requirements.txt`: danh sách thư viện chính.

### 3. Quy trình chạy LOCAL (lần train 1)

1. **Tiền xử lý dữ liệu v1** (nếu cần chạy lại):

   ```bash
   cd D:\duan\232
   python scripts/data_preprocessing.py data/raw/Triage_Dataset_Augmented.csv --output-dir data/processed/v1/processed
   ```

2. **Train ViHealthBERT (lần 1)**:

   ```bash
   python scripts/train_vihealthbert.py --processed-dir data/processed/v1/processed --output-dir artifacts/checkpoints/local/checkpoints
   ```

3. **Evaluate trên test ID**:

   ```bash
   python scripts/evaluate.py
   ```

   - Kết quả: `reports/evaluation_report.txt`, `reports/figures/confusion_matrix_khoa.png`, `reports/figures/confusion_matrix_severity.png`.

4. **Evaluate trên synthetic OOD**:

   ```bash
   python scripts/evaluate_synthetic.py
   ```

   - Kết quả: `reports/synthetic_report.txt`, `reports/figures/synthetic_cm_khoa.png`, `reports/figures/synthetic_cm_severity.png`.

5. **Inference tương tác**:

   ```bash
   python scripts/inference.py
   ```

   - Nhập câu mô tả triệu chứng, script trả về JSON chứa `Khoa_Điều_Phối`, `Mức_Độ` và tỉ lệ phần trăm.

### 4. Quy trình tạo DATASET V2 (noise injection) & train lần 2

**Cách 1 – Gộp ngay từ CSV gốc + bộ lỗi (đã dùng cho Kaggle):**

1. Đảm bảo các file lỗi đã ở `data/processed/v1/processed/er/khong_dau.csv`, `data/processed/v1/processed/er/long.csv`, `data/processed/v1/processed/er/sai_chinh_ta.csv`.
2. Gộp thành dataset 10k dòng:

   ```bash
   python scripts/merge_augmented_with_er.py
   # sinh: Triage_Dataset_Augmented_v2.csv
   ```

3. Tiền xử lý v2:

   ```bash
   python scripts/data_preprocessing.py data/raw/Triage_Dataset_Augmented_v2.csv --output-dir data/processed/v2/processed_v2
   ```

4. Train lần 2 (local, nếu muốn):

   ```bash
   python scripts/train_vihealthbert.py --processed-dir data/processed/v2/processed_v2 --output-dir artifacts/checkpoints/local/checkpoints_v2
   ```

**Cách 2 – Only augment train (dùng `train_v2.csv`):**

1. Từ `data/processed/v1/processed/train.csv` hiện tại và `data/processed/v1/processed/er/*`, sinh train_v2:

   ```bash
   python scripts/prepare_train_v2.py
   # sinh: data/processed/v1/processed/train_v2.csv
   ```

2. Tuỳ chọn:
   - Đổi tên `train_v2.csv` → `train.csv` trước khi train lại, hoặc
   - Sửa nhẹ `train_vihealthbert.py` để đọc `train_v2.csv`.

### 5. Quy trình trên KAGGLE (train lần 2)

1. Tạo Kaggle Dataset chứa `Triage_Dataset_Augmented_v2.csv`.
2. Trong Notebook Kaggle:
   - Dùng bản `data_preprocessing.py` dành cho Kaggle để sinh `/kaggle/working/processed/{train,val,test}.csv`.
   - Dùng script train Kaggle (phiên bản `train_vihealthbert.py` hard-code đường dẫn `/kaggle/working/processed`).
3. Sau khi train xong, tải về:
   - `/kaggle/working/processed/*` → `D:\duan\232\kaggle\working\processed\`
   - `/kaggle/working/checkpoints/best.pt` → `D:\duan\232\kaggle\working\checkpoints\best.pt`

4. Đánh giá checkpoint Kaggle tại local:

   ```bash
   python evaluate_checkpoint.py ^
     --processed-dir "D:\duan\232\kaggle\working\processed" ^
     --checkpoint    "D:\duan\232\kaggle\working\checkpoints\best.pt" ^
     --out-dir       "D:\duan\232\kaggle\working\evaluation"
   ```

   - Kết quả: `evaluation_report_checkpoint.txt`, `cm_label.png`, `cm_severity.png`.

### 6. Việc cần làm tiếp (theo barem RP3)

- Bổ sung:
  - 5-fold Cross-Validation và lưu kết quả.
  - Early stopping + logging đầy đủ (loss/accuracy curves).
  - Phần báo cáo về Quantization (FP16/INT8) và Human-in-the-loop.
- Kiểm tra:
  - Data leakage giữa train/test (đặc biệt với dataset v2 và Kaggle).

