from pathlib import Path

import pandas as pd
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "v1" / "processed"
ERROR_DIR = PROCESSED_DIR / "er"


def _get_segment_fn():
    """
    Dùng cùng logic tách từ như trong `data_preprocessing.py`:
    - Ưu tiên pyvi
    - Fallback underthesea
    """
    try:
        from pyvi import ViTokenizer

        return lambda t: ViTokenizer.tokenize(t) if t and str(t).strip() else ""
    except ImportError:
        from underthesea import word_tokenize

        return (
            lambda t: " ".join(word_tokenize(t)) if t and str(t).strip() else ""
        )


def _segment_text_series(series: pd.Series) -> pd.Series:
    segment_fn = _get_segment_fn()
    tqdm.pandas(desc="Word segmentation (error data)")
    return series.astype(str).progress_apply(
        lambda x: segment_fn(x.strip()) if x and str(x).strip() else ""
    )


def load_label_mappings():
    mappings_path = PROCESSED_DIR / "label_mappings.json"
    if not mappings_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {mappings_path}")
    mappings = pd.read_json(mappings_path.open("r", encoding="utf-8"))
    # pd.read_json tạo DataFrame; nhưng file hiện tại là dict thuần → đọc lại bằng json
    import json

    with open(mappings_path, "r", encoding="utf-8") as f:
        mappings = json.load(f)
    label2id = {str(k): int(v) for k, v in mappings["label2id"].items()}
    severity2id = {str(k): int(v) for k, v in mappings["severity2id"].items()}
    return label2id, severity2id


def normalize_error_df(df: pd.DataFrame, label2id, severity2id) -> pd.DataFrame:
    """
    Chuẩn hóa 1 error DataFrame về cùng schema tối thiểu để train:
    - text_segmented
    - label_id
    - severity_id

    Hỗ trợ các kiểu schema:
    - Giống synthetic_processed.csv: có cột `text`, `label`, `severity`, `text_segmented`
    - Giống train.csv gốc: `INPUT_TEXT`, `LABEL`, `SEVERITY`, `text_segmented`
    """
    df = df.copy()

    # Xác định cột text gốc
    text_col = None
    for cand in ["INPUT_TEXT", "text", "Text", "message"]:
        if cand in df.columns:
            text_col = cand
            break
    if text_col is None:
        raise ValueError(
            "Không tìm thấy cột text (INPUT_TEXT/text/...) trong file error."
        )

    # Xác định cột label/severity (string)
    label_col = "LABEL" if "LABEL" in df.columns else "label"
    severity_col = "SEVERITY" if "SEVERITY" in df.columns else "severity"
    if label_col not in df.columns or severity_col not in df.columns:
        raise ValueError("Thiếu cột LABEL/label hoặc SEVERITY/severity trong file error.")

    # Đảm bảo có text_segmented
    if "text_segmented" not in df.columns or df["text_segmented"].isna().all():
        df["text_segmented"] = _segment_text_series(df[text_col])

    # Map nhãn → id theo mappings gốc
    df["label_id"] = df[label_col].astype(str).map(label2id)
    df["severity_id"] = df[severity_col].astype(str).map(severity2id)

    before = len(df)
    df = df.dropna(subset=["text_segmented", "label_id", "severity_id"])
    df = df.astype({"label_id": int, "severity_id": int})
    after = len(df)
    if after < before:
        print(
            f"  - Loại {before - after} dòng error do nhãn không khớp mappings hoặc thiếu dữ liệu."
        )

    # Chỉ trả về các cột tối thiểu mà script train cần
    return df[["text_segmented", "label_id", "severity_id"]]


def collect_error_data(label2id, severity2id) -> pd.DataFrame:
    if not ERROR_DIR.exists():
        raise FileNotFoundError(
            f"Thư mục error data không tồn tại: {ERROR_DIR}. Hãy đặt 3 file CSV lỗi vào đây."
        )

    csv_files = [
        p for p in ERROR_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".csv"
    ]
    if not csv_files:
        raise FileNotFoundError(
            f"Không tìm thấy file CSV nào trong {ERROR_DIR}. Hãy đặt 3 file error (*.csv) vào thư mục này."
        )

    all_parts = []
    print(f"Tìm thấy {len(csv_files)} file error trong {ERROR_DIR}:")
    for path in csv_files:
        print(f"  - Đang xử lý: {path.name}")
        df_raw = pd.read_csv(path, encoding="utf-8")
        df_norm = normalize_error_df(df_raw, label2id, severity2id)
        print(f"    → Sau chuẩn hóa còn {len(df_norm)} dòng.")
        all_parts.append(df_norm)

    return pd.concat(all_parts, ignore_index=True)


def main():
    # 1. Đọc train gốc và label_mappings
    train_path = PROCESSED_DIR / "train.csv"
    if not train_path.exists():
        raise FileNotFoundError(f"Không tìm thấy {train_path}")

    print(f"Đang đọc train gốc từ: {train_path}")
    train_df = pd.read_csv(train_path, encoding="utf-8")

    label2id, severity2id = load_label_mappings()

    # Giữ lại các cột tối thiểu dùng cho train
    base_cols = ["text_segmented", "label_id", "severity_id"]
    missing = [c for c in base_cols if c not in train_df.columns]
    if missing:
        raise ValueError(f"train.csv thiếu các cột bắt buộc: {missing}")

    train_core = train_df[base_cols].copy()
    print(f"  - Số dòng train gốc: {len(train_core)}")

    # 2. Thu thập & chuẩn hóa toàn bộ error data
    print(f"Đang thu thập error data từ: {ERROR_DIR}")
    er_df = collect_error_data(label2id, severity2id)
    print(f"  - Tổng số dòng error sau chuẩn hóa: {len(er_df)}")

    # 3. Gộp & shuffle
    combined = pd.concat([train_core, er_df], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"  - Tổng số dòng train_v2 sau gộp: {len(combined)}")

    # 4. Lưu ra train_v2.csv trong cùng thư mục processed
    out_path = PROCESSED_DIR / "train_v2.csv"
    combined.to_csv(out_path, index=False, encoding="utf-8")
    print(f"Đã lưu train_v2.csv tại: {out_path}")
    print(
        "Bạn có thể dùng file này cho lần train 2 (ví dụ: copy/đổi tên thành train.csv hoặc sửa script train để trỏ tới train_v2.csv)."
    )


if __name__ == "__main__":
    main()

