# -*- coding: utf-8 -*-
"""
Tiền xử lý dữ liệu Triage: đọc CSV (hoặc Excel), tách từ tiếng Việt (pyvi/underthesea), chia Train/Val/Test.
Theo Cursor_Task_Spec.md: input Triage_Dataset_Augmented.csv, output train/val/test + label_mappings.json.
"""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# Cột bắt buộc
TEXT_COL = "INPUT_TEXT"
LABEL_COL = "LABEL"
SEVERITY_COL = "SEVERITY"
CLASS_ID_COL = "CLASS_ID"

# Tỷ lệ mặc định theo spec: 80% train, 10% val, 10% test
DEFAULT_SPLIT = (0.8, 0.1, 0.1)

# Word segmentation: ưu tiên pyvi (theo spec), fallback underthesea
def _get_segment_fn():
    try:
        from pyvi import ViTokenizer
        return lambda t: ViTokenizer.tokenize(t) if t and str(t).strip() else ""
    except ImportError:
        from underthesea import word_tokenize
        return lambda t: " ".join(word_tokenize(t)) if t and str(t).strip() else ""


def load_data(path: str) -> pd.DataFrame:
    """Đọc dữ liệu từ file CSV hoặc Excel (.xlsx)."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Không tìm thấy file: {path}")

    suffix = path.suffix.lower()
    if suffix == ".csv":
        df = pd.read_csv(path, encoding="utf-8")
    elif suffix in (".xlsx", ".xls"):
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Định dạng chưa hỗ trợ: {suffix}. Dùng .csv hoặc .xlsx")

    for col in (TEXT_COL, LABEL_COL, SEVERITY_COL):
        if col not in df.columns:
            raise ValueError(f"Thiếu cột bắt buộc: {col}")
    return df


def segment_text(text: str, segment_fn=None) -> str:
    """
    Tách từ tiếng Việt: ưu tiên pyvi (ViTokenizer.tokenize → dạng "đi_tướt"), fallback underthesea (từ cách nhau space).
    Đầu vào: chuỗi thô. Đầu ra: chuỗi đã tách từ (phù hợp ViHealthBERT word-level).
    """
    if pd.isna(text) or not str(text).strip():
        return ""
    if segment_fn is None:
        segment_fn = _get_segment_fn()
    return segment_fn(str(text).strip())


def preprocess_df(df: pd.DataFrame, segment: bool = True) -> pd.DataFrame:
    """
    Chuẩn hóa và tách từ toàn bộ dataframe.
    segment=True: dùng pyvi (hoặc underthesea) cho cột INPUT_TEXT. Loại bỏ dòng thiếu text/nhãn.
    """
    out = df[[TEXT_COL, LABEL_COL, SEVERITY_COL]].copy()
    if CLASS_ID_COL in df.columns:
        out[CLASS_ID_COL] = df[CLASS_ID_COL]

    out = out.dropna(subset=[TEXT_COL, LABEL_COL, SEVERITY_COL])
    out = out[out[TEXT_COL].astype(str).str.strip() != ""]

    if segment:
        segment_fn = _get_segment_fn()
        tqdm.pandas(desc="Word segmentation")
        out["text_segmented"] = out[TEXT_COL].progress_apply(lambda x: segment_text(x, segment_fn))
    else:
        out["text_segmented"] = out[TEXT_COL].astype(str).str.strip()

    return out.reset_index(drop=True)


def build_label_mappings(df: pd.DataFrame):
    """Tạo dict map LABEL -> id và SEVERITY -> id (và ngược lại)."""
    labels = sorted(df[LABEL_COL].dropna().unique().tolist())
    severities = sorted(df[SEVERITY_COL].dropna().unique().tolist())

    label2id = {str(l): i for i, l in enumerate(labels)}
    id2label = {i: str(l) for i, l in enumerate(labels)}
    severity2id = {str(s): i for i, s in enumerate(severities)}
    id2severity = {i: str(s) for i, s in enumerate(severities)}

    return {
        "label2id": label2id,
        "id2label": id2label,
        "severity2id": severity2id,
        "id2severity": id2severity,
        "num_labels": len(labels),
        "num_severity": len(severities),
    }


def split_data(
    df: pd.DataFrame,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    stratify_col: str = LABEL_COL,
    random_state: int = 42,
):
    """Chia Train / Val / Test (stratified theo stratify_col)."""
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 1e-6

    train_val, test_df = train_test_split(
        df,
        test_size=test_ratio,
        stratify=df[stratify_col],
        random_state=random_state,
    )
    val_size = val_ratio / (train_ratio + val_ratio)
    train_df, val_df = train_test_split(
        train_val,
        test_size=val_size,
        stratify=train_val[stratify_col],
        random_state=random_state,
    )
    return train_df, val_df, test_df


def main():
    parser = argparse.ArgumentParser(description="Tiền xử lý Triage dataset")
    parser.add_argument(
        "input_path",
        type=str,
        nargs="?",
        default=str(Path("data") / "raw" / "Triage_Dataset_Augmented.csv"),
        help="Đường dẫn file CSV hoặc Excel",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path("data") / "processed" / "v1" / "processed"),
        help="Thư mục lưu output (train/val/test + label_mappings.json)",
    )
    parser.add_argument(
        "--train",
        type=float,
        default=DEFAULT_SPLIT[0],
        help="Tỷ lệ train",
    )
    parser.add_argument(
        "--val",
        type=float,
        default=DEFAULT_SPLIT[1],
        help="Tỷ lệ validation",
    )
    parser.add_argument(
        "--test",
        type=float,
        default=DEFAULT_SPLIT[2],
        help="Tỷ lệ test",
    )
    parser.add_argument(
        "--no-segment",
        action="store_true",
        help="Không chạy word segmentation (dùng text gốc)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed cho split",
    )
    args = parser.parse_args()

    df = load_data(args.input_path)
    df = preprocess_df(df, segment=not args.no_segment)

    mappings = build_label_mappings(df)
    # Mã hóa nhãn thành số nguyên (label_id, severity_id) theo spec
    df["label_id"] = df[LABEL_COL].astype(str).map(mappings["label2id"])
    df["severity_id"] = df[SEVERITY_COL].astype(str).map(mappings["severity2id"])
    df = df.dropna(subset=["label_id", "severity_id"]).astype({"label_id": int, "severity_id": int})

    train_df, val_df, test_df = split_data(
        df,
        train_ratio=args.train,
        val_ratio=args.val,
        test_ratio=args.test,
        random_state=args.seed,
    )

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    for name, part in [("train", train_df), ("val", val_df), ("test", test_df)]:
        part.to_csv(out_dir / f"{name}.csv", index=False, encoding="utf-8")

    # Lưu ánh xạ label_to_id, severity_to_id để train/inference dùng sau
    with open(out_dir / "label_mappings.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "label2id": mappings["label2id"],
                "id2label": mappings["id2label"],
                "severity2id": mappings["severity2id"],
                "id2severity": mappings["id2severity"],
                "num_labels": mappings["num_labels"],
                "num_severity": mappings["num_severity"],
            },
            f,
            ensure_ascii=False,
            indent=2,
        )

    print(f"Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}")
    print(f"Output: {out_dir.absolute()}")
    print(f"num_labels={mappings['num_labels']}, num_severity={mappings['num_severity']}")


if __name__ == "__main__":
    main()
