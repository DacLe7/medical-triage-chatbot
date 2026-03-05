from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder

try:
    from xgboost import XGBClassifier
except ImportError:  # pragma: no cover - dependency hint for user
    print(
        "[baseline_5fold_cv] xgboost is not installed in this environment.\n"
        "Please run the following command in your terminal, then rerun this script:\n"
        "    pip install xgboost",
    )
    sys.exit(1)

try:
    from pyvi import ViTokenizer
except ImportError as e:  # pragma: no cover
    print(
        "[baseline_5fold_cv] Thiếu thư viện pyvi. "
        "Hãy cài bằng: pip install pyvi",
        file=sys.stderr,
    )
    raise


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_FILE = PROJECT_ROOT / "data" / "raw" / "Triage_Dataset_Augmented.csv"
REPORT_PATH = PROJECT_ROOT / "reports" / "baseline_5fold_report.txt"


def word_segment(text: str) -> str:
    if pd.isna(text):
        return ""
    s = str(text).strip()
    if not s:
        return ""
    return ViTokenizer.tokenize(s)


def run_5fold_cv(task_name: str, texts: pd.Series, labels: pd.Series, n_splits: int = 5):
    """
    Chạy 5-fold StratifiedKFold cho một task (LABEL hoặc SEVERITY).
    Mỗi fold:
      - Fit TfidfVectorizer trên train text
      - Train XGBClassifier
      - Tính accuracy trên fold-val
    """
    le = LabelEncoder()
    y_all = le.fit_transform(labels.astype(str))

    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    acc_list: list[float] = []

    print(f"\n===== 5-Fold CV for task: {task_name} =====")

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(texts, y_all), start=1):
        X_train_text = texts.iloc[train_idx]
        X_val_text = texts.iloc[val_idx]

        # Fit TF-IDF on train fold only (tránh leakage)
        vectorizer = TfidfVectorizer(max_features=5000)
        X_train = vectorizer.fit_transform(X_train_text)
        X_val = vectorizer.transform(X_val_text)

        y_train = y_all[train_idx]
        y_val = y_all[val_idx]

        model = XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.9,
            objective="multi:softprob",
            eval_metric="mlogloss",
            tree_method="hist",
            random_state=42,
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_val)
        acc = accuracy_score(y_val, y_pred)
        acc_list.append(acc)
        print(f"Fold {fold_idx}: accuracy = {acc:.4f}")

    acc_mean = float(np.mean(acc_list))
    acc_std = float(np.std(acc_list))
    print(f"Mean accuracy ({task_name}) = {acc_mean:.4f} ± {acc_std:.4f}")

    return acc_list, acc_mean, acc_std


def main() -> None:
    base_path = BASE_FILE
    if not base_path.exists():
        raise FileNotFoundError(f"Không tìm thấy file dữ liệu gốc: {base_path}")

    print(f"Đang đọc dữ liệu gốc từ: {base_path}")
    df = pd.read_csv(base_path, encoding="utf-8")
    print(f"  - Tổng số dòng ban đầu: {len(df)}")

    # Bỏ NaN/blank ở các cột bắt buộc
    df = df.dropna(subset=["INPUT_TEXT", "LABEL", "SEVERITY"])
    df = df[df["INPUT_TEXT"].astype(str).str.strip() != ""]
    df = df.reset_index(drop=True)
    print(f"  - Sau khi loại NaN/blank: {len(df)} dòng")

    # Word segmentation cho baseline
    print("Đang tách từ (pyvi) cho cột INPUT_TEXT ...")
    tqdm_series = df["INPUT_TEXT"].progress_apply if hasattr(
        df["INPUT_TEXT"], "progress_apply"
    ) else df["INPUT_TEXT"].apply
    # Sử dụng trực tiếp apply để tránh phụ thuộc tqdm.notebook trong môi trường lạ
    df["text_segmented"] = df["INPUT_TEXT"].apply(word_segment)

    texts = df["text_segmented"]

    # 5-fold cho LABEL
    acc_label_list, acc_label_mean, acc_label_std = run_5fold_cv(
        "LABEL", texts, df["LABEL"]
    )

    # 5-fold cho SEVERITY
    acc_sev_list, acc_sev_mean, acc_sev_std = run_5fold_cv(
        "SEVERITY", texts, df["SEVERITY"]
    )

    # Ghi report ra file
    print(f"\nĐang ghi báo cáo baseline vào: {REPORT_PATH}")
    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("=== Baseline 5-Fold Cross Validation Report ===\n")
        f.write(f"Source file: {base_path}\n")
        f.write("Model: TF-IDF (max_features=5000) + XGBClassifier\n\n")

        f.write("Task: LABEL (Khoa)\n")
        for i, acc in enumerate(acc_label_list, start=1):
            f.write(f"  Fold {i}: accuracy = {acc:.4f}\n")
        f.write(
            f"  Mean accuracy (LABEL): {acc_label_mean:.4f} ± {acc_label_std:.4f}\n\n"
        )

        f.write("Task: SEVERITY (Mức độ)\n")
        for i, acc in enumerate(acc_sev_list, start=1):
            f.write(f"  Fold {i}: accuracy = {acc:.4f}\n")
        f.write(
            f"  Mean accuracy (SEVERITY): {acc_sev_mean:.4f} ± {acc_sev_std:.4f}\n"
        )

    print("Hoàn tất baseline 5-fold CV.")
    print(f"Báo cáo lưu tại: {REPORT_PATH}")


if __name__ == "__main__":
    main()

