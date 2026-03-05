from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_FILE = PROJECT_ROOT / "data" / "raw" / "Triage_Dataset_Augmented.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "v1" / "processed"
ERROR_DIR = PROCESSED_DIR / "er"


TEXT_COL = "INPUT_TEXT"
LABEL_COL = "LABEL"
SEVERITY_COL = "SEVERITY"
CLASS_ID_COL = "CLASS_ID"
SOURCE_COL = "SOURCE"


def _get_segment_fn():
    """Word segmentation: prefer pyvi, fallback underthesea."""
    try:
        from pyvi import ViTokenizer

        return lambda t: ViTokenizer.tokenize(t) if t and str(t).strip() else ""
    except ImportError:
        from underthesea import word_tokenize

        return (
            lambda t: " ".join(word_tokenize(t)) if t and str(t).strip() else ""
        )


def _segment_series(text_series: pd.Series) -> pd.Series:
    seg_fn = _get_segment_fn()
    tqdm.pandas(desc="Word segmentation")
    return text_series.astype(str).progress_apply(
        lambda x: seg_fn(str(x).strip()) if str(x).strip() else ""
    )


def build_label_mappings(df: pd.DataFrame) -> dict:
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


def make_case_key(df: pd.DataFrame) -> pd.Series:
    """Tạo key duy nhất cho từng ca để tránh data leakage."""
    return (
        df[SOURCE_COL].astype(str)
        + "||"
        + df[CLASS_ID_COL].astype(str)
        + "||"
        + df[LABEL_COL].astype(str)
        + "||"
        + df[SEVERITY_COL].astype(str)
    )


def add_seg_and_ids(df: pd.DataFrame, mappings: dict) -> pd.DataFrame:
    out = df.copy()
    out["text_segmented"] = _segment_series(out[TEXT_COL])
    out["label_id"] = out[LABEL_COL].astype(str).map(mappings["label2id"])
    out["severity_id"] = out[SEVERITY_COL].astype(str).map(mappings["severity2id"])
    out = out.dropna(subset=["text_segmented", "label_id", "severity_id"])
    out = out.astype({"label_id": int, "severity_id": int})
    return out


def load_error_frames() -> list[pd.DataFrame]:
    if not ERROR_DIR.exists():
        raise FileNotFoundError(f"Error directory not found: {ERROR_DIR}")

    paths = [
        ERROR_DIR / "khong_dau.csv",
        ERROR_DIR / "long.csv",
        ERROR_DIR / "sai_chinh_ta.csv",
    ]
    frames: list[pd.DataFrame] = []
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Error file missing: {p}")
        df = pd.read_csv(p, encoding="utf-8")
        frames.append(df)
    return frames


def main() -> None:
    # Step 1: Load clean base data (2,500 rows)
    base_path = BASE_FILE
    if not base_path.exists():
        raise FileNotFoundError(f"Base file not found: {base_path}")

    print(f"Reading base data from: {base_path}")
    df = pd.read_csv(base_path, encoding="utf-8")
    print(f"  - Base rows: {len(df)}")

    for col in (TEXT_COL, LABEL_COL, SEVERITY_COL, CLASS_ID_COL, SOURCE_COL):
        if col not in df.columns:
            raise ValueError(f"Missing required column in base data: {col}")

    # Step 2: Split BEFORE noise injection (80/10/10, stratified by LABEL)
    print("Splitting into train_clean / val_clean / test_clean (80/10/10)...")
    train_val, test_clean = train_test_split(
        df,
        test_size=0.1,
        stratify=df[LABEL_COL],
        random_state=42,
    )
    val_size = 0.1 / (0.8 + 0.1)  # 0.1111...
    train_clean, val_clean = train_test_split(
        train_val,
        test_size=val_size,
        stratify=train_val[LABEL_COL],
        random_state=42,
    )

    print(
        f"  - train_clean: {len(train_clean)}, "
        f"val_clean: {len(val_clean)}, test_clean: {len(test_clean)}"
    )

    # Build label mappings from the full clean dataset
    mappings = build_label_mappings(df)

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    # Add segmentation + ids and save val/test (never receive noise)
    print("Adding segmentation + ids for val_clean & test_clean...")
    val_ready = add_seg_and_ids(val_clean, mappings)
    test_ready = add_seg_and_ids(test_clean, mappings)

    val_ready.to_csv(PROCESSED_DIR / "val.csv", index=False, encoding="utf-8")
    test_ready.to_csv(PROCESSED_DIR / "test.csv", index=False, encoding="utf-8")
    print(
        f"Saved clean validation to: {PROCESSED_DIR / 'val.csv'} "
        f"({len(val_ready)} rows)"
    )
    print(
        f"Saved clean test to: {PROCESSED_DIR / 'test.csv'} "
        f"({len(test_ready)} rows)"
    )

    # Save mappings (overwrite to reflect current base)
    with open(PROCESSED_DIR / "label_mappings.json", "w", encoding="utf-8") as f:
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

    # Step 3: Inject noise ONLY into train_clean
    print("Loading noisy error data from processed/er/ ...")
    error_frames = load_error_frames()
    err_all = pd.concat(error_frames, ignore_index=True)
    print(f"  - Total error rows (all files): {len(err_all)}")

    # Compute keys for each split
    train_keys = set(make_case_key(train_clean))
    val_keys = set(make_case_key(val_clean))
    test_keys = set(make_case_key(test_clean))
    forbidden_keys = val_keys.union(test_keys)

    # Keys allowed to receive noise (only train, not val/test)
    allowed_train_keys = train_keys.difference(forbidden_keys)

    err_all["case_key"] = make_case_key(err_all)
    err_for_train = err_all[err_all["case_key"].isin(allowed_train_keys)].copy()
    print(f"  - Error rows mapped to train_clean only: {len(err_for_train)}")

    # Step 4: Merge train_clean with filtered noisy rows, then segment + map
    print("Preparing train_clean with segmentation + ids...")
    train_ready = add_seg_and_ids(train_clean, mappings)

    print("Preparing noisy error rows for train (segmentation + ids)...")
    err_for_train_ready = add_seg_and_ids(err_for_train, mappings)

    combined = pd.concat([train_ready, err_for_train_ready], ignore_index=True)
    combined = combined.sample(frac=1.0, random_state=42).reset_index(drop=True)
    print(f"  - Final train rows (clean + noise): {len(combined)}")

    combined.to_csv(PROCESSED_DIR / "train.csv", index=False, encoding="utf-8")
    print(f"Saved final train to: {PROCESSED_DIR / 'train.csv'}")
    print("Data leakage fix pipeline completed.")


if __name__ == "__main__":
    main()

