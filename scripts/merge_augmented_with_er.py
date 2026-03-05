from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
BASE_FILE = PROJECT_ROOT / "data" / "raw" / "Triage_Dataset_Augmented.csv"
ER_DIR = PROJECT_ROOT / "data" / "processed" / "v1" / "processed" / "er"
OUT_FILE = PROJECT_ROOT / "data" / "raw" / "Triage_Dataset_Augmented_v2.csv"


def main():
    if not BASE_FILE.exists():
        raise FileNotFoundError(f"Base file not found: {BASE_FILE}")
    if not ER_DIR.exists():
        raise FileNotFoundError(f"Error directory not found: {ER_DIR}")

    print(f"Reading base data from: {BASE_FILE}")
    base_df = pd.read_csv(BASE_FILE, encoding="utf-8")
    print(f"  - Base rows: {len(base_df)}")

    csv_files = sorted([p for p in ER_DIR.iterdir() if p.is_file() and p.suffix.lower() == ".csv"])
    if not csv_files:
        raise FileNotFoundError(f"Không tìm thấy file .csv nào trong {ER_DIR}")

    er_parts = []
    print(f"Found {len(csv_files)} error CSV files in {ER_DIR}:")
    for p in csv_files:
        print(f"  - Loading: {p.name}")
        df = pd.read_csv(p, encoding="utf-8")

        # Chuẩn hóa schema: đảm bảo cùng cột với base (cột thiếu sẽ được tạo thêm).
        # Nếu file error có thêm cột mới, chúng cũng sẽ xuất hiện trong output.
        all_cols = list(dict.fromkeys(list(base_df.columns) + [c for c in df.columns if c not in base_df.columns]))
        base_df_aligned = base_df.reindex(columns=all_cols)
        df_aligned = df.reindex(columns=all_cols)

        # Cập nhật base_df theo schema mở rộng để dùng cho các file sau
        base_df = base_df_aligned
        er_parts.append(df_aligned)
        print(f"    -> Rows: {len(df_aligned)}")

    combined = pd.concat([base_df] + er_parts, ignore_index=True)
    print(f"Total rows after merge (base + error): {len(combined)}")

    combined.to_csv(OUT_FILE, index=False, encoding="utf-8")
    print(f"Saved merged file to: {OUT_FILE}")
    print("You can now run data_preprocessing.py on this file to build new train/val/test.")


if __name__ == "__main__":
    main()

