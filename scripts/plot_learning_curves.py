from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Plot learning curves from training_history.csv")
    parser.add_argument(
        "--input",
        type=str,
        default=str(project_root / "artifacts" / "kaggle_runs" / "kaggle1" / "working" / "checkpoints" / "training_history.csv"),
        help="Path to training_history.csv",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(project_root / "reports" / "figures"),
        help="Output directory for PNG files",
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    if not input_path.exists():
        raise FileNotFoundError(f"training_history.csv not found: {input_path}")

    df = pd.read_csv(input_path)
    required_cols = ["epoch", "train_loss", "val_loss", "val_acc_label", "val_acc_severity"]
    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {input_path}: {missing}")

    epochs = df["epoch"].tolist()
    train_loss = df["train_loss"].tolist()
    val_loss = df["val_loss"].tolist()
    val_acc_label = df["val_acc_label"].tolist()
    val_acc_severity = df["val_acc_severity"].tolist()

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(style="whitegrid", context="talk")

    # 1) Training/Validation Loss curves
    plt.figure(figsize=(10, 6))
    plt.plot(epochs, train_loss, marker="o", linewidth=2.5, color="#1f77b4", label="Train Loss")
    plt.plot(epochs, val_loss, marker="s", linewidth=2.5, color="#ff7f0e", label="Val Loss")
    plt.title("Training and Validation Loss over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.grid(True, which="both", linestyle="--", linewidth=0.8, alpha=0.35)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "training_loss_curve.png", dpi=400, bbox_inches="tight")
    plt.close()

    # 2) Validation Accuracy curves (Label vs Severity)
    plt.figure(figsize=(10, 6))
    plt.plot(
        epochs,
        val_acc_label,
        marker="o",
        linewidth=2.5,
        color="#2ca02c",
        label="Val Accuracy (LABEL/Khoa)",
    )
    plt.plot(
        epochs,
        val_acc_severity,
        marker="s",
        linewidth=2.5,
        color="#d62728",
        label="Val Accuracy (SEVERITY/Mức độ)",
    )
    plt.title("Validation Accuracy over Epochs")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.ylim(0.0, 1.01)
    plt.grid(True, which="both", linestyle="--", linewidth=0.8, alpha=0.35)
    plt.legend(loc="lower right", frameon=True)
    plt.tight_layout()
    plt.savefig(out_dir / "accuracy_curve.png", dpi=400, bbox_inches="tight")
    plt.close()

    print(f"Saved: {(out_dir / 'training_loss_curve.png').as_posix()}")
    print(f"Saved: {(out_dir / 'accuracy_curve.png').as_posix()}")


if __name__ == "__main__":
    main()

