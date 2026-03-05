#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Preprocess synthetic_test.csv and evaluate ViHealthBERT model on it.
"""

from pathlib import Path

import json
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoModel, AutoTokenizer
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from pyvi import ViTokenizer

import matplotlib.pyplot as plt
import seaborn as sns


PROJECT_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_RAW_CSV = PROJECT_ROOT / "data" / "raw" / "synthetic_test.csv"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed" / "v1" / "processed"
SYNTHETIC_PROCESSED_CSV = PROCESSED_DIR / "synthetic_processed.csv"
MAPPINGS_PATH = PROCESSED_DIR / "label_mappings.json"
MODEL_PATH = PROJECT_ROOT / "artifacts" / "checkpoints" / "local" / "checkpoints" / "best.pt"

CONFUSION_PNG_KHOA = PROJECT_ROOT / "reports" / "figures" / "synthetic_cm_khoa.png"
CONFUSION_PNG_SEVERITY = PROJECT_ROOT / "reports" / "figures" / "synthetic_cm_severity.png"
REPORT_PATH = PROJECT_ROOT / "reports" / "synthetic_report.txt"

PRETRAINED_MODEL_NAME = "demdecuong/vihealthbert-base-word"


def preprocess_synthetic():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)

    df = pd.read_csv(SYNTHETIC_RAW_CSV)

    # text_segmented
    df["text_segmented"] = df["text"].astype(str).apply(lambda x: ViTokenizer.tokenize(x))

    # Load mappings
    with open(MAPPINGS_PATH, "r", encoding="utf-8") as f:
        mappings = json.load(f)

    id2label = mappings["id2label"]
    id2severity = mappings["id2severity"]

    # Build reverse mapping from name to id using id2* and strip()
    label_name_to_id = {v.strip(): int(k) for k, v in id2label.items()}
    severity_name_to_id = {v.strip(): int(k) for k, v in id2severity.items()}

    # Map label / severity text to ids (strip to avoid extra spaces)
    df["label_id"] = df["label"].astype(str).apply(lambda x: label_name_to_id[x.strip()])
    df["severity_id"] = df["severity"].astype(str).apply(lambda x: severity_name_to_id[x.strip()])

    df.to_csv(SYNTHETIC_PROCESSED_CSV, index=False, encoding="utf-8")
    return df


class ViHealthBERTTwoHeads(torch.nn.Module):
    def __init__(self, pretrained_model_name, num_labels, num_severities):
        super(ViHealthBERTTwoHeads, self).__init__()
        self.backbone = AutoModel.from_pretrained(pretrained_model_name)
        self.dropout = torch.nn.Dropout(0.1)
        self.head_label = torch.nn.Linear(self.backbone.config.hidden_size, num_labels)
        self.head_severity = torch.nn.Linear(self.backbone.config.hidden_size, num_severities)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits_label = self.head_label(cls_output)
        logits_severity = self.head_severity(cls_output)
        return logits_label, logits_severity


class TriageDataset(Dataset):
    def __init__(self, texts, labels, severities, tokenizer, max_len: int = 256):
        self.texts = list(texts)
        self.labels = list(labels)
        self.severities = list(severities)
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = self.labels[idx]
        severity = self.severities[idx]
        encoding = self.tokenizer(
            text, truncation=True, max_length=self.max_len,
            padding='max_length', return_tensors='pt'
        )
        return {
            'text': text,
            'input_ids': encoding['input_ids'].squeeze(0),
            'attention_mask': encoding['attention_mask'].squeeze(0),
            'label_id': torch.tensor(label, dtype=torch.long),
            'severity_id': torch.tensor(severity, dtype=torch.long)
        }


def build_confusion_matrix_plot(cm, class_names, title, save_path: Path):
    plt.figure(figsize=(8, 6))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_names,
        yticklabels=class_names,
    )
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


@torch.no_grad()
def run_evaluation_synthetic(batch_size: int = 32, max_length: int = 256):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Step 1: preprocess and load processed CSV
    preprocess_synthetic()
    df = pd.read_csv(SYNTHETIC_PROCESSED_CSV)

    # Load mappings for metrics label names
    with open(MAPPINGS_PATH, "r", encoding="utf-8") as f:
        mappings = json.load(f)
    num_labels = mappings["num_labels"]
    num_severities = mappings["num_severity"]
    id2label = mappings["id2label"]
    id2severity = mappings["id2severity"]

    texts = df["text_segmented"].values
    true_label_ids = df["label_id"].tolist()
    true_severity_ids = df["severity_id"].tolist()

    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)

    dataset = TriageDataset(
        texts=texts,
        labels=true_label_ids,
        severities=true_severity_ids,
        tokenizer=tokenizer,
        max_len=max_length,
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)

    model = ViHealthBERTTwoHeads(PRETRAINED_MODEL_NAME, num_labels, num_severities)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    all_true_labels = []
    all_pred_labels = []
    all_true_sev = []
    all_pred_sev = []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        label_id = batch["label_id"].to(device)
        severity_id = batch["severity_id"].to(device)

        logits_label, logits_severity = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        pred_label = logits_label.argmax(dim=-1)
        pred_severity = logits_severity.argmax(dim=-1)

        all_true_labels.extend(label_id.cpu().tolist())
        all_pred_labels.extend(pred_label.cpu().tolist())
        all_true_sev.extend(severity_id.cpu().tolist())
        all_pred_sev.extend(pred_severity.cpu().tolist())

    acc_label = accuracy_score(all_true_labels, all_pred_labels)
    acc_severity = accuracy_score(all_true_sev, all_pred_sev)

    target_names_label = [id2label[str(i)] for i in range(num_labels)]
    target_names_severity = [id2severity[str(i)] for i in range(num_severities)]

    report_label = classification_report(
        all_true_labels,
        all_pred_labels,
        target_names=target_names_label,
        digits=4,
    )
    report_severity = classification_report(
        all_true_sev,
        all_pred_sev,
        target_names=target_names_severity,
        digits=4,
    )

    label_ids_range = list(range(num_labels))
    severity_ids_range = list(range(num_severities))

    cm_label = confusion_matrix(all_true_labels, all_pred_labels, labels=label_ids_range)
    cm_severity = confusion_matrix(all_true_sev, all_pred_sev, labels=severity_ids_range)

    print("=== Synthetic Evaluation Results ===")
    print(f"Accuracy (Khoa):    {acc_label:.4f}")
    print(f"Accuracy (Mức độ):  {acc_severity:.4f}")
    print("\n=== Classification Report - Khoa (LABEL) ===")
    print(report_label)
    print("\n=== Classification Report - Mức độ (SEVERITY) ===")
    print(report_severity)

    build_confusion_matrix_plot(
        cm_label,
        class_names=target_names_label,
        title="Confusion Matrix - Khoa (LABEL) - Synthetic",
        save_path=CONFUSION_PNG_KHOA,
    )
    build_confusion_matrix_plot(
        cm_severity,
        class_names=target_names_severity,
        title="Confusion Matrix - Mức độ (SEVERITY) - Synthetic",
        save_path=CONFUSION_PNG_SEVERITY,
    )

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write("=== Synthetic Evaluation Results ===\n")
        f.write(f"Accuracy (Khoa):    {acc_label:.4f}\n")
        f.write(f"Accuracy (Mức độ):  {acc_severity:.4f}\n")
        f.write("\n=== Classification Report - Khoa (LABEL) ===\n")
        f.write(report_label)
        f.write("\n\n=== Classification Report - Mức độ (SEVERITY) ===\n")
        f.write(report_severity)
        f.write("\n")


if __name__ == "__main__":
    run_evaluation_synthetic()

