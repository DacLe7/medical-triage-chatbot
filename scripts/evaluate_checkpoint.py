import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from transformers import AutoTokenizer, AutoModel
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

import matplotlib.pyplot as plt
import seaborn as sns


class ViHealthBERTTwoHeads(torch.nn.Module):
    def __init__(self, pretrained_model_name, num_labels, num_severities):
        super().__init__()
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
    def __init__(self, dataframe, tokenizer, max_len):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.texts = dataframe["text_segmented"].values
        self.labels = dataframe["label_id"].values
        self.severities = dataframe["severity_id"].values

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx])
        label = int(self.labels[idx])
        severity = int(self.severities[idx])
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_len,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": encoding["input_ids"].squeeze(0),
            "attention_mask": encoding["attention_mask"].squeeze(0),
            "label_id": torch.tensor(label, dtype=torch.long),
            "severity_id": torch.tensor(severity, dtype=torch.long),
        }


def plot_cm(cm, labels, title, out_path: Path):
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title(title)
    plt.xlabel("Predicted")
    plt.ylabel("True")
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--processed-dir", type=str, required=True, help="Folder containing test.csv + label_mappings.json")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to best.pt")
    parser.add_argument("--model-name", type=str, default="demdecuong/vihealthbert-base-word")
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--out-dir", type=str, default=".", help="Output folder for report + confusion matrices")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    ckpt_path = Path(args.checkpoint)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    test_path = processed_dir / "test.csv"
    mappings_path = processed_dir / "label_mappings.json"

    test_df = pd.read_csv(test_path, encoding="utf-8")
    with open(mappings_path, "r", encoding="utf-8") as f:
        mappings = json.load(f)

    id2label = {int(k): v for k, v in mappings["id2label"].items()}
    id2severity = {int(k): v for k, v in mappings["id2severity"].items()}
    num_labels = len(id2label)
    num_severities = len(id2severity)

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    ds = TriageDataset(test_df, tokenizer, args.max_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViHealthBERTTwoHeads(args.model_name, num_labels, num_severities)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    y_label_true, y_label_pred = [], []
    y_sev_true, y_sev_pred = [], []

    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        label_id = batch["label_id"].to(device)
        severity_id = batch["severity_id"].to(device)

        logits_label, logits_severity = model(input_ids, attention_mask)
        pred_label = torch.argmax(logits_label, dim=1)
        pred_sev = torch.argmax(logits_severity, dim=1)

        y_label_true.extend(label_id.cpu().numpy().tolist())
        y_label_pred.extend(pred_label.cpu().numpy().tolist())
        y_sev_true.extend(severity_id.cpu().numpy().tolist())
        y_sev_pred.extend(pred_sev.cpu().numpy().tolist())

    acc_label = accuracy_score(y_label_true, y_label_pred)
    acc_sev = accuracy_score(y_sev_true, y_sev_pred)

    label_names = [id2label[i] for i in sorted(id2label.keys())]
    sev_names = [id2severity[i] for i in sorted(id2severity.keys())]

    report_label = classification_report(y_label_true, y_label_pred, target_names=label_names, digits=4)
    report_sev = classification_report(y_sev_true, y_sev_pred, target_names=sev_names, digits=4)

    cm_label = confusion_matrix(y_label_true, y_label_pred, labels=list(range(num_labels)))
    cm_sev = confusion_matrix(y_sev_true, y_sev_pred, labels=list(range(num_severities)))

    cm_label_path = out_dir / "cm_label.png"
    cm_sev_path = out_dir / "cm_severity.png"
    plot_cm(cm_label, label_names, "Confusion Matrix - LABEL", cm_label_path)
    plot_cm(cm_sev, sev_names, "Confusion Matrix - SEVERITY", cm_sev_path)

    report_path = out_dir / "evaluation_report_checkpoint.txt"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write("=== Evaluation (checkpoint) ===\n")
        f.write(f"processed_dir: {processed_dir}\n")
        f.write(f"checkpoint: {ckpt_path}\n\n")
        f.write(f"Accuracy (LABEL): {acc_label:.4f}\n")
        f.write(report_label)
        f.write("\n\n")
        f.write(f"Accuracy (SEVERITY): {acc_sev:.4f}\n")
        f.write(report_sev)
        f.write("\n\n")
        f.write(f"Confusion matrix LABEL: {cm_label_path.name}\n")
        f.write(f"Confusion matrix SEVERITY: {cm_sev_path.name}\n")

    print(f"Accuracy (LABEL): {acc_label:.4f}")
    print(f"Accuracy (SEVERITY): {acc_sev:.4f}")
    print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()

