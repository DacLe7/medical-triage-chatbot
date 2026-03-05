# -*- coding: utf-8 -*-
"""
Fine-tune ViHealthBERT với Multi-task Learning: 2 Linear Heads (Label/Khoa + Severity).
Theo Cursor_Task_Spec.md: demdecuong/vihealthbert-base-word, head_label + head_severity, alpha/beta loss.
"""

import argparse
import json
from pathlib import Path
import sys

import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset
from transformers import (
    AutoModel,
    AutoTokenizer,
    DataCollatorWithPadding,
    get_linear_schedule_with_warmup,
)
from tqdm import tqdm

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


MODEL_NAME = "demdecuong/vihealthbert-base-word"
TEXT_COL = "text_segmented"
LABEL_ID_COL = "label_id"
SEVERITY_ID_COL = "severity_id"


class ViHealthBERTTwoHeads(nn.Module):
    """
    Custom model: ViHealthBERT encoder + 2 Linear Heads.
    - head_label: phân loại Nhãn Khoa (LABEL).
    - head_severity: phân loại Mức độ Nghiêm trọng (Severity).
    Cả hai nhận [CLS] token của ViHealthBERT làm đầu vào.
    """

    def __init__(self, model_name: str, num_labels: int, num_severity: int, dropout: float = 0.1):
        super().__init__()
        self.backbone = AutoModel.from_pretrained(model_name)
        hidden_size = self.backbone.config.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head_label = nn.Linear(hidden_size, num_labels)
        self.head_severity = nn.Linear(hidden_size, num_severity)

    def forward(self, input_ids, attention_mask=None, token_type_ids=None):
        outputs = self.backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            token_type_ids=token_type_ids,
        )
        cls = outputs.last_hidden_state[:, 0, :]  # [batch, hidden_size]
        cls = self.dropout(cls)
        logits_label = self.head_label(cls)
        logits_severity = self.head_severity(cls)
        return logits_label, logits_severity


class TriageDataset(Dataset):
    def __init__(self, texts, label_ids, severity_ids, tokenizer, max_length=256):
        self.texts = list(texts)
        self.label_ids = list(label_ids)
        self.severity_ids = list(severity_ids)
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        text = str(self.texts[idx]).strip()
        enc = self.tokenizer(
            text,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )
        return {
            "input_ids": enc["input_ids"].squeeze(0),
            "attention_mask": enc["attention_mask"].squeeze(0),
            "label_id": torch.tensor(self.label_ids[idx], dtype=torch.long),
            "severity_id": torch.tensor(self.severity_ids[idx], dtype=torch.long),
        }


def load_processed_data(processed_dir: Path):
    train_df = pd.read_csv(processed_dir / "train.csv", encoding="utf-8")
    val_df = pd.read_csv(processed_dir / "val.csv", encoding="utf-8")
    with open(processed_dir / "label_mappings.json", "r", encoding="utf-8") as f:
        mappings = json.load(f)
    return train_df, val_df, mappings


def train_epoch(model, loader, optimizer, scheduler, device, alpha, beta, criterion_label, criterion_severity):
    model.train()
    total_loss = 0.0
    for batch in tqdm(loader, desc="Train"):
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        label_id = batch["label_id"].to(device)
        severity_id = batch["severity_id"].to(device)

        optimizer.zero_grad()
        logits_label, logits_severity = model(input_ids=input_ids, attention_mask=attention_mask)
        loss_label = criterion_label(logits_label, label_id)
        loss_severity = criterion_severity(logits_severity, severity_id)
        loss = alpha * loss_label + beta * loss_severity
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if scheduler is not None:
            scheduler.step()
        total_loss += loss.item()
    return total_loss / len(loader)


@torch.no_grad()
def evaluate(model, loader, device, criterion_label, criterion_severity):
    model.eval()
    total_loss = 0.0
    correct_label = 0
    correct_severity = 0
    n = 0
    for batch in loader:
        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        label_id = batch["label_id"].to(device)
        severity_id = batch["severity_id"].to(device)
        logits_label, logits_severity = model(input_ids=input_ids, attention_mask=attention_mask)
        loss_label = criterion_label(logits_label, label_id)
        loss_severity = criterion_severity(logits_severity, severity_id)
        total_loss += (loss_label.item() + loss_severity.item())
        correct_label += (logits_label.argmax(1) == label_id).sum().item()
        correct_severity += (logits_severity.argmax(1) == severity_id).sum().item()
        n += label_id.size(0)
    return total_loss / len(loader), correct_label / n, correct_severity / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=str(Path("data") / "processed" / "v1" / "processed"),
        help="Thư mục chứa train/val và label_mappings.json",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path("artifacts") / "checkpoints" / "local" / "checkpoints"),
        help="Thư mục lưu best.pt",
    )
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--alpha", type=float, default=1.0, help="Trọng số loss_label")
    parser.add_argument("--beta", type=float, default=1.0, help="Trọng số loss_severity")
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--warmup-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    processed_dir = Path(args.processed_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_df, val_df, mappings = load_processed_data(processed_dir)
    num_labels = mappings["num_labels"]
    num_severity = mappings["num_severity"]

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    train_ds = TriageDataset(
        train_df[TEXT_COL].values,
        train_df[LABEL_ID_COL].values,
        train_df[SEVERITY_ID_COL].values,
        tokenizer,
        max_length=args.max_length,
    )
    val_ds = TriageDataset(
        val_df[TEXT_COL].values,
        val_df[LABEL_ID_COL].values,
        val_df[SEVERITY_ID_COL].values,
        tokenizer,
        max_length=args.max_length,
    )
    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    val_loader = torch.utils.data.DataLoader(val_ds, batch_size=args.batch_size)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ViHealthBERTTwoHeads(MODEL_NAME, num_labels, num_severity).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=int(total_steps * args.warmup_ratio), num_training_steps=total_steps)
    criterion_label = nn.CrossEntropyLoss()
    criterion_severity = nn.CrossEntropyLoss()

    best_val_acc = 0.0
    for epoch in range(args.epochs):
        train_loss = train_epoch(
            model, train_loader, optimizer, scheduler, device,
            args.alpha, args.beta, criterion_label, criterion_severity,
        )
        val_loss, val_acc_label, val_acc_severity = evaluate(model, val_loader, device, criterion_label, criterion_severity)
        val_acc_avg = (val_acc_label + val_acc_severity) / 2
        print(f"Epoch {epoch+1} train_loss={train_loss:.4f} val_loss={val_loss:.4f} val_acc_label={val_acc_label:.4f} val_acc_severity={val_acc_severity:.4f}")
        if val_acc_avg > best_val_acc:
            best_val_acc = val_acc_avg
            torch.save({
                "model_state_dict": model.state_dict(),
                "mappings": mappings,
                "epoch": epoch,
            }, output_dir / "best.pt")
            print(f"  -> Saved best to {output_dir / 'best.pt'}")

    print("Done. Best model:", output_dir / "best.pt")


if __name__ == "__main__":
    main()
