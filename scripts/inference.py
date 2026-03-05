# -*- coding: utf-8 -*-
"""
Inference script for ViHealthBERT multi-task model (Khoa + Mức độ).
"""

import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoTokenizer
from pyvi import ViTokenizer


MODEL_NAME = "demdecuong/vihealthbert-base-word"
PROJECT_ROOT = Path(__file__).resolve().parents[1]
CHECKPOINT_PATH = PROJECT_ROOT / "artifacts" / "checkpoints" / "local" / "checkpoints" / "best.pt"
MAPPINGS_PATH = PROJECT_ROOT / "data" / "processed" / "v1" / "processed" / "label_mappings.json"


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


class TriagePredictor:
    def __init__(
        self,
        checkpoint_path: Path = CHECKPOINT_PATH,
        mappings_path: Path = MAPPINGS_PATH,
        model_name: str = MODEL_NAME,
        max_length: int = 256,
    ):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.max_length = max_length

        # Load label mappings
        with open(mappings_path, "r", encoding="utf-8") as f:
            self.mappings = json.load(f)

        num_labels = self.mappings["num_labels"]
        num_severity = self.mappings["num_severity"]
        self.id2label = self.mappings["id2label"]
        self.id2severity = self.mappings["id2severity"]

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)

        # Init model and load weights
        self.model = ViHealthBERTTwoHeads(model_name, num_labels, num_severity)
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device)
        self.model.eval()

    @torch.no_grad()
    def predict(self, text: str):
        # 1. Word segmentation (bắt buộc)
        text = text.strip()
        text_segmented = ViTokenizer.tokenize(text)

        # 2. Tokenization
        enc = self.tokenizer(
            text_segmented,
            truncation=True,
            max_length=self.max_length,
            padding="max_length",
            return_tensors="pt",
        )

        input_ids = enc["input_ids"].to(self.device)
        attention_mask = enc["attention_mask"].to(self.device)

        # 3. Model forward
        logits_label, logits_severity = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        # 4. Softmax -> probabilities
        probs_label = F.softmax(logits_label, dim=-1)
        probs_severity = F.softmax(logits_severity, dim=-1)

        # 5. Get top predictions
        label_id = int(probs_label.argmax(dim=-1).item())
        severity_id = int(probs_severity.argmax(dim=-1).item())

        label_prob = float(probs_label[0, label_id].item()) * 100.0
        severity_prob = float(probs_severity[0, severity_id].item()) * 100.0

        label_name = self.id2label[str(label_id)]
        severity_name = self.id2severity[str(severity_id)]

        result = {
            "Khoa_Điều_Phối": label_name,
            "Tỉ_Lệ_Khoa": f"{label_prob:.2f}%",
            "Mức_Độ": severity_name,
            "Tỉ_Lệ_Mức_Độ": f"{severity_prob:.2f}%",
        }
        return result


if __name__ == "__main__":
    import sys

    predictor = TriagePredictor()

    print("=== ViHealthBERT Triage Inference ===")
    print("Nhập triệu chứng của bé (gõ 'exit' để thoát).")

    while True:
        try:
            text = input("Nhập triệu chứng của bé (gõ 'exit' để thoát): ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nThoát.")
            break

        if text.lower() == "exit":
            print("Thoát.")
            break

        if not text:
            print("Vui lòng nhập câu mô tả triệu chứng.")
            continue

        try:
            prediction = predictor.predict(text)
            print(json.dumps(prediction, ensure_ascii=False, indent=4))
        except Exception as e:
            print(f"Lỗi khi dự đoán: {e}", file=sys.stderr)