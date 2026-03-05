
import argparse
import json
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModel, AutoTokenizer

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

PROJECT_ROOT = Path(__file__).resolve().parents[1]


# 1. Define the model architecture (ViHealthBERTTwoHeads)
class ViHealthBERTTwoHeads(torch.nn.Module):
    def __init__(self, pretrained_model_name, num_labels, num_severities):
        super(ViHealthBERTTwoHeads, self).__init__()
        self.backbone = AutoModel.from_pretrained(pretrained_model_name)
        self.dropout = torch.nn.Dropout(0.1)
        # Sửa đúng tên biến như lúc Train
        self.head_label = torch.nn.Linear(self.backbone.config.hidden_size, num_labels)
        self.head_severity = torch.nn.Linear(self.backbone.config.hidden_size, num_severities)

    def forward(self, input_ids, attention_mask):
        outputs = self.backbone(input_ids=input_ids, attention_mask=attention_mask)
        # Dùng last_hidden_state thay vì pooler_output
        cls_output = outputs.last_hidden_state[:, 0, :]
        cls_output = self.dropout(cls_output)
        logits_label = self.head_label(cls_output)
        logits_severity = self.head_severity(cls_output)
        return logits_label, logits_severity

# 2. Define the Dataset class (TriageDataset-like)
class TriageDataset(Dataset):
    def __init__(self, dataframe, tokenizer, max_len):
        self.dataframe = dataframe
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.texts = dataframe['text_segmented'].values
        self.labels = dataframe['label_id'].values
        self.severities = dataframe['severity_id'].values

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
            text = str(self.texts[idx])
            label = self.labels[idx]
            severity = self.severities[idx]

            encoding = self.tokenizer(
                text,
                truncation=True,
                max_length=self.max_len,
                padding='max_length',
                return_tensors='pt'
            )
            
            return {
                'text': text,
                'input_ids': encoding['input_ids'].squeeze(0),
                'attention_mask': encoding['attention_mask'].squeeze(0),
                'label_id': torch.tensor(label, dtype=torch.long),
                'severity_id': torch.tensor(severity, dtype=torch.long)
            }

# --- Main Evaluation Script ---
def main():
    parser = argparse.ArgumentParser(description="Evaluate ViHealthBERT checkpoint on processed test.csv")
    parser.add_argument(
        "--processed-dir",
        type=str,
        default=str(PROJECT_ROOT / "data" / "processed" / "v1" / "processed"),
        help="Folder containing test.csv + label_mappings.json",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(PROJECT_ROOT / "artifacts" / "checkpoints" / "local" / "checkpoints" / "best.pt"),
        help="Path to best.pt",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default=str(PROJECT_ROOT / "reports"),
        help="Output folder for evaluation_report.txt",
    )
    parser.add_argument(
        "--figures-dir",
        type=str,
        default=str(PROJECT_ROOT / "reports" / "figures"),
        help="Output folder for confusion matrix PNGs",
    )
    parser.add_argument("--max-len", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--model-name", type=str, default="demdecuong/vihealthbert-base-word")
    args = parser.parse_args()

    processed_dir = Path(args.processed_dir)
    model_path = Path(args.checkpoint)
    out_dir = Path(args.out_dir)
    figures_dir = Path(args.figures_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)

    # Configuration
    PRETRAINED_MODEL_NAME = args.model_name
    MAX_LEN = args.max_len
    BATCH_SIZE = args.batch_size
    MODEL_PATH = model_path
    TEST_DATA_PATH = processed_dir / "test.csv"
    LABEL_MAPPINGS_PATH = processed_dir / "label_mappings.json"
    REPORT_OUTPUT_PATH = out_dir / "evaluation_report.txt"
    CONFUSION_MATRIX_KHOA_PATH = figures_dir / "confusion_matrix_khoa.png"
    CONFUSION_MATRIX_SEVERITY_PATH = figures_dir / "confusion_matrix_severity.png"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data and mappings
    print(f"Loading test data from: {TEST_DATA_PATH}")
    test_df = pd.read_csv(TEST_DATA_PATH, encoding="utf-8")
    
    print(f"Loading label mappings from: {LABEL_MAPPINGS_PATH}")
    with open(LABEL_MAPPINGS_PATH, "r", encoding="utf-8") as f:
        label_mappings = json.load(f)

    id_to_label = {int(k): v for k, v in label_mappings['id2label'].items()}
    id_to_severity = {int(k): v for k, v in label_mappings['id2severity'].items()}    
    num_labels = len(id_to_label)
    num_severities = len(id_to_severity)

    # Load Tokenizer
    print(f"Loading tokenizer: {PRETRAINED_MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(PRETRAINED_MODEL_NAME)

    # Create Dataset and DataLoader
    print("Creating DataLoader for test set...")
    test_dataset = TriageDataset(test_df, tokenizer, MAX_LEN)
    test_dataloader = DataLoader(test_dataset, batch_size=BATCH_SIZE, num_workers=0)

    # Load Model
    print(f"Loading model from: {MODEL_PATH}")
    model = ViHealthBERTTwoHeads(PRETRAINED_MODEL_NAME, num_labels, num_severities)
    checkpoint = torch.load(MODEL_PATH, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model = model.to(device)
    model.eval()

    # Perform Batch Inference
    print("Performing batch inference...")
    
    all_label_ids = []
    all_predicted_label_ids = []
    all_severity_ids = []
    all_predicted_severity_ids = []

    with torch.no_grad():
        for batch in test_dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)

            logits_label, logits_severity = model(input_ids, attention_mask)

            predicted_label_ids = torch.argmax(logits_label, dim=1).cpu().numpy()
            predicted_severity_ids = torch.argmax(logits_severity, dim=1).cpu().numpy()

            all_label_ids.extend(batch['label_id'].numpy())
            all_predicted_label_ids.extend(predicted_label_ids)
            all_severity_ids.extend(batch['severity_id'].numpy())
            all_predicted_severity_ids.extend(predicted_severity_ids)
    
    # Calculate Metrics
    print("Calculating evaluation metrics...")

    # Accuracy Scores
    accuracy_label = accuracy_score(all_label_ids, all_predicted_label_ids)
    accuracy_severity = accuracy_score(all_severity_ids, all_predicted_severity_ids)

    # Classification Reports
    target_names_label = [id_to_label[i] for i in sorted(id_to_label.keys())]
    target_names_severity = [id_to_severity[i] for i in sorted(id_to_severity.keys())]

    report_label = classification_report(all_label_ids, all_predicted_label_ids, target_names=target_names_label, digits=4)
    report_severity = classification_report(all_severity_ids, all_predicted_severity_ids, target_names=target_names_severity, digits=4)

    # Confusion Matrices
    cm_label = confusion_matrix(all_label_ids, all_predicted_label_ids)
    cm_severity = confusion_matrix(all_severity_ids, all_predicted_severity_ids)

    # --- Output Reports ---

    # Print to Terminal
    print("\n--- Evaluation Report for LABEL ---")
    print(f"Accuracy (LABEL): {accuracy_label:.4f}")
    print(report_label)

    print("\n--- Evaluation Report for SEVERITY ---")
    print(f"Accuracy (SEVERITY): {accuracy_severity:.4f}")
    print(report_severity)

    # Plot and Save Confusion Matrices
    print("Plotting and saving Confusion Matrices...")
    
    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_label, annot=True, fmt="d", cmap="Blues", xticklabels=target_names_label, yticklabels=target_names_label)
    plt.title("Confusion Matrix for Khoa (LABEL)")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_KHOA_PATH)
    plt.close()
    print(f"Confusion matrix for LABEL saved to: {CONFUSION_MATRIX_KHOA_PATH}")

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_severity, annot=True, fmt="d", cmap="Blues", xticklabels=target_names_severity, yticklabels=target_names_severity)
    plt.title("Confusion Matrix for Mức độ (SEVERITY)")
    plt.xlabel("Predicted Severity")
    plt.ylabel("True Severity")
    plt.tight_layout()
    plt.savefig(CONFUSION_MATRIX_SEVERITY_PATH)
    plt.close()
    print(f"Confusion matrix for SEVERITY saved to: {CONFUSION_MATRIX_SEVERITY_PATH}")

    # Write report to file
    print(f"Writing full evaluation report to: {REPORT_OUTPUT_PATH}")
    with open(REPORT_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write("--- Model Evaluation Report ---\n\n")
        f.write(f"Date: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"processed_dir: {processed_dir}\n")
        f.write(f"checkpoint: {MODEL_PATH}\n\n")
        f.write("--- Evaluation Report for LABEL ---\n")
        f.write(f"Accuracy (LABEL): {accuracy_label:.4f}\n")
        f.write(report_label)
        f.write("\n")
        f.write("--- Evaluation Report for SEVERITY ---\n")
        f.write(f"Accuracy (SEVERITY): {accuracy_severity:.4f}\n")
        f.write(report_severity)
        f.write("\n")
        f.write("Confusion matrices (visualizations) are saved as:\n")
        f.write(f"  - {CONFUSION_MATRIX_KHOA_PATH.name}\n")
        f.write(f"  - {CONFUSION_MATRIX_SEVERITY_PATH.name}\n")
        
    print("Evaluation complete!")

if __name__ == "__main__":
    main()
