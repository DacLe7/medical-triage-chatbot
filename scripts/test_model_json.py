from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import sys

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from inference import TriagePredictor  # noqa: E402


def _map_expected_severity(vn: str) -> Optional[str]:
    if vn is None:
        return None
    s = str(vn).strip().lower()
    mapping = {
        "nhẹ": "mild",
        "nhe": "mild",
        "trung bình": "moderate",
        "trung binh": "moderate",
        "nặng": "severe",
        "nang": "severe",
    }
    return mapping.get(s)


def _map_expected_category(cat: str) -> Optional[str]:
    """
    Map the dataset's Symptom_Category (VN) into the model LABEL space.
    Model labels: Dermatology, ENT, Gastroenterology, Others, Respiratory
    """
    if cat is None:
        return None
    s = str(cat).strip().lower()
    mapping = {
        "hô hấp": "Respiratory",
        "ho hap": "Respiratory",
        "tiêu hóa": "Gastroenterology",
        "tieu hoa": "Gastroenterology",
        "da liễu": "Dermatology",
        "da lieu": "Dermatology",
        "tai mũi họng": "ENT",
        "tai mui hong": "ENT",
        # Categories outside the label set -> Others
        "chấn thương": "Others",
        "chan thuong": "Others",
        "thần kinh": "Others",
        "than kinh": "Others",
    }
    return mapping.get(s, "Others")


def _safe_get_text(item: Dict[str, Any]) -> str:
    for k in ["Input_Text", "INPUT_TEXT", "text", "Text"]:
        if k in item and item[k] is not None:
            return str(item[k])
    raise KeyError("No input text field found (expected Input_Text/INPUT_TEXT/text).")


def _compute_accuracy(pairs: List[Tuple[Optional[str], Optional[str]]]) -> Optional[float]:
    usable = [(y, p) for (y, p) in pairs if y is not None and p is not None]
    if not usable:
        return None
    correct = sum(1 for y, p in usable if y == p)
    return correct / len(usable)


def main() -> None:
    parser = argparse.ArgumentParser(description="Batch test ViHealthBERT triage model with a JSON file.")
    project_root = Path(__file__).resolve().parents[1]
    parser.add_argument("--input", type=str, default=str(project_root / "data" / "raw" / "test33.json"), help="Path to input JSON")
    parser.add_argument(
        "--output",
        type=str,
        default=str(project_root / "data" / "raw" / "test33_predictions.json"),
        help="Path to output JSON with predictions",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=str(project_root / "artifacts" / "checkpoints" / "local" / "checkpoints" / "best.pt"),
        help="Path to model checkpoint (best.pt)",
    )
    parser.add_argument(
        "--mappings",
        type=str,
        default=str(project_root / "data" / "processed" / "v1" / "processed" / "label_mappings.json"),
        help="Path to label_mappings.json",
    )
    args = parser.parse_args()

    in_path = Path(args.input)
    out_path = Path(args.output)
    ckpt_path = Path(args.checkpoint)
    mappings_path = Path(args.mappings)

    if not in_path.exists():
        raise FileNotFoundError(f"Input JSON not found: {in_path}")
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")
    if not mappings_path.exists():
        raise FileNotFoundError(f"Mappings not found: {mappings_path}")

    data = json.loads(in_path.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError("Input JSON must be a list of objects.")

    predictor = TriagePredictor(checkpoint_path=ckpt_path, mappings_path=mappings_path)

    out_items: List[Dict[str, Any]] = []
    label_pairs: List[Tuple[Optional[str], Optional[str]]] = []
    sev_pairs: List[Tuple[Optional[str], Optional[str]]] = []

    for item in data:
        if not isinstance(item, dict):
            continue
        text = _safe_get_text(item)
        pred = predictor.predict(text)

        expected_label = _map_expected_category(item.get("Symptom_Category"))
        expected_sev = _map_expected_severity(item.get("Severity"))

        predicted_label = pred.get("Khoa_Điều_Phối")
        predicted_sev = pred.get("Mức_Độ")

        label_pairs.append((expected_label, predicted_label))
        sev_pairs.append((expected_sev, predicted_sev))

        out_items.append(
            {
                **item,
                "Model_Prediction": pred,
                "Expected_Label_Mapped": expected_label,
                "Expected_Severity_Mapped": expected_sev,
            }
        )

    out_path.write_text(json.dumps(out_items, ensure_ascii=False, indent=2), encoding="utf-8")

    acc_label = _compute_accuracy(label_pairs)
    acc_sev = _compute_accuracy(sev_pairs)

    # Use ASCII-only prints to avoid Windows console encoding issues
    print(f"Wrote predictions: {out_path.resolve().as_posix()}")
    if acc_label is not None:
        print(f"Approx accuracy (LABEL, mapped from Symptom_Category): {acc_label:.4f}")
    else:
        print("Approx accuracy (LABEL): N/A")
    if acc_sev is not None:
        print(f"Approx accuracy (SEVERITY, mapped from Severity VN): {acc_sev:.4f}")
    else:
        print("Approx accuracy (SEVERITY): N/A")


if __name__ == "__main__":
    main()

