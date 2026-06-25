"""
baseline_phobert.py — PhoBERT Embeddings + Logistic Regression
==============================================================
Extract [CLS] embeddings from vinai/phobert-base-v2,
train Logistic Regression, report accuracy & confusion matrix.
Supports 2-class (v1 splits) and 3-class (v2 splits) automatically.

Usage:
    python baseline_phobert.py              # full run (reads data/train|val|test.jsonl)
    python baseline_phobert.py --dry-run    # fast CPU smoke test
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
from collections import Counter
from datetime import datetime, timezone

# ── Config (kept identical to kaggle_train_v2.py for fair comparison) ──
DATA_DIR   = os.path.join(os.path.dirname(__file__), "data")
REPORT_DIR = os.path.join(os.path.dirname(__file__), "reports")
MODEL_NAME = "vinai/phobert-base-v2"
BATCH_SIZE = 16
MAX_LENGTH = 256
SEED       = 42
C          = 1.0
MAX_ITER   = 1000

# Label map is inferred dynamically from data — NOT hardcoded
LABEL_MAP   = {}
LABEL_NAMES = []


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line.strip()))
    return records


def extract_embeddings(texts: list[str], model, tokenizer, device: str, batch_size: int = 16):
    """Extract [CLS] embeddings from PhoBERT."""
    model.eval()
    all_embeddings = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i:i + batch_size]
        encoded = tokenizer(
            batch_texts,
            padding=True,
            truncation=True,
            max_length=MAX_LENGTH,
            return_tensors="pt"
        ).to(device)

        with torch.no_grad():
            outputs = model(**encoded)
            # [CLS] token embedding (first token)
            cls_embeddings = outputs.last_hidden_state[:, 0, :].cpu().numpy()
            all_embeddings.append(cls_embeddings)

        if (i // batch_size) % 5 == 0:
            print(f"  Batch {i // batch_size + 1}/{(len(texts) + batch_size - 1) // batch_size}")

    return np.vstack(all_embeddings)


def main():
    parser = argparse.ArgumentParser(description="Baseline: PhoBERT + Logistic Regression")
    parser.add_argument("--dry-run", action="store_true",
                        help="Fast CPU smoke test: tiny slice, 2-fold CV, skip report save")
    parser.add_argument("--data-path", type=str, default="",
                        help="Path to data_v2.jsonl (single file). "
                             "If omitted, reads data/train|val|test.jsonl")
    args = parser.parse_args()

    np.random.seed(SEED)
    os.makedirs(REPORT_DIR, exist_ok=True)

    print("=" * 60)
    print(f"Phase 3: Baseline — PhoBERT + Logistic Regression{'  [DRY-RUN]' if args.dry_run else ''}")
    print("=" * 60)
    if args.dry_run:
        print("  ⚡ Dry-run: using tiny slice of data, 2-fold CV, skipping report save.")

    # 1. Load data
    print("\n[1/4] Loading data...")

    def _dry_slice(data, n_per_class):
        buckets = {}
        for r in data:
            buckets.setdefault(r["label"], []).append(r)
        out = []
        for v in buckets.values():
            out.extend(v[:n_per_class])
        return out

    data_path = args.data_path
    if not data_path:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        candidate = os.path.join(script_dir, "dataset_v2", "data_v5.jsonl")
        if os.path.exists(candidate):
            data_path = candidate

    if data_path and os.path.isfile(data_path):
        # Single-file mode (v2): load + stratified split
        print(f"  Auto-detected single-file dataset: {data_path}")
        from sklearn.model_selection import train_test_split
        all_records  = load_jsonl(data_path)
        labels_list  = [r["label"] for r in all_records]
        train_data, temp_data = train_test_split(
            all_records, test_size=0.20, random_state=SEED, stratify=labels_list
        )
        temp_labels  = [r["label"] for r in temp_data]
        val_data, test_data = train_test_split(
            temp_data, test_size=0.50, random_state=SEED, stratify=temp_labels
        )
    else:
        # Pre-split mode (v1): read data/train|val|test.jsonl
        print(f"  Loading pre-split files from: {DATA_DIR}")
        train_data = load_jsonl(os.path.join(DATA_DIR, "train.jsonl"))
        val_data   = load_jsonl(os.path.join(DATA_DIR, "val.jsonl"))
        test_data  = load_jsonl(os.path.join(DATA_DIR, "test.jsonl"))

    global LABEL_MAP, LABEL_NAMES
    all_labels  = set(r["label"] for r in train_data + val_data + test_data)
    LABEL_NAMES = sorted(list(all_labels))
    LABEL_MAP   = {lbl: idx for idx, lbl in enumerate(LABEL_NAMES)}
    n_classes   = len(LABEL_NAMES)

    # Dry-run: tiny balanced slice
    if args.dry_run:
        train_data = _dry_slice(train_data, 4)
        val_data   = _dry_slice(val_data,   1)
        test_data  = _dry_slice(test_data,  1)

    print(f"  Classes ({n_classes}): {LABEL_NAMES}")
    print(f"  Train: {len(train_data)}, Val: {len(val_data)}, Test: {len(test_data)}")

    train_texts = [r["text"] for r in train_data]
    train_labels = np.array([LABEL_MAP[r["label"]] for r in train_data])
    val_texts = [r["text"] for r in val_data]
    val_labels = np.array([LABEL_MAP[r["label"]] for r in val_data])
    test_texts = [r["text"] for r in test_data]
    test_labels = np.array([LABEL_MAP[r["label"]] for r in test_data])

    # 2. Load PhoBERT
    print(f"\n[2/4] Loading {MODEL_NAME}...")
    from transformers import AutoModel, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"  Device: {device}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device)

    # 3. Extract embeddings
    print("\n[3/4] Extracting embeddings...")
    print("  Train set:")
    train_emb = extract_embeddings(train_texts, model, tokenizer, device, BATCH_SIZE)
    print("  Val set:")
    val_emb = extract_embeddings(val_texts, model, tokenizer, device, BATCH_SIZE)
    print("  Test set:")
    test_emb = extract_embeddings(test_texts, model, tokenizer, device, BATCH_SIZE)

    print(f"  Embedding shape: {train_emb.shape}")

    # Free GPU memory
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # 4. Logistic Regression with cross-validation
    print("\n[4/4] Training Logistic Regression...")
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_score
    from sklearn.metrics import (
        accuracy_score, classification_report, confusion_matrix, f1_score
    )
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler()
    train_emb_scaled = scaler.fit_transform(train_emb)
    val_emb_scaled = scaler.transform(val_emb)
    test_emb_scaled = scaler.transform(test_emb)

    # Cross-validation on train set
    clf      = LogisticRegression(max_iter=MAX_ITER, random_state=SEED, C=C)
    cv_folds = 2 if args.dry_run else 5
    cv_scores = cross_val_score(clf, train_emb_scaled, train_labels, cv=cv_folds, scoring='accuracy')
    print(f"  {cv_folds}-Fold CV Accuracy: {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    # Final fit on full train, evaluate on val & test
    clf.fit(train_emb_scaled, train_labels)

    val_pred = clf.predict(val_emb_scaled)
    test_pred = clf.predict(test_emb_scaled)

    val_acc = accuracy_score(val_labels, val_pred)
    test_acc = accuracy_score(test_labels, test_pred)
    val_f1 = f1_score(val_labels, val_pred, average='macro')
    test_f1 = f1_score(test_labels, test_pred, average='macro')

    # ── Report ──
    print("\n" + "=" * 60)
    print("BASELINE RESULTS")
    print("=" * 60)

    print(f"\n{cv_folds}-Fold CV Accuracy:  {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")
    print(f"Validation Accuracy: {val_acc:.4f}")
    print(f"Test Accuracy:       {test_acc:.4f}")
    print(f"Validation F1:       {val_f1:.4f}")
    print(f"Test F1:             {test_f1:.4f}")

    print("\nClassification Report (Test):")
    report = classification_report(test_labels, test_pred, target_names=LABEL_NAMES)
    print(report)

    print(f"Confusion Matrix {n_classes}x{n_classes} (Test):")
    cm = confusion_matrix(test_labels, test_pred)
    col_width = max(16, max(len(n) for n in LABEL_NAMES) + 2)
    row_hdr = "Actual \\ Pred"
    header = f"{row_hdr:<{col_width}}" + "".join(f"{name:>{col_width}}" for name in LABEL_NAMES)
    print(header)
    print("-" * len(header))
    for i, name in enumerate(LABEL_NAMES):
        row_str = f"{name:<{col_width}}" + "".join(f"{cm[i][j]:>{col_width}}" for j in range(n_classes))
        print(row_str)

    if test_acc > 0.95:
        print("\nWARNING: Accuracy > 95% — check for data leaks or trivial class separation.")

    if args.dry_run:
        print("\n⚡ Dry-run complete — report NOT saved. Re-run without --dry-run for full results.")
        return

    # Save report
    report_data = {
        "model": "PhoBERT-base-v2 + LogisticRegression",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "max_length": MAX_LENGTH,
        "cv_folds": cv_folds,
        "cv_accuracy_mean": float(cv_scores.mean()),
        "cv_accuracy_std": float(cv_scores.std()),
        "cv_scores": cv_scores.tolist(),
        "val_accuracy": float(val_acc),
        "test_accuracy": float(test_acc),
        "val_f1_macro": float(val_f1),
        "test_f1_macro": float(test_f1),
        "classification_report_test": report,
        "confusion_matrix_test": cm.tolist(),
        "warning_too_easy": test_acc > 0.95,
    }

    report_path = os.path.join(REPORT_DIR, "baseline_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Phase 3 complete! Report saved to {report_path}")


if __name__ == "__main__":
    main()
