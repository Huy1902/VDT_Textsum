"""
finetune_classifier.py — Fine-tune PhoBERT / XLM-R for Style Classification
============================================================================
Fine-tune a pretrained encoder with a classification head.
Classes are inferred dynamically from data — no hardcoding.
Default dataset: dataset_v2/data_v5.jsonl (5-class, local sources only).

Usage:
    python finetune_classifier.py [--model phobert|xlmr] [--epochs 5] [--lr 2e-5]
    python finetune_classifier.py --dry-run   # 1 epoch, tiny data, no checkpoint save
    python finetune_classifier.py --data-path /path/to/data.jsonl

Build dataset first:
    python build_classifier_dataset.py          # full (500/class)
    python build_classifier_dataset.py --dry-run
"""

import os
import sys
import json
import argparse
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime, timezone
from collections import Counter

from torch.utils.data import Dataset, DataLoader

# ── Config ──
DATA_DIR      = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_DATA  = os.path.join(os.path.dirname(__file__), "dataset_v2", "data_v5.jsonl")
MODEL_DIR  = os.path.join(os.path.dirname(__file__), "models")
REPORT_DIR = os.path.join(os.path.dirname(__file__), "reports")

SEED       = 42
MAX_LENGTH = 256

# Labels are inferred dynamically from data — NOT hardcoded
LABEL_MAP   = {}
LABEL_NAMES = []
NUM_LABELS   = 0

MODEL_CHOICES = {
    "phobert": "vinai/phobert-base-v2",
    "xlmr": "xlm-roberta-base",
}


def set_seed(seed):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            records.append(json.loads(line.strip()))
    return records


class StyleDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_length=256):
        self.encodings = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


def train_epoch(model, dataloader, optimizer, scheduler, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        loss = outputs.loss

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        scheduler.step()
        optimizer.zero_grad()

        total_loss += loss.item()
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total += len(batch["labels"])

    return total_loss / len(dataloader), correct / total


@torch.no_grad()
def evaluate(model, dataloader, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    for batch in dataloader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_loss += outputs.loss.item()
        preds = outputs.logits.argmax(dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(batch["labels"].cpu().numpy())

    return (
        total_loss / len(dataloader),
        np.array(all_preds),
        np.array(all_labels),
    )


def main():
    parser = argparse.ArgumentParser(description="Fine-tune classifier for style scoring")
    parser.add_argument("--model", type=str, default="phobert", choices=MODEL_CHOICES.keys(),
                        help="Model to fine-tune (phobert or xlmr)")
    parser.add_argument("--epochs", type=int, default=5, help="Number of training epochs")
    parser.add_argument("--lr", type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size")
    parser.add_argument("--data-path", type=str, default="",
                        help="Path to .jsonl dataset (default: dataset_v2/data_v5.jsonl)")
    parser.add_argument("--dry-run", action="store_true",
                        help="Fast CPU sanity check: 1 epoch, 4 train/1 val/1 test per class, no checkpoint")
    args = parser.parse_args()

    # Dry-run overrides (before set_seed so banner is accurate)
    if args.dry_run:
        args.epochs = 1
        args.batch_size = 2

    set_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    model_name = MODEL_CHOICES[args.model]
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 60)
    print(f"Phase 4: Fine-tune {args.model.upper()} ({model_name}){'  [DRY-RUN]' if args.dry_run else ''}")
    print("=" * 60)
    print(f"  Device: {device}")
    print(f"  Epochs: {args.epochs}, LR: {args.lr}, Batch: {args.batch_size}")
    if args.dry_run:
        print("  ⚡ Dry-run: tiny data, 1 epoch, no checkpoint/report saved.")

    # 1. Load data
    print("\n[1/5] Loading data...")
    
    global LABEL_MAP, LABEL_NAMES, NUM_LABELS
    
    # Resolve dataset path: CLI arg → default data_v5.jsonl
    data_path = args.data_path or DEFAULT_DATA

    if not os.path.isfile(data_path):
        print(f"  ERROR: Dataset not found at: {data_path}")
        print("  Run first: python build_classifier_dataset.py")
        sys.exit(1)

    print(f"  Dataset: {data_path}")
    from sklearn.model_selection import train_test_split

    all_records = load_jsonl(data_path)
    unique_labels = sorted(set(r["label"] for r in all_records))
    LABEL_NAMES = unique_labels
    LABEL_MAP   = {lbl: idx for idx, lbl in enumerate(LABEL_NAMES)}
    NUM_LABELS  = len(LABEL_NAMES)

    print(f"  Detected {NUM_LABELS} classes: {LABEL_NAMES}")

    # Stratified split: 60% train / 10% val / 30% test
    labels_list = [r["label"] for r in all_records]
    train_data, temp_data = train_test_split(
        all_records, test_size=0.40, random_state=SEED, stratify=labels_list
    )
    temp_labels = [r["label"] for r in temp_data]
    val_data, test_data = train_test_split(
        temp_data, test_size=0.75, random_state=SEED, stratify=temp_labels
    )

    # Dry-run: slice to tiny balanced subset
    if args.dry_run:
        def _dry_slice(data, n_per_class):
            buckets = {}
            for r in data:
                buckets.setdefault(r["label"], []).append(r)
            out = []
            for v in buckets.values():
                out.extend(v[:n_per_class])
            return out
        train_data = _dry_slice(train_data, 4)
        val_data   = _dry_slice(val_data,   1)
        test_data  = _dry_slice(test_data,  1)

    train_texts = [r["text"] for r in train_data]
    train_labels = [LABEL_MAP[r["label"]] for r in train_data]
    val_texts = [r["text"] for r in val_data]
    val_labels = [LABEL_MAP[r["label"]] for r in val_data]
    test_texts = [r["text"] for r in test_data]
    test_labels = [LABEL_MAP[r["label"]] for r in test_data]

    print(f"  Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")

    # 2. Load model & tokenizer
    print(f"\n[2/5] Loading {model_name}...")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=NUM_LABELS
    ).to(device)

    # Count parameters
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}, Trainable: {trainable_params:,}")

    # 3. Create datasets
    # In dry-run use shorter max_length to save memory & time
    max_len = 32 if args.dry_run else MAX_LENGTH
    print(f"\n[3/5] Tokenizing (max_length={max_len})...")
    train_dataset = StyleDataset(train_texts, train_labels, tokenizer, max_len)
    val_dataset = StyleDataset(val_texts, val_labels, tokenizer, max_len)
    test_dataset = StyleDataset(test_texts, test_labels, tokenizer, max_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size)
    test_loader = DataLoader(test_dataset, batch_size=args.batch_size)

    # 4. Training
    print(f"\n[4/5] Training for {args.epochs} epochs...")
    from transformers import get_linear_schedule_with_warmup

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    total_steps = len(train_loader) * args.epochs
    warmup_steps = total_steps // 10
    scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    best_val_acc = 0
    best_epoch = 0
    epoch_logs = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc = train_epoch(model, train_loader, optimizer, scheduler, device)
        val_loss, val_preds, val_true = evaluate(model, val_loader, device)
        val_acc = (val_preds == val_true).mean()

        log = {
            "epoch": epoch,
            "train_loss": round(train_loss, 4),
            "train_acc": round(train_acc, 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(float(val_acc), 4),
        }
        epoch_logs.append(log)

        marker = " ★" if val_acc > best_val_acc else ""
        print(f"  Epoch {epoch}/{args.epochs} — "
              f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} | "
              f"val_loss={val_loss:.4f} val_acc={val_acc:.4f}{marker}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch = epoch
            if not args.dry_run:  # skip disk I/O in dry-run
                save_path = os.path.join(MODEL_DIR, f"best_{args.model}")
                model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)

    print(f"\n  Best epoch: {best_epoch} (val_acc={best_val_acc:.4f})")

    # 5. Test evaluation
    print("\n[5/5] Evaluating on test set...")
    if args.dry_run:
        # Re-use in-memory model (no checkpoint to reload)
        test_loss, test_preds, test_true = evaluate(model, test_loader, device)
    else:
        best_path = os.path.join(MODEL_DIR, f"best_{args.model}")
        model = AutoModelForSequenceClassification.from_pretrained(best_path).to(device)
        test_loss, test_preds, test_true = evaluate(model, test_loader, device)
    test_acc = (test_preds == test_true).mean()

    from sklearn.metrics import classification_report, confusion_matrix, f1_score

    test_f1 = f1_score(test_true, test_preds, average='macro')
    report = classification_report(test_true, test_preds, target_names=LABEL_NAMES)
    cm = confusion_matrix(test_true, test_preds)

    # ── Report ──
    print("\n" + "=" * 60)
    print(f"FINE-TUNE RESULTS ({args.model.upper()})")
    print("=" * 60)
    print(f"\nBest Epoch:     {best_epoch}")
    print(f"Val Accuracy:   {best_val_acc:.4f}")
    print(f"Test Accuracy:  {test_acc:.4f}")
    print(f"Test F1 (macro):{test_f1:.4f}")

    print(f"\nClassification Report (Test):")
    print(report)

    print(f"Confusion Matrix {NUM_LABELS}x{NUM_LABELS} (Test):")
    col_width = max(16, max(len(n) for n in LABEL_NAMES) + 2)
    actual_pred_label = "Actual \\ Pred"
    header = f"{actual_pred_label:<{col_width}}" + "".join(f"{name:>{col_width}}" for name in LABEL_NAMES)
    print(header)
    print("-" * len(header))
    for i, name in enumerate(LABEL_NAMES):
        row_str = f"{name:<{col_width}}" + "".join(f"{cm[i][j]:>{col_width}}" for j in range(NUM_LABELS))
        print(row_str)

    # Load baseline for comparison
    baseline_path = os.path.join(REPORT_DIR, "baseline_report.json")
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            baseline = json.load(f)
        baseline_test_acc = baseline.get("test_accuracy", 0)
        baseline_test_f1 = baseline.get("test_f1_macro", 0)

        print(f"\n{'─' * 60}")
        print("COMPARISON: Baseline vs Fine-tune")
        print(f"{'─' * 60}")
        print(f"  {'Metric':<20} {'Baseline':>12} {'Fine-tune':>12} {'Δ':>8}")
        print(f"  {'Test Accuracy':<20} {baseline_test_acc:>12.4f} {float(test_acc):>12.4f} {float(test_acc) - baseline_test_acc:>+8.4f}")
        print(f"  {'Test F1 (macro)':<20} {baseline_test_f1:>12.4f} {test_f1:>12.4f} {test_f1 - baseline_test_f1:>+8.4f}")

        delta_acc = float(test_acc) - baseline_test_acc
        if delta_acc < 0.02:
            print(f"\n  💡 Fine-tune gains < 2% over baseline.")
            print(f"     At 2-class scale, fine-tuning may NOT be worth the extra effort.")
            print(f"     The embedding+LogReg baseline is likely sufficient.")
        else:
            print(f"\n  ✅ Fine-tune gains {delta_acc:.1%} over baseline — worthwhile improvement.")

    if float(test_acc) > 0.95:
        print(f"\n{'WARNING ' * 8}")
        print(f"Accuracy > 95% — check for data leaks or trivial class separation ({NUM_LABELS} classes).")

    if args.dry_run:
        print("\n⚡ Dry-run complete — checkpoint/report NOT saved.")
        print("   Re-run without --dry-run on Kaggle GPU for full training.")
        return

    # Save report
    report_data = {
        "model": model_name,
        "model_key": args.model,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "batch_size": args.batch_size,
        "max_length": MAX_LENGTH,
        "best_epoch": best_epoch,
        "best_val_accuracy": float(best_val_acc),
        "test_accuracy": float(test_acc),
        "test_f1_macro": float(test_f1),
        "classification_report_test": report,
        "confusion_matrix_test": cm.tolist(),
        "epoch_logs": epoch_logs,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "warning_too_easy": float(test_acc) > 0.95,
    }

    report_path = os.path.join(REPORT_DIR, f"finetune_{args.model}_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    # Model manifest
    best_path = os.path.join(MODEL_DIR, f"best_{args.model}")
    manifest = {
        "model": model_name,
        "checkpoint_path": best_path,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "best_epoch": best_epoch,
        "test_accuracy": float(test_acc),
    }
    manifest_path = os.path.join(MODEL_DIR, "model_manifest.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Phase 4 complete!")
    print(f"   Model saved to: {best_path}")
    print(f"   Report saved to: {report_path}")


if __name__ == "__main__":
    main()
