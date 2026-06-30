"""
finetune_classifier.py
──────────────────────
Fine-tune XLM-RoBERTa (default) or PhoBERT for 5-class Vietnamese style
classification on the master-pipeline classifier_dataset.

Data source (produced by split_master_dataset.py):
  master_data/classifier_dataset/train.jsonl  → {"text": str, "label": int}
  master_data/classifier_dataset/val.jsonl

Label map (fixed, matches split_master_dataset.py):
  0 = Báo chí     1 = Chính luận   2 = Khoa học
  3 = Hành chính  4 = Sinh hoạt

Checkpoint is saved to:
  classifier_checkpoints/best_<model>/

W&B logging is enabled by default (--no-wandb to disable).

Usage:
  python finetune_classifier.py                     # XLM-R, 5 epochs
  python finetune_classifier.py --model phobert
  python finetune_classifier.py --dry-run           # CPU sanity check
  python finetune_classifier.py --epochs 10 --lr 1e-5 --batch-size 16
  python finetune_classifier.py --no-wandb          # disable W&B logging
"""

import os
import json
import argparse
import random
import numpy as np
import torch
from datetime import datetime, timezone
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

BASE_DIR   = os.path.dirname(__file__)
DATA_DIR   = os.path.join(BASE_DIR, "master_data", "classifier_dataset")
CKPT_DIR   = os.path.join(BASE_DIR, "classifier_checkpoints")
REPORT_DIR = os.path.join(BASE_DIR, "classifier_reports")

SEED       = 42
MAX_LENGTH = 256          # XLM-R handles up to 512; 256 covers most articles

# Fixed label map — must match split_master_dataset.py
LABEL_MAP: dict[int, str] = {
    0: "Báo chí",
    1: "Chính luận",
    2: "Khoa học",
    3: "Hành chính",
    4: "Sinh hoạt",
}
NUM_LABELS = len(LABEL_MAP)

MODEL_CHOICES: dict[str, str] = {
    # Primary: multilingual, no word-segmentation needed → best for prod
    "xlmr":    "xlm-roberta-base",
    # Alternative: Vietnamese-specific, requires underthesea word-segmentation
    "phobert": "vinai/phobert-base-v2",
}

# ──────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_jsonl(path: str) -> list[dict]:
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ──────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────

class StyleDataset(Dataset):
    """
    Tokenizes all texts once in __init__ for speed.
    Expects integer labels.
    """
    def __init__(
        self,
        texts: list[str],
        labels: list[int],
        tokenizer,
        max_length: int = MAX_LENGTH,
    ):
        self.encodings = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ──────────────────────────────────────────────────────────────────────
# Training / Evaluation loops
# ──────────────────────────────────────────────────────────────────────

def train_epoch(model, loader, optimizer, scheduler, device, scaler=None, grad_accum: int = 1) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    optimizer.zero_grad()
    for i, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        
        if scaler is not None:
            with torch.cuda.amp.autocast():
                outputs = model(**batch)
                loss = outputs.loss / grad_accum
            scaler.scale(loss).backward()
        else:
            outputs = model(**batch)
            loss = outputs.loss / grad_accum
            loss.backward()

        if (i + 1) % grad_accum == 0 or (i + 1) == len(loader):
            if scaler is not None:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scale_before = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                scale_after = scaler.get_scale()
                if scale_before <= scale_after:
                    scheduler.step()
            else:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
                
            optimizer.zero_grad()

        total_loss += loss.item() * grad_accum
        preds = outputs.logits.argmax(dim=-1)
        correct += (preds == batch["labels"]).sum().item()
        total   += len(batch["labels"])

    return total_loss / len(loader), correct / total


@torch.no_grad()
def eval_loop(model, loader, device) -> tuple[float, np.ndarray, np.ndarray]:
    model.eval()
    total_loss = 0.0
    all_preds, all_labels = [], []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        total_loss += outputs.loss.item()
        all_preds.extend(outputs.logits.argmax(dim=-1).cpu().numpy())
        all_labels.extend(batch["labels"].cpu().numpy())

    return total_loss / len(loader), np.array(all_preds), np.array(all_labels)


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Fine-tune XLM-R / PhoBERT for Vietnamese style classification"
    )
    parser.add_argument(
        "--model", type=str, default="xlmr", choices=MODEL_CHOICES,
        help="Backbone: 'xlmr' (default, no seg) or 'phobert' (requires underthesea)"
    )
    parser.add_argument("--epochs",     type=int,   default=5,    help="Training epochs")
    parser.add_argument("--lr",         type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--batch-size", type=int,   default=8,    help="Batch size (reduced to 8 to avoid OOM)")
    parser.add_argument("--grad-accum", type=int,   default=2,    help="Gradient accumulation steps")
    parser.add_argument("--fp16",       action="store_true",      help="Use FP16 mixed precision")
    parser.add_argument("--grad-ckpt",  action="store_true",      help="Enable gradient checkpointing to save VRAM")
    parser.add_argument("--max-length", type=int,   default=MAX_LENGTH,
                        help="Tokenizer max length (default 256)")
    parser.add_argument(
        "--train-path", type=str,
        default=os.path.join(DATA_DIR, "train.jsonl"),
        help="Path to classifier train.jsonl"
    )
    parser.add_argument(
        "--val-path", type=str,
        default=os.path.join(DATA_DIR, "val.jsonl"),
        help="Path to classifier val.jsonl"
    )
    parser.add_argument(
        "--dry-run", action="store_true",
        help="CPU sanity check: 1 epoch, tiny data, no checkpoint saved"
    )
    parser.add_argument(
        "--no-wandb", action="store_true",
        help="Disable Weights & Biases logging"
    )
    parser.add_argument(
        "--wandb-project", type=str, default="vdt-style-classifier",
        help="W&B project name (default: vdt-style-classifier)"
    )
    parser.add_argument(
        "--wandb-run-name", type=str, default="",
        help="W&B run name (default: auto-generated)"
    )
    args = parser.parse_args()

    if args.dry_run:
        args.epochs     = 1
        args.batch_size = 4
        args.max_length = 64

    set_seed(SEED)
    os.makedirs(CKPT_DIR,   exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    model_name = MODEL_CHOICES[args.model]
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    tag = "DRY-RUN " if args.dry_run else ""
    print("=" * 64)
    print(f"  {tag}Fine-tune {args.model.upper()} for Vietnamese Style Classification")
    print(f"  Backbone : {model_name}")
    print(f"  Device   : {device}  |  Epochs: {args.epochs}  |  LR: {args.lr}")
    print(f"  Batch    : {args.batch_size}  |  Max-len: {args.max_length}")
    print("=" * 64)

    # ── W&B init ─────────────────────────────────────────────────────
    use_wandb = not args.no_wandb and not args.dry_run
    if use_wandb:
        try:
            import wandb
            run_name = args.wandb_run_name or f"{args.model}_ep{args.epochs}_lr{args.lr}"
            wandb.init(
                project=args.wandb_project,
                name=run_name,
                config={
                    "model":       model_name,
                    "model_key":   args.model,
                    "epochs":      args.epochs,
                    "lr":          args.lr,
                    "batch_size":  args.batch_size,
                    "grad_accum":  args.grad_accum,
                    "fp16":        args.fp16,
                    "grad_ckpt":   args.grad_ckpt,
                    "max_length":  args.max_length,
                    "num_labels":  NUM_LABELS,
                    "label_map":   LABEL_MAP,
                    "seed":        SEED,
                },
            )
            print(f"  W&B run: {wandb.run.url}")
        except ImportError:
            print("  WARNING: wandb not installed — logging disabled. pip install wandb")
            use_wandb = False
    else:
        print(f"  W&B logging: {'disabled (dry-run)' if args.dry_run else 'disabled (--no-wandb)'}")

    # ── 1. Load data ─────────────────────────────────────────────────
    print("\n[1/5] Loading classifier_dataset …")
    for path in (args.train_path, args.val_path):
        if not os.path.isfile(path):
            print(f"  ERROR: not found → {path}")
            print("  Run split_master_dataset.py first.")
            return

    train_records = load_jsonl(args.train_path)
    val_records   = load_jsonl(args.val_path)

    # Dry-run: keep 4 per class for train, 1 per class for val
    if args.dry_run:
        def _trim(records: list[dict], n: int) -> list[dict]:
            buckets: dict[int, list] = {}
            for r in records:
                buckets.setdefault(r["label"], []).append(r)
            out = []
            for v in buckets.values():
                out.extend(v[:n])
            return out
        train_records = _trim(train_records, 4)
        val_records   = _trim(val_records,   1)

    train_texts  = [r["text"]  for r in train_records]
    train_labels = [r["label"] for r in train_records]
    val_texts    = [r["text"]  for r in val_records]
    val_labels   = [r["label"] for r in val_records]

    print(f"  Train: {len(train_texts)}  |  Val: {len(val_texts)}")
    from collections import Counter
    dist = Counter(train_labels)
    print("  Train label distribution:")
    for lbl_int, cnt in sorted(dist.items()):
        print(f"    [{lbl_int}] {LABEL_MAP.get(lbl_int, '?'):<14s}: {cnt}")

    # ── 2. Tokenizer + Model ─────────────────────────────────────────
    print(f"\n[2/5] Loading {model_name} …")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=NUM_LABELS,
        # Pass id2label / label2id for HF inference API compatibility
        id2label=LABEL_MAP,
        label2id={v: k for k, v in LABEL_MAP.items()},
    ).to(device)

    if args.grad_ckpt:
        model.gradient_checkpointing_enable()

    total_p     = sum(p.numel() for p in model.parameters())
    trainable_p = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parameters — total: {total_p:,}  trainable: {trainable_p:,}")

    # ── 3. Datasets & Loaders ────────────────────────────────────────
    print(f"\n[3/5] Tokenizing (max_length={args.max_length}) …")
    train_ds = StyleDataset(train_texts, train_labels, tokenizer, args.max_length)

    has_val = len(val_texts) > 0
    if not has_val:
        print("  WARNING: val set is empty — val metrics will be skipped.")
        print("  Run split_master_dataset.py with more data to get a val split.")

    val_ds = StyleDataset(val_texts, val_labels, tokenizer, args.max_length) if has_val else None

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=(device == "cuda"))
    val_loader   = (DataLoader(val_ds, batch_size=args.batch_size,
                               num_workers=0, pin_memory=(device == "cuda"))
                    if has_val else None)

    # ── 4. Training ──────────────────────────────────────────────────
    print(f"\n[4/5] Training for {args.epochs} epoch(s) …")
    from transformers import get_linear_schedule_with_warmup

    optimizer    = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    
    # Adjust total steps for gradient accumulation
    total_steps  = (len(train_loader) // args.grad_accum) * args.epochs
    warmup_steps = max(1, total_steps // 10)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.cuda.amp.GradScaler() if (args.fp16 and device == "cuda") else None

    best_val_acc = 0.0
    best_epoch   = 0
    epoch_logs   = []
    ckpt_path    = os.path.join(CKPT_DIR, f"best_{args.model}")

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(model, train_loader, optimizer, scheduler, device, scaler, args.grad_accum)

        if has_val:
            vl_loss, vl_preds, vl_true = eval_loop(model, val_loader, device)
            vl_acc = float((vl_preds == vl_true).mean())
            improved = vl_acc > best_val_acc
            star     = " ★" if improved else ""
            print(
                f"  Epoch {epoch}/{args.epochs} — "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val_loss={vl_loss:.4f} val_acc={vl_acc:.4f}{star}"
            )
        else:
            vl_loss = vl_acc = 0.0
            improved = epoch == args.epochs   # save last epoch if no val
            print(
                f"  Epoch {epoch}/{args.epochs} — "
                f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} | "
                f"val: N/A (empty val set)"
            )

        epoch_log = {
            "epoch": epoch, "train_loss": round(tr_loss, 4),
            "train_acc": round(tr_acc, 4), "val_loss": round(vl_loss, 4),
            "val_acc": round(vl_acc, 4),
        }
        epoch_logs.append(epoch_log)

        if use_wandb:
            log_dict = {
                "epoch":      epoch,
                "train/loss": tr_loss,
                "train/acc":  tr_acc,
                "lr":         scheduler.get_last_lr()[0],
            }
            if has_val:
                log_dict["val/loss"] = vl_loss
                log_dict["val/acc"]  = vl_acc
            wandb.log(log_dict)

        if improved:
            if has_val:
                best_val_acc = vl_acc
            best_epoch   = epoch
            if not args.dry_run:
                model.save_pretrained(ckpt_path)
                tokenizer.save_pretrained(ckpt_path)
                print(f"    → checkpoint saved to {ckpt_path}")
                if use_wandb:
                    wandb.run.summary["best_val_acc"]  = best_val_acc
                    wandb.run.summary["best_epoch"]    = best_epoch

    print(f"\n  Best epoch: {best_epoch}  (val_acc={best_val_acc:.4f})")

    # ── 5. Final val report (best checkpoint) ────────────────────────
    print("\n[5/5] Final evaluation on val set …")
    if not has_val:
        print("  Skipped — val set is empty.")
        if args.dry_run:
            print("\n⚡ Dry-run complete — no checkpoint/report saved.")
        return

    if not args.dry_run and os.path.isdir(ckpt_path):
        model = AutoModelForSequenceClassification.from_pretrained(ckpt_path).to(device)

    _, final_preds, final_true = eval_loop(model, val_loader, device)

    final_acc = float((final_preds == final_true).mean())

    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    label_names = [LABEL_MAP[i] for i in range(NUM_LABELS)]
    val_f1   = f1_score(final_true, final_preds, average="macro")
    report   = classification_report(final_true, final_preds, target_names=label_names)
    cm       = confusion_matrix(final_true, final_preds)

    print("\n" + "=" * 64)
    print(f"  RESULTS — {args.model.upper()} ({model_name})")
    print("=" * 64)
    print(f"  Best epoch  : {best_epoch}")
    print(f"  Val accuracy: {final_acc:.4f}")
    print(f"  Val F1 macro: {val_f1:.4f}")
    print(f"\nClassification Report:\n{report}")

    col_w        = max(16, max(len(n) for n in label_names) + 2)
    header_label = r"Actual \ Pred"
    header = f"{header_label:<{col_w}}" + "".join(f"{n:>{col_w}}" for n in label_names)
    print("Confusion Matrix:")
    print(header)
    print("-" * len(header))
    for i, name in enumerate(label_names):
        print(f"{name:<{col_w}}" + "".join(f"{cm[i][j]:>{col_w}}" for j in range(NUM_LABELS)))

    if use_wandb:
        # Per-class F1 to W&B
        from sklearn.metrics import f1_score as _f1
        per_class_f1 = _f1(final_true, final_preds, average=None, zero_division=0)
        wandb.log({
            "final/val_accuracy": final_acc,
            "final/val_f1_macro": val_f1,
            **{f"final/f1_{label_names[i]}": float(per_class_f1[i]) for i in range(NUM_LABELS)},
        })
        # Confusion matrix as W&B table
        cm_table = wandb.Table(
            columns=[r"Actual \ Pred"] + label_names,
            data=[[label_names[i]] + [int(cm[i][j]) for j in range(NUM_LABELS)]
                  for i in range(NUM_LABELS)]
        )
        wandb.log({"confusion_matrix": cm_table})

    if final_acc > 0.95:
        print(f"\n⚠️  Val accuracy > 95% — verify there is no data leakage.")

    if args.dry_run:
        print("\n⚡ Dry-run complete — no checkpoint/report saved.")
        return

    # ── Save report ──────────────────────────────────────────────────
    report_data = {
        "model":                model_name,
        "model_key":            args.model,
        "timestamp":            datetime.now(timezone.utc).isoformat(),
        "seed":                 SEED,
        "epochs":               args.epochs,
        "best_epoch":           best_epoch,
        "learning_rate":        args.lr,
        "batch_size":           args.batch_size,
        "max_length":           args.max_length,
        "label_map":            LABEL_MAP,
        "num_labels":           NUM_LABELS,
        "best_val_accuracy":    best_val_acc,
        "val_accuracy":         final_acc,
        "val_f1_macro":         val_f1,
        "classification_report": report,
        "confusion_matrix":     cm.tolist(),
        "epoch_logs":           epoch_logs,
        "total_params":         total_p,
        "trainable_params":     trainable_p,
        "checkpoint_path":      ckpt_path,
        "data_train":           args.train_path,
        "data_val":             args.val_path,
    }

    report_path = os.path.join(REPORT_DIR, f"finetune_{args.model}_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    if use_wandb:
        wandb.log_artifact(ckpt_path, name=f"classifier_{args.model}", type="model")
        wandb.finish()

    print(f"\n✅  Done.")
    print(f"   Checkpoint : {ckpt_path}")
    print(f"   Report     : {report_path}")


if __name__ == "__main__":
    main()
