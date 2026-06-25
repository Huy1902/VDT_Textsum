"""
finetune_h100.py — Fine-tune PhoBERT / XLM-R on H100 GPU (Optimized)
======================================================================
Identical logic to finetune_classifier.py but with H100-specific optimizations:

  • bfloat16 (bf16) — H100's native dtype, no GradScaler needed
  • Flash Attention 2  — via attn_implementation="flash_attention_2"
  • torch.compile()   — PyTorch 2.0+ kernel fusion (reduce-overhead mode)
  • TF32 matmul       — enabled by default on H100 for extra throughput
  • Large batch size  — default 64 (H100 has 80 GB HBM3)
  • DataLoader tweaks — pin_memory, persistent_workers, num_workers=4
  • Per-step throughput logging (samples/sec)
  • Layerwise LR decay (head LR > encoder LR)

Default dataset: dataset_v2/data_v5.jsonl (5-class, local sources only).

Usage:
    python finetune_h100.py                       # default: phobert, 5 epochs
    python finetune_h100.py --model xlmr          # XLM-R
    python finetune_h100.py --epochs 10 --lr 3e-5
    python finetune_h100.py --no-compile          # skip torch.compile (debug)
    python finetune_h100.py --dry-run             # 1 epoch, tiny data, CPU-safe

Build dataset first:
    python build_classifier_dataset.py
"""

import os
import sys
import json
import time
import argparse
import numpy as np
import torch
import torch.nn as nn
from datetime import datetime, timezone
from collections import Counter
from contextlib import nullcontext

from torch.utils.data import Dataset, DataLoader

# ── Config ──
DATA_DIR     = os.path.join(os.path.dirname(__file__), "data")
DEFAULT_DATA = os.path.join(os.path.dirname(__file__), "dataset_v2", "data_v5.jsonl")
MODEL_DIR    = os.path.join(os.path.dirname(__file__), "models")
REPORT_DIR   = os.path.join(os.path.dirname(__file__), "reports")

SEED       = 42
MAX_LENGTH = 256        # PhoBERT max is 256; increase to 512 only for xlmr

# Dynamic label set
LABEL_MAP   = {}
LABEL_NAMES = []
NUM_LABELS  = 0

MODEL_CHOICES = {
    "phobert": "vinai/phobert-base-v2",
    "xlmr":    "xlm-roberta-base",
}

# H100 TF32: speeds up fp32 matmul on Hopper with minimal precision loss
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True


# ── Utilities ──

def set_seed(seed: int):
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


def gpu_info() -> str:
    if not torch.cuda.is_available():
        return "CPU only"
    name  = torch.cuda.get_device_name(0)
    total = torch.cuda.get_device_properties(0).total_memory / 1e9
    return f"{name} ({total:.0f} GB)"


# ── Dataset ──

class StyleDataset(Dataset):
    """Pre-tokenize all texts once in __init__ (fastest for H100 throughput)."""
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int = 256):
        self.encodings = tokenizer(
            texts,
            padding="max_length",   # static shape → better torch.compile perf
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ── Training ──

def train_epoch(model, dataloader, optimizer, scheduler, device,
                autocast_ctx, scaler=None):
    """One training epoch with bf16 autocast."""
    model.train()
    total_loss = 0.0
    correct    = 0
    total      = 0
    t0         = time.perf_counter()

    for batch in dataloader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}

        with autocast_ctx:
            outputs = model(**batch)
            loss    = outputs.loss

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        scheduler.step()
        optimizer.zero_grad(set_to_none=True)   # faster than zero_grad()

        total_loss += loss.item()
        preds       = outputs.logits.argmax(dim=-1)
        correct    += (preds == batch["labels"]).sum().item()
        total      += len(batch["labels"])

    elapsed       = time.perf_counter() - t0
    throughput    = total / elapsed
    return total_loss / len(dataloader), correct / total, throughput


@torch.no_grad()
def evaluate(model, dataloader, device, autocast_ctx):
    """Evaluation with bf16 autocast."""
    model.eval()
    total_loss = 0.0
    all_preds  = []
    all_labels = []

    for batch in dataloader:
        batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
        with autocast_ctx:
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


# ── Layerwise LR decay ──

def get_optimizer(model, base_lr: float, weight_decay: float = 0.01,
                  encoder_lr_scale: float = 0.1):
    """
    Two parameter groups:
      - Classification head: base_lr
      - Encoder (PhoBERT/XLM-R): base_lr × encoder_lr_scale
    Layerwise decay prevents encoder from catastrophic forgetting at high LR.
    """
    head_params    = []
    encoder_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if "classifier" in name or "pooler" in name:
            head_params.append(p)
        else:
            encoder_params.append(p)

    param_groups = [
        {"params": head_params,    "lr": base_lr,                     "weight_decay": weight_decay},
        {"params": encoder_params, "lr": base_lr * encoder_lr_scale,  "weight_decay": weight_decay},
    ]
    return torch.optim.AdamW(param_groups, betas=(0.9, 0.999), eps=1e-8)


# ── Main ──

def main():
    parser = argparse.ArgumentParser(description="Fine-tune classifier on H100")
    parser.add_argument("--model", type=str, default="phobert",
                        choices=MODEL_CHOICES.keys(), help="Encoder backbone")
    parser.add_argument("--epochs",     type=int,   default=5,    help="Training epochs")
    parser.add_argument("--lr",         type=float, default=3e-5, help="Base learning rate")
    parser.add_argument("--batch-size", type=int,   default=64,   help="Per-GPU batch size")
    parser.add_argument("--max-length", type=int,   default=256,  help="Max token length")
    parser.add_argument("--warmup-ratio", type=float, default=0.1,
                        help="Fraction of steps used for LR warmup")
    parser.add_argument("--data-path",  type=str,   default="",
                        help="Path to .jsonl dataset (default: dataset_v2/data_v5.jsonl)")
    parser.add_argument("--no-compile", action="store_true",
                        help="Disable torch.compile (useful for debugging)")
    parser.add_argument("--no-flash",   action="store_true",
                        help="Disable Flash Attention 2 (fallback to SDPA)")
    parser.add_argument("--fp16",       action="store_true",
                        help="Use fp16 instead of bf16 (not recommended on H100)")
    parser.add_argument("--dry-run",    action="store_true",
                        help="CPU sanity check: 1 epoch, tiny data, no save")
    args = parser.parse_args()

    # Dry-run overrides
    if args.dry_run:
        args.epochs    = 1
        args.batch_size = 4
        args.max_length = 32
        args.no_compile = True   # torch.compile fails on CPU

    set_seed(SEED)
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    model_name = MODEL_CHOICES[args.model]
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Precision setup ──
    if device == "cuda":
        if args.fp16:
            amp_dtype   = torch.float16
            use_scaler  = True
        else:
            amp_dtype   = torch.bfloat16   # H100 native dtype, stable w/o scaler
            use_scaler  = False
        autocast_ctx = torch.amp.autocast(device_type="cuda", dtype=amp_dtype)
        scaler       = torch.cuda.amp.GradScaler() if use_scaler else None
    else:
        autocast_ctx = nullcontext()
        scaler       = None
        use_scaler   = False

    print("=" * 68)
    print(f"H100 Fine-tune: {args.model.upper()} ({model_name}){'  [DRY-RUN]' if args.dry_run else ''}")
    print("=" * 68)
    print(f"  GPU          : {gpu_info()}")
    print(f"  Precision    : {'fp16 + GradScaler' if args.fp16 else 'bf16 (native H100)'}")
    print(f"  Epochs       : {args.epochs}  |  LR: {args.lr}  |  Batch: {args.batch_size}")
    print(f"  Max length   : {args.max_length}")
    print(f"  torch.compile: {'DISABLED' if args.no_compile else 'ENABLED (reduce-overhead)'}")
    print(f"  Flash Attn 2 : {'DISABLED' if args.no_flash else 'ENABLED (if supported)'}")

    # ── 1. Load data ──
    print("\n[1/5] Loading data...")
    global LABEL_MAP, LABEL_NAMES, NUM_LABELS

    data_path = args.data_path or DEFAULT_DATA
    if not os.path.isfile(data_path):
        print(f"  ERROR: Dataset not found at: {data_path}")
        print("  Run first: python build_classifier_dataset.py")
        sys.exit(1)

    print(f"  Dataset: {data_path}")
    from sklearn.model_selection import train_test_split

    all_records   = load_jsonl(data_path)
    unique_labels = sorted(set(r["label"] for r in all_records))
    LABEL_NAMES   = unique_labels
    LABEL_MAP     = {lbl: idx for idx, lbl in enumerate(LABEL_NAMES)}
    NUM_LABELS    = len(LABEL_NAMES)

    print(f"  Detected {NUM_LABELS} classes: {LABEL_NAMES}")

    labels_list = [r["label"] for r in all_records]
    train_data, temp_data = train_test_split(
        all_records, test_size=0.20, random_state=SEED, stratify=labels_list
    )
    temp_labels = [r["label"] for r in temp_data]
    val_data, test_data = train_test_split(
        temp_data, test_size=0.50, random_state=SEED, stratify=temp_labels
    )

    # Dry-run: tiny balanced slice
    if args.dry_run:
        def _dry_slice(data, n_per_class):
            buckets = {}
            for r in data:
                buckets.setdefault(r["label"], []).append(r)
            return [item for v in buckets.values() for item in v[:n_per_class]]
        train_data = _dry_slice(train_data, 4)
        val_data   = _dry_slice(val_data,   1)
        test_data  = _dry_slice(test_data,  1)

    train_texts  = [r["text"] for r in train_data]
    train_labels_int = [LABEL_MAP[r["label"]] for r in train_data]
    val_texts    = [r["text"] for r in val_data]
    val_labels_int   = [LABEL_MAP[r["label"]] for r in val_data]
    test_texts   = [r["text"] for r in test_data]
    test_labels_int  = [LABEL_MAP[r["label"]] for r in test_data]

    print(f"  Train: {len(train_texts)}, Val: {len(val_texts)}, Test: {len(test_texts)}")

    # ── 2. Load model & tokenizer ──
    print(f"\n[2/5] Loading {model_name}...")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # Try Flash Attention 2 (requires transformers ≥ 4.36 + flash_attn package)
    model_kwargs = {"num_labels": NUM_LABELS}
    if not args.no_flash and device == "cuda":
        try:
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                attn_implementation="flash_attention_2",
                torch_dtype=torch.bfloat16,
                **model_kwargs,
            ).to(device)
            print("  ✓ Flash Attention 2 enabled")
        except Exception as e:
            print(f"  ⚠ Flash Attention 2 unavailable ({e}), falling back to SDPA")
            model = AutoModelForSequenceClassification.from_pretrained(
                model_name, **model_kwargs
            ).to(device)
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            model_name, **model_kwargs
        ).to(device)

    total_params     = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Total params: {total_params:,}  |  Trainable: {trainable_params:,}")

    # ── torch.compile ── (PyTorch ≥ 2.0, major speedup on H100 Triton kernels)
    if not args.no_compile and device == "cuda":
        print("  Compiling model with torch.compile(mode='reduce-overhead')...")
        model = torch.compile(model, mode="reduce-overhead")
        print("  ✓ torch.compile done")

    # ── 3. Tokenize & DataLoaders ──
    print(f"\n[3/5] Tokenizing (max_length={args.max_length})...")
    train_ds = StyleDataset(train_texts, train_labels_int, tokenizer, args.max_length)
    val_ds   = StyleDataset(val_texts,   val_labels_int,   tokenizer, args.max_length)
    test_ds  = StyleDataset(test_texts,  test_labels_int,  tokenizer, args.max_length)

    loader_kwargs = dict(
        batch_size       = args.batch_size,
        pin_memory       = (device == "cuda"),   # async host→device transfer
        num_workers      = 0 if args.dry_run else 4,
        persistent_workers = (not args.dry_run and device == "cuda"),
    )
    train_loader = DataLoader(train_ds, shuffle=True,  **loader_kwargs)
    val_loader   = DataLoader(val_ds,   shuffle=False, **loader_kwargs)
    test_loader  = DataLoader(test_ds,  shuffle=False, **loader_kwargs)

    # ── 4. Training ──
    print(f"\n[4/5] Training for {args.epochs} epochs...")
    from transformers import get_cosine_schedule_with_warmup

    optimizer    = get_optimizer(model, base_lr=args.lr)
    total_steps  = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * args.warmup_ratio)
    scheduler    = get_cosine_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    print(f"  Total steps: {total_steps}  |  Warmup: {warmup_steps}  |  LR schedule: cosine")
    print(f"  {'Epoch':>5}  {'train_loss':>10}  {'train_acc':>9}  {'val_loss':>8}  {'val_acc':>8}  {'sps':>8}")
    print(f"  {'─'*5}  {'─'*10}  {'─'*9}  {'─'*8}  {'─'*8}  {'─'*8}")

    best_val_acc = 0.0
    best_epoch   = 0
    epoch_logs   = []

    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, sps = train_epoch(
            model, train_loader, optimizer, scheduler, device,
            autocast_ctx, scaler
        )
        val_loss, val_preds, val_true = evaluate(model, val_loader, device, autocast_ctx)
        val_acc = float((val_preds == val_true).mean())

        log = {
            "epoch":      epoch,
            "train_loss": round(train_loss, 4),
            "train_acc":  round(train_acc, 4),
            "val_loss":   round(val_loss, 4),
            "val_acc":    round(val_acc, 4),
            "samples_per_sec": round(sps, 1),
        }
        epoch_logs.append(log)

        marker = " ★" if val_acc > best_val_acc else ""
        print(f"  {epoch:>5}  {train_loss:>10.4f}  {train_acc:>9.4f}  "
              f"{val_loss:>8.4f}  {val_acc:>8.4f}  {sps:>7.0f}/s{marker}")

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_epoch   = epoch
            if not args.dry_run:
                save_path = os.path.join(MODEL_DIR, f"best_{args.model}_h100")
                # Unwrap compiled model before saving
                raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model
                raw_model.save_pretrained(save_path)
                tokenizer.save_pretrained(save_path)

    print(f"\n  Best epoch: {best_epoch}  (val_acc={best_val_acc:.4f})")

    # ── 5. Test evaluation ──
    print("\n[5/5] Evaluating on test set...")
    if args.dry_run:
        test_loss, test_preds, test_true = evaluate(model, test_loader, device, autocast_ctx)
    else:
        from transformers import AutoModelForSequenceClassification as AMSC
        best_path = os.path.join(MODEL_DIR, f"best_{args.model}_h100")
        best_model = AMSC.from_pretrained(best_path).to(device)
        if not args.no_compile and device == "cuda":
            best_model = torch.compile(best_model, mode="reduce-overhead")
        test_loss, test_preds, test_true = evaluate(best_model, test_loader, device, autocast_ctx)

    test_acc = float((test_preds == test_true).mean())

    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    test_f1  = f1_score(test_true, test_preds, average="macro")
    report   = classification_report(test_true, test_preds, target_names=LABEL_NAMES)
    cm       = confusion_matrix(test_true, test_preds)

    # ── Report ──
    print("\n" + "=" * 68)
    print(f"FINE-TUNE RESULTS  ({args.model.upper()}  H100-optimized)")
    print("=" * 68)
    print(f"\n  Best Epoch    : {best_epoch}")
    print(f"  Val Accuracy  : {best_val_acc:.4f}")
    print(f"  Test Accuracy : {test_acc:.4f}")
    print(f"  Test F1 macro : {test_f1:.4f}")
    print(f"\nClassification Report (Test):\n{report}")

    # Confusion matrix
    col_w    = max(14, max(len(n) for n in LABEL_NAMES) + 2)
    row_hdr  = "Actual \\ Pred"
    hdr      = f"{row_hdr:<{col_w}}" + "".join(f"{n:>{col_w}}" for n in LABEL_NAMES)
    print(f"Confusion Matrix {NUM_LABELS}×{NUM_LABELS} (Test):")
    print(hdr)
    print("─" * len(hdr))
    for i, name in enumerate(LABEL_NAMES):
        print(f"{name:<{col_w}}" + "".join(f"{cm[i][j]:>{col_w}}" for j in range(NUM_LABELS)))

    # Comparison vs baseline
    baseline_path = os.path.join(REPORT_DIR, "baseline_report.json")
    if os.path.exists(baseline_path):
        with open(baseline_path) as f:
            baseline = json.load(f)
        b_acc = baseline.get("test_accuracy", 0)
        b_f1  = baseline.get("test_f1_macro", 0)
        print(f"\n{'─' * 68}")
        print("COMPARISON: Baseline (LogReg) vs Fine-tune (H100)")
        print(f"{'─' * 68}")
        print(f"  {'Metric':<20} {'Baseline':>12} {'Fine-tune':>12} {'Δ':>8}")
        print(f"  {'Test Accuracy':<20} {b_acc:>12.4f} {test_acc:>12.4f} {test_acc - b_acc:>+8.4f}")
        print(f"  {'Test F1 (macro)':<20} {b_f1:>12.4f} {test_f1:>12.4f} {test_f1 - b_f1:>+8.4f}")
        delta = test_acc - b_acc
        if delta < 0.02:
            print("\n  💡 Fine-tune gain < 2% — embedding+LogReg baseline may suffice.")
        else:
            print(f"\n  ✅ Fine-tune gains {delta:.1%} over baseline — worthwhile!")

    if test_acc > 0.95:
        print(f"\n{'WARNING ' * 6}")
        print(f"Accuracy > 95% — verify no data leak / trivial class separation.")

    if args.dry_run:
        print("\n⚡ Dry-run complete — checkpoint/report NOT saved.")
        return

    # ── Save report ──
    report_data = {
        "script":         "finetune_h100.py",
        "model":          model_name,
        "model_key":      args.model,
        "timestamp":      datetime.now(timezone.utc).isoformat(),
        "gpu":            gpu_info(),
        "precision":      "bf16" if not args.fp16 else "fp16",
        "flash_attn2":    not args.no_flash,
        "torch_compile":  not args.no_compile,
        "seed":           SEED,
        "epochs":         args.epochs,
        "learning_rate":  args.lr,
        "batch_size":     args.batch_size,
        "max_length":     args.max_length,
        "warmup_ratio":   args.warmup_ratio,
        "best_epoch":     best_epoch,
        "best_val_accuracy":  best_val_acc,
        "test_accuracy":      test_acc,
        "test_f1_macro":      test_f1,
        "classification_report_test": report,
        "confusion_matrix_test":      cm.tolist(),
        "epoch_logs":     epoch_logs,
        "total_params":   total_params,
        "trainable_params": trainable_params,
        "warning_too_easy": test_acc > 0.95,
    }

    report_path = os.path.join(REPORT_DIR, f"finetune_{args.model}_h100_report.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    best_path = os.path.join(MODEL_DIR, f"best_{args.model}_h100")
    manifest  = {
        "model":            model_name,
        "checkpoint_path":  best_path,
        "timestamp":        datetime.now(timezone.utc).isoformat(),
        "seed":             SEED,
        "best_epoch":       best_epoch,
        "test_accuracy":    test_acc,
        "precision":        "bf16" if not args.fp16 else "fp16",
    }
    manifest_path = os.path.join(MODEL_DIR, "model_manifest_h100.json")
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)

    print(f"\n✅ Done!")
    print(f"   Model  → {best_path}")
    print(f"   Report → {report_path}")


if __name__ == "__main__":
    main()
