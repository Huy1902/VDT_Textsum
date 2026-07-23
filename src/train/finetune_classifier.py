
import os
import json
import argparse
import random
import math
import numpy as np
import torch
from datetime import datetime, timezone
from torch.utils.data import Dataset, DataLoader
from training_config import parse_args_with_config

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

BASE_DIR   = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT  = os.path.abspath(os.path.join(BASE_DIR, "..", ".."))
DATA_DIR   = os.path.join(REPO_ROOT, "data", "vietnamese", "classifier")
CKPT_DIR   = os.path.join(REPO_ROOT, "checkpoints", "classifier")
REPORT_DIR = os.path.join(REPO_ROOT, "reports", "classifier")
DEFAULT_MODEL = os.path.join(REPO_ROOT, "models", "xlm-roberta-base")

SEED       = 42
MAX_LENGTH = 256          # XLM-R handles up to 512; 256 covers most articles

# Fixed label map — must match split_master_dataset.py
LABEL_MAP: dict[int, str] = {
    0: "Báo chí",
    1: "Khoa học",
    2: "Chính luận",
    3: "Hành chính",
}
LABEL_KEYS = {
    0: "báo_chí",
    1: "khoa_học",
    2: "chính_luận",
    3: "hành_chính",
}
NUM_LABELS = len(LABEL_MAP)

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


def record_label(record: dict) -> int:
    """Accept both the structure dataset's `label` and newer `style_id` field."""
    value = record.get("label", record.get("style_id"))
    if not isinstance(value, int):
        raise ValueError("Classifier rows require an integer 'label' or 'style_id'")
    return value


def record_text(record: dict) -> str:
    """Accept both raw classifier rows and completed structure master rows."""
    value = record.get("text", record.get("source_text"))
    if not isinstance(value, str) or not value.strip():
        raise ValueError("Classifier rows require non-empty 'text' or 'source_text'")
    return value


def resolve_model_sources(model: str, tokenizer: str | None, allow_hub: bool):
    """Use local files by default; Hub access must be explicitly enabled."""
    tokenizer = tokenizer or model
    if not allow_hub:
        for name, path in (("model", model), ("tokenizer", tokenizer)):
            if not os.path.isdir(path):
                raise FileNotFoundError(
                    f"Local {name} directory not found: {path}\n"
                    "Provide a complete local checkpoint, or pass --allow-hub "
                    "to explicitly permit a Hugging Face model ID."
                )
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_OFFLINE"] = "1"
    return model, tokenizer, not allow_hub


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

def train_epoch(
    model, loader, optimizer, scheduler, device, scaler=None,
    grad_accum: int = 1, precision: str = "fp32",
) -> tuple[float, float]:
    model.train()
    total_loss, correct, total = 0.0, 0, 0

    optimizer.zero_grad()
    for i, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        
        use_amp = device == "cuda" and precision in {"fp16", "bf16"}
        amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
        if use_amp:
            with torch.autocast(device_type="cuda", dtype=amp_dtype):
                outputs = model(**batch)
                loss = outputs.loss / grad_accum
            if scaler is not None:
                scaler.scale(loss).backward()
            else:
                loss.backward()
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
    parser = argparse.ArgumentParser(description="Fine-tune a Vietnamese four-style classifier")
    parser.add_argument(
        "--model", type=str, default=DEFAULT_MODEL,
        help="Local base-model directory (default: models/xlm-roberta-base)"
    )
    parser.add_argument("--tokenizer", type=str, default=None,
                        help="Optional local tokenizer directory; defaults to --model")
    parser.add_argument("--allow-hub", action="store_true",
                        help="Allow --model/--tokenizer to be downloaded from Hugging Face Hub")
    parser.add_argument("--training-mode", choices=("lora", "full"), default="lora",
                        help="Train a LoRA adapter or every model parameter")
    parser.add_argument("--epochs",     type=int,   default=5,    help="Training epochs")
    parser.add_argument("--lr",         type=float, default=2e-5, help="Learning rate")
    parser.add_argument("--batch-size", type=int,   default=8,    help="Batch size (reduced to 8 to avoid OOM)")
    parser.add_argument("--grad-accum", type=int,   default=2,    help="Gradient accumulation steps")
    parser.add_argument("--precision", choices=("fp32", "fp16", "bf16"), default="fp32")
    parser.add_argument(
        "--grad-ckpt",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable gradient checkpointing to save VRAM",
    )
    parser.add_argument("--max-length", type=int,   default=MAX_LENGTH,
                        help="Tokenizer max length (default 256)")
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=32)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument(
        "--output-dir",
        type=str,
        default=CKPT_DIR,
        help="Task checkpoint root; the model name is appended automatically",
    )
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
    args = parse_args_with_config(parser)

    if args.dry_run:
        args.epochs     = 1
        args.batch_size = 4
        args.max_length = 64

    set_seed(SEED)
    os.makedirs(REPORT_DIR, exist_ok=True)

    model_name, tokenizer_name, local_files_only = resolve_model_sources(
        args.model, args.tokenizer, args.allow_hub
    )
    model_tag = os.path.basename(os.path.normpath(model_name))
    model_output_dir = os.path.join(args.output_dir, model_tag)
    device     = "cuda" if torch.cuda.is_available() else "cpu"

    tag = "DRY-RUN " if args.dry_run else ""
    print("=" * 64)
    print(f"  {tag}Fine-tune {model_tag} for Vietnamese Style Classification")
    print(f"  Backbone : {model_name}")
    print(f"  Loading  : {'local only' if local_files_only else 'Hugging Face Hub allowed'}")
    print(f"  Device   : {device}  |  Epochs: {args.epochs}  |  LR: {args.lr}")
    print(f"  Training : {args.training_mode}  |  Precision: {args.precision}")
    print(f"  Batch    : {args.batch_size}  |  Max-len: {args.max_length}")
    print("=" * 64)

    # ── W&B init ─────────────────────────────────────────────────────
    use_wandb = not args.no_wandb and not args.dry_run
    if use_wandb:
        try:
            import wandb
            run_name = args.wandb_run_name or f"{model_tag}_ep{args.epochs}_lr{args.lr}"
            wandb.init(
                project=args.wandb_project,
                name=run_name,
                config={
                    "model":       model_name,
                    "tokenizer":   tokenizer_name,
                    "allow_hub":   args.allow_hub,
                    "epochs":      args.epochs,
                    "lr":          args.lr,
                    "batch_size":  args.batch_size,
                    "grad_accum":  args.grad_accum,
                    "precision":   args.precision,
                    "training_mode": args.training_mode,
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
                buckets.setdefault(record_label(r), []).append(r)
            out = []
            for v in buckets.values():
                out.extend(v[:n])
            return out
        train_records = _trim(train_records, 4)
        val_records   = _trim(val_records,   1)

    train_texts  = [record_text(r) for r in train_records]
    train_labels = [record_label(r) for r in train_records]
    val_texts    = [record_text(r) for r in val_records]
    val_labels   = [record_label(r) for r in val_records]

    invalid_labels = (set(train_labels) | set(val_labels)) - set(LABEL_MAP)
    if invalid_labels:
        raise ValueError(
            f"Invalid style labels: {sorted(invalid_labels)}; expected {sorted(LABEL_MAP)}"
        )

    print(f"  Train: {len(train_texts)}  |  Val: {len(val_texts)}")
    from collections import Counter
    dist = Counter(train_labels)
    print("  Train label distribution:")
    for lbl_int, cnt in sorted(dist.items()):
        print(f"    [{lbl_int}] {LABEL_MAP.get(lbl_int, '?'):<14s}: {cnt}")

    # ── 2. Tokenizer + Model ─────────────────────────────────────────
    print(f"\n[2/5] Loading {model_name} …")
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_name, local_files_only=local_files_only
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        local_files_only=local_files_only,
        num_labels=NUM_LABELS,
        # Pass id2label / label2id for HF inference API compatibility
        ignore_mismatched_sizes=True,
        id2label=LABEL_KEYS,
        label2id={v: k for k, v in LABEL_KEYS.items()},
    ).to(device)

    if args.training_mode == "lora":
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(
            model,
            LoraConfig(
                task_type="SEQ_CLS",
                r=args.lora_r,
                lora_alpha=args.lora_alpha,
                lora_dropout=args.lora_dropout,
                target_modules=["query", "key", "value"],
            ),
        )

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

    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=args.lr,
        weight_decay=0.01,
    )
    
    # Adjust total steps for gradient accumulation
    total_steps = math.ceil(len(train_loader) / args.grad_accum) * args.epochs
    warmup_steps = max(1, total_steps // 10)
    scheduler    = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)

    scaler = torch.amp.GradScaler("cuda") if (
        args.precision == "fp16" and device == "cuda"
    ) else None

    best_val_acc = 0.0
    best_epoch   = 0
    epoch_logs   = []
    ckpt_path = os.path.join(
        model_output_dir,
        "final_adapter" if args.training_mode == "lora" else "final_model",
    )

    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = train_epoch(
            model, train_loader, optimizer, scheduler, device, scaler,
            args.grad_accum, args.precision,
        )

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
        if args.training_mode == "lora":
            from peft import PeftModel
            base_model = AutoModelForSequenceClassification.from_pretrained(
                model_name,
                local_files_only=local_files_only,
                num_labels=NUM_LABELS,
                id2label=LABEL_KEYS,
                label2id={v: k for k, v in LABEL_KEYS.items()},
            )
            model = PeftModel.from_pretrained(
                base_model, ckpt_path, local_files_only=True
            ).to(device)
        else:
            model = AutoModelForSequenceClassification.from_pretrained(
                ckpt_path, local_files_only=True
            ).to(device)

    _, final_preds, final_true = eval_loop(model, val_loader, device)

    final_acc = float((final_preds == final_true).mean())

    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    label_names = [LABEL_MAP[i] for i in range(NUM_LABELS)]
    val_f1   = f1_score(final_true, final_preds, average="macro")
    report   = classification_report(final_true, final_preds, target_names=label_names)
    cm       = confusion_matrix(final_true, final_preds)

    print("\n" + "=" * 64)
    print(f"  RESULTS — {model_tag} ({model_name})")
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
        "tokenizer":            tokenizer_name,
        "allow_hub":            args.allow_hub,
        "training_mode":        args.training_mode,
        "config":               args.config,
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

    report_path = os.path.join(
        REPORT_DIR, f"finetune_{model_tag}_{args.training_mode}_report.json"
    )
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    if use_wandb:
        wandb.log_artifact(ckpt_path, name=f"classifier_{model_tag}", type="model")
        wandb.finish()

    print(f"\n✅  Done.")
    print(f"   Checkpoint : {ckpt_path}")
    print(f"   Report     : {report_path}")


if __name__ == "__main__":
    main()
