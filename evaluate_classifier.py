
import os
import json
import argparse
import numpy as np
import torch
from datetime import datetime, timezone
from collections import defaultdict
from torch.utils.data import Dataset, DataLoader

# ──────────────────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────────────────

BASE_DIR   = os.path.dirname(__file__)
DATA_DIR   = os.path.join(BASE_DIR, "master_data", "classifier_dataset")
CKPT_DIR   = os.path.join(BASE_DIR, "classifier_checkpoints")
REPORT_DIR = os.path.join(BASE_DIR, "classifier_reports")

MAX_LENGTH = 256
BATCH_SIZE = 32

LABEL_MAP: dict[int, str] = {
    0: "Báo chí",
    1: "Chính luận",
    2: "Khoa học",
    3: "Hành chính",
    4: "Sinh hoạt",
}
NUM_LABELS  = len(LABEL_MAP)
LABEL_NAMES = [LABEL_MAP[i] for i in range(NUM_LABELS)]


# ──────────────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────────────

class StyleDataset(Dataset):
    def __init__(self, texts: list[str], labels: list[int], tokenizer, max_length: int):
        self.encodings = tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt",
        )
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.texts  = texts

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, idx: int) -> dict:
        item = {k: v[idx] for k, v in self.encodings.items()}
        item["labels"] = self.labels[idx]
        return item


# ──────────────────────────────────────────────────────────────────────
# Inference
# ──────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model, loader: DataLoader, device: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    all_preds, all_labels, all_probs = [], [], []

    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        outputs = model(**batch)
        probs   = torch.softmax(outputs.logits, dim=-1)

        all_preds.extend(outputs.logits.argmax(dim=-1).cpu().numpy())
        all_labels.extend(batch["labels"].cpu().numpy())
        all_probs.extend(probs.cpu().numpy())

    return np.array(all_preds), np.array(all_labels), np.array(all_probs)


# ──────────────────────────────────────────────────────────────────────
# Reporting
# ──────────────────────────────────────────────────────────────────────

def print_confusion_matrix(cm: np.ndarray, label_names: list[str]) -> None:
    col_w        = max(16, max(len(n) for n in label_names) + 2)
    header_label = r"Actual \ Pred"
    header = f"{header_label:<{col_w}}" + "".join(f"{n:>{col_w}}" for n in label_names)
    print(header)
    print("─" * len(header))
    for i, name in enumerate(label_names):
        print(f"{name:<{col_w}}" + "".join(f"{cm[i][j]:>{col_w}}" for j in range(len(label_names))))


def save_confusion_matrix_png(cm: np.ndarray, label_names: list[str], path: str) -> bool:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap="Blues")
        plt.colorbar(im, ax=ax)
        ax.set_xticks(range(len(label_names)))
        ax.set_yticks(range(len(label_names)))
        ax.set_xticklabels(label_names, rotation=30, ha="right", fontsize=9)
        ax.set_yticklabels(label_names, fontsize=9)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        thresh = cm.max() / 2.0
        for i in range(len(label_names)):
            for j in range(len(label_names)):
                ax.text(j, i, str(cm[i][j]),
                        ha="center", va="center",
                        color="white" if cm[i][j] > thresh else "black", fontsize=10)
        plt.tight_layout()
        plt.savefig(path, dpi=150)
        plt.close()
        return True
    except ImportError:
        return False


def calibration_summary(probs: np.ndarray, true_labels: np.ndarray) -> dict:
    summary = {}
    for cls_idx, cls_name in LABEL_MAP.items():
        mask_true = true_labels == cls_idx
        if not mask_true.any():
            continue
        correct   = true_labels[mask_true] == np.array(probs[mask_true].argmax(axis=1))
        conf_all  = probs[mask_true, cls_idx].mean()
        conf_corr = probs[mask_true][correct, cls_idx].mean() if correct.any()  else float("nan")
        conf_wrong= probs[mask_true][~correct, cls_idx].mean() if (~correct).any() else float("nan")
        summary[cls_name] = {
            "mean_confidence":          round(float(conf_all),  4),
            "mean_conf_correct":        round(float(conf_corr), 4),
            "mean_conf_incorrect":      round(float(conf_wrong),4),
            "n_correct":                int(correct.sum()),
            "n_incorrect":              int((~correct).sum()),
        }
    return summary


def collect_misclassified(
    texts: list[str],
    preds: np.ndarray,
    true_labels: np.ndarray,
    probs: np.ndarray,
    top_n: int = 10,
) -> list[dict]:
    misses = []
    for i, (pred, true) in enumerate(zip(preds, true_labels)):
        if pred != true:
            misses.append({
                "idx":          i,
                "true_label":   LABEL_MAP.get(int(true),  str(true)),
                "pred_label":   LABEL_MAP.get(int(pred),  str(pred)),
                "confidence":   round(float(probs[i, pred]), 4),
                "text_preview": texts[i][:200].replace("\n", " "),
            })
    misses.sort(key=lambda x: x["confidence"], reverse=True)
    return misses[:top_n]


# ──────────────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Evaluate a fine-tuned style classifier")
    parser.add_argument("--model", type=str, default="xlmr", choices=["xlmr", "phobert"])
    parser.add_argument("--ckpt", type=str, default="")
    parser.add_argument("--split", type=str, default="val", choices=["train", "val"])
    parser.add_argument("--data-path", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=MAX_LENGTH)
    parser.add_argument("--top-misses", type=int, default=10)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--wandb-project", type=str, default="vdt-style-classifier")
    parser.add_argument("--wandb-run-name", type=str, default="")
    args = parser.parse_args()

    os.makedirs(REPORT_DIR, exist_ok=True)

    ckpt_path = args.ckpt or os.path.join(CKPT_DIR, f"best_{args.model}")
    data_path = args.data_path or os.path.join(DATA_DIR, f"{args.split}.jsonl")
    device    = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 64)
    print(f"  Evaluate Style Classifier")
    print(f"  Checkpoint : {ckpt_path}")
    print(f"  Data       : {data_path}  (split={args.split})")
    print(f"  Device     : {device}")
    print("=" * 64)

    use_wandb = not args.no_wandb and not args.dry_run
    if use_wandb:
        try:
            import wandb
            run_name = args.wandb_run_name or f"eval_{args.model}_{args.split}"
            wandb.init(project=args.wandb_project, name=run_name, job_type="eval", config={"model": args.model})
            print(f"  W&B run: {wandb.run.url}")
        except ImportError:
            print("  WARNING: wandb not installed — logging disabled.")
            use_wandb = False
    else:
        print(f"  W&B logging: {'disabled (dry-run)' if args.dry_run else 'disabled (--no-wandb)'}")

    print("\n[1/4] Loading data …")
    if not os.path.isfile(data_path):
        print(f"  ERROR: not found → {data_path}")
        return

    records = []
    with open(data_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip(): records.append(json.loads(line))

    if args.dry_run:
        records = records[:20]
        print(f"  [DRY-RUN] Using first {len(records)} records")

    texts  = [r["text"]  for r in records]
    labels = [r["label"] for r in records]
    
    from collections import Counter
    dist = Counter(labels)
    print("  Label distribution:")
    for lbl_int, cnt in sorted(dist.items()):
        print(f"    [{lbl_int}] {LABEL_MAP.get(lbl_int, '?'):<14s}: {cnt}")

    print(f"\n[2/4] Loading checkpoint: {ckpt_path} …")
    if not os.path.isdir(ckpt_path):
        print(f"  ERROR: checkpoint not found.")
        return

    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    tokenizer = AutoTokenizer.from_pretrained(ckpt_path)
    model     = AutoModelForSequenceClassification.from_pretrained(ckpt_path).to(device)
    
    print(f"\n[3/4] Running inference …")
    dataset = StyleDataset(texts, labels, tokenizer, args.max_length)
    loader  = DataLoader(dataset, batch_size=args.batch_size, pin_memory=(device == "cuda"))

    preds, true_labels, probs = run_inference(model, loader, device)
    accuracy = float((preds == true_labels).mean())

    print(f"\n[4/4] Computing metrics …")
    from sklearn.metrics import classification_report, confusion_matrix, f1_score
    macro_f1    = f1_score(true_labels, preds, average="macro", zero_division=0)
    weighted_f1 = f1_score(true_labels, preds, average="weighted", zero_division=0)
    report      = classification_report(true_labels, preds, target_names=LABEL_NAMES, zero_division=0)
    cm          = confusion_matrix(true_labels, preds, labels=list(range(NUM_LABELS)))
    cal         = calibration_summary(probs, true_labels)
    misses      = collect_misclassified(texts, preds, true_labels, probs, args.top_misses)

    print(f"\nAccuracy: {accuracy:.4f} | Macro F1: {macro_f1:.4f}")
    print(f"\nClassification Report:\n{report}")
    print("Confusion Matrix:")
    print_confusion_matrix(cm, LABEL_NAMES)

    if misses:
        print(f"\nTop {len(misses)} Misclassified:")
        for i, m in enumerate(misses, 1):
            print(f"  [{i}] true={m['true_label']} pred={m['pred_label']} conf={m['confidence']:.3f}")

    if use_wandb:
        per_class_f1 = f1_score(true_labels, preds, average=None, zero_division=0)
        wandb.log({
            "eval/macro_f1":    macro_f1,
            "eval/weighted_f1": weighted_f1,
            **{f"eval/f1_{LABEL_NAMES[i]}": float(per_class_f1[i]) for i in range(NUM_LABELS)},
        })

        # Calibration table
        cal_table = wandb.Table(
            columns=["Class", "MeanConf", "Conf_Correct", "Conf_Incorrect", "N_Correct", "N_Incorrect"]
        )
        for cls_name, stats in cal.items():
            cal_table.add_data(
                cls_name,
                stats["mean_confidence"],
                stats["mean_conf_correct"],
                stats["mean_conf_incorrect"] if not np.isnan(stats["mean_conf_incorrect"]) else -1,
                stats["n_correct"],
                stats["n_incorrect"],
            )
        wandb.log({"calibration": cal_table})

        # Confusion matrix table
        cm_table = wandb.Table(
            columns=["Actual / Pred"] + LABEL_NAMES,
            data=[[LABEL_NAMES[i]] + [int(cm[i][j]) for j in range(NUM_LABELS)]
                  for i in range(NUM_LABELS)]
        )
        wandb.log({"confusion_matrix": cm_table})

    if args.dry_run:
        print("\n⚡ Dry-run — report not saved.")
        return

    # ── Save report ──────────────────────────────────────────────────
    ts  = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
    png = os.path.join(REPORT_DIR, f"confusion_{args.model}_{args.split}_{ts}.png")
    saved_png = save_confusion_matrix_png(cm, LABEL_NAMES, png)

    report_data = {
        "model_key":             args.model,
        "checkpoint":            ckpt_path,
        "data_path":             data_path,
        "split":                 args.split,
        "timestamp":             datetime.now(timezone.utc).isoformat(),
        "num_records":           len(texts),
        "accuracy":              accuracy,
        "macro_f1":              macro_f1,
        "weighted_f1":           weighted_f1,
        "classification_report": report,
        "confusion_matrix":      cm.tolist(),
        "label_map":             {str(k): v for k, v in LABEL_MAP.items()},
        "calibration":           cal,
        "top_misclassified":     misses,
        "confusion_matrix_png":  png if saved_png else None,
    }

    report_path = os.path.join(REPORT_DIR, f"eval_{args.model}_{args.split}_{ts}.json")
    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report_data, f, ensure_ascii=False, indent=2)

    if use_wandb:
        if saved_png:
            wandb.log({"confusion_matrix_img": wandb.Image(png)})
        wandb.finish()

    print(f"\n✅  Report saved → {report_path}")
    if saved_png:
        print(f"   Confusion PNG → {png}")
    else:
        print("   (install matplotlib for confusion matrix PNG)")


if __name__ == "__main__":
    main()
