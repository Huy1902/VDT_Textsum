#!/usr/bin/env python3
"""Precompute classifier/extractor components for predicted-input SFT evaluation."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
TRAIN_ROOT = SRC_ROOT / "train"
for path in (SRC_ROOT, TRAIN_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from sft_study import DEFAULT_RESULT_ROOT, DEFAULT_SPLIT_DIR, read_jsonl, write_jsonl  # noqa: E402

DEFAULT_CLASSIFIER_PATH = (
    Path(__file__).resolve().parents[2]
    / "checkpoints"
    / "classifier"
    / "xlm-roberta-base"
    / "final_adapter"
)
DEFAULT_EXTRACTOR_PATH = (
    Path(__file__).resolve().parents[2]
    / "checkpoints"
    / "extractor"
    / "Qwen2.5-0.5B-Instruct"
    / "final_adapter"
)


def source_id(text: str) -> str:
    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


STYLE_TO_KEY = {
    "Báo chí": "báo_chí",
    "Chính luận": "chính_luận",
    "Khoa học": "khoa_học",
    "Hành chính": "hành_chính",
    "Sinh hoạt": "sinh_hoạt",
}


def _require_source(source: str, allow_hub: bool, name: str) -> tuple[str, bool]:
    path = Path(source).expanduser()
    if path.is_dir():
        return str(path), True
    if path.is_absolute():
        raise FileNotFoundError(f"Local {name} not found: {path}")
    if allow_hub:
        return source, False
    raise FileNotFoundError(
        f"Local {name} not found: {source}. Pass --allow-hub for a Hub model ID."
    )


def load_classifier(
    checkpoint: str,
    device: str,
    *,
    base_model: str | None,
    tokenizer_path: str | None,
    allow_hub: bool,
):
    """Load a classifier while preserving its checkpoint-specific label order."""
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    checkpoint_source, checkpoint_local = _require_source(
        checkpoint, allow_hub, "classifier checkpoint"
    )
    adapter_config = Path(checkpoint_source) / "adapter_config.json"
    is_adapter = checkpoint_local and adapter_config.is_file()
    if is_adapter:
        with adapter_config.open(encoding="utf-8") as file:
            recorded_base = json.load(file).get("base_model_name_or_path")
        model_source, model_local = _require_source(
            base_model or recorded_base or "", allow_hub, "classifier base model"
        )
    else:
        model_source, model_local = checkpoint_source, checkpoint_local

    selected_tokenizer = tokenizer_path or (
        checkpoint_source
        if checkpoint_local
        and (Path(checkpoint_source) / "tokenizer_config.json").is_file()
        else model_source
    )
    tokenizer_source, tokenizer_local = _require_source(
        selected_tokenizer, allow_hub, "classifier tokenizer"
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source, local_files_only=tokenizer_local
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        local_files_only=model_local,
        torch_dtype=torch.float32 if not device.startswith("cuda") else None,
    )
    if is_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, checkpoint_source, local_files_only=True)
    model.to(device).eval()
    return model, tokenizer


def run_classifier(text: str, model, tokenizer, max_length: int):
    import torch

    device = next(
        parameter.device
        for parameter in model.parameters()
        if parameter.device.type != "meta"
    )
    inputs = tokenizer(
        text, truncation=True, max_length=max_length, return_tensors="pt"
    ).to(device)
    with torch.inference_mode():
        probabilities = model(**inputs).logits.softmax(dim=-1)[0]
    style_id = int(probabilities.argmax().item())
    id2label = model.config.id2label
    style = id2label.get(style_id, id2label.get(str(style_id)))
    if style not in STYLE_TO_KEY:
        raise ValueError(
            f"Classifier label {style!r} is unsupported; labels={id2label}"
        )
    return style_id, style, STYLE_TO_KEY[style], float(probabilities[style_id].item())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DEFAULT_SPLIT_DIR / "test.jsonl")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_RESULT_ROOT / "predicted_components.jsonl",
    )
    parser.add_argument("--classifier-path", default=str(DEFAULT_CLASSIFIER_PATH))
    parser.add_argument("--extractor-path", default=str(DEFAULT_EXTRACTOR_PATH))
    parser.add_argument("--classifier-base-model")
    parser.add_argument("--extractor-base-model")
    parser.add_argument("--classifier-tokenizer")
    parser.add_argument("--extractor-tokenizer")
    parser.add_argument("--allow-hub", action="store_true")
    parser.add_argument("--device", default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--classifier-max-length", type=int, default=512)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--num-samples", type=int, default=-1)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    from inference_pipeline import (
        load_causal_lm,
        run_extractor,
    )

    device = args.device
    if device is None:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"

    records = read_jsonl(args.input)
    if args.num_samples > 0:
        records = records[: args.num_samples]

    existing = {}
    if args.output.is_file() and not args.overwrite:
        existing = {
            row["source_id"]: row
            for row in read_jsonl(args.output)
            if isinstance(row.get("source_id"), str)
        }
    pending = [row for row in records if source_id(row["source_text"]) not in existing]
    print(f"Input={len(records)} cached={len(records) - len(pending)} pending={len(pending)}")
    if not pending:
        return

    classifier, classifier_tokenizer = load_classifier(
        args.classifier_path,
        device,
        base_model=args.classifier_base_model,
        tokenizer_path=args.classifier_tokenizer,
        allow_hub=args.allow_hub,
    )
    extractor, extractor_tokenizer = load_causal_lm(
        args.extractor_path,
        device,
        base_model=args.extractor_base_model,
        tokenizer_path=args.extractor_tokenizer,
        allow_hub=args.allow_hub,
        load_in_4bit=args.load_in_4bit,
    )

    for index, record in enumerate(pending, 1):
        text = record["source_text"]
        _, style, style_key, confidence = run_classifier(
            text,
            classifier,
            classifier_tokenizer,
            args.classifier_max_length,
        )
        structure, evidence = run_extractor(
            text,
            style,
            extractor,
            extractor_tokenizer,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
            temperature=0.0,
        )
        sid = source_id(text)
        existing[sid] = {
            "source_id": sid,
            "predicted_style": style,
            "predicted_style_key": style_key,
            "style_confidence": confidence,
            "predicted_structure": structure,
            "predicted_evidence": evidence,
        }
        write_jsonl(
            args.output,
            (
                existing[source_id(row["source_text"])]
                for row in records
                if source_id(row["source_text"]) in existing
            ),
        )
        print(f"[{index}/{len(pending)}] style={style_key} structure={structure!r}")
    print(f"Saved {len(existing)} predicted component rows to {args.output}")


if __name__ == "__main__":
    main()
