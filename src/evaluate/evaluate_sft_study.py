#!/usr/bin/env python3
"""Evaluate the 16-cell SFT matrix and report the four planned contrasts."""

from __future__ import annotations

import argparse
import gc
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

SRC_ROOT = Path(__file__).resolve().parents[1]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from sft_study import (  # noqa: E402
    BACKBONES,
    DEFAULT_CHECKPOINT_ROOT,
    DEFAULT_RESULT_ROOT,
    DEFAULT_SPLIT_DIR,
    EXPERIMENTS,
    build_messages,
    experiment_matrix,
    expected_roles,
    naturalize,
    normalize_role,
    read_jsonl,
    role_sections,
    run_name,
    strip_generation_wrappers,
    write_jsonl,
)


SENTENCE_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", choices=[*EXPERIMENTS, "all"], default="all")
    parser.add_argument("--backbone", choices=[*BACKBONES, "all"], default="all")
    parser.add_argument("--checkpoint-root", type=Path, default=DEFAULT_CHECKPOINT_ROOT)
    parser.add_argument("--checkpoint", type=Path, help="Override one selected checkpoint")
    parser.add_argument("--base-model", help="Override base model for one selected adapter")
    parser.add_argument("--allow-hub", action="store_true")
    parser.add_argument("--test-file", type=Path, default=DEFAULT_SPLIT_DIR / "test.jsonl")
    parser.add_argument(
        "--prompt-profile",
        choices=["study", "legacy-full"],
        default="study",
        help="Use legacy-full only for abstractors trained by finetune_abstractor.py",
    )
    parser.add_argument(
        "--component-mode",
        choices=["oracle", "predicted", "both"],
        default="both",
        help="Direct cells always use oracle style; predicted applies to Full cells",
    )
    parser.add_argument(
        "--predicted-components",
        type=Path,
        default=DEFAULT_RESULT_ROOT / "predicted_components.jsonl",
    )
    parser.add_argument("--output-root", type=Path, default=DEFAULT_RESULT_ROOT / "results")
    parser.add_argument("--summary-file", type=Path, default=DEFAULT_RESULT_ROOT / "study_summary.json")
    parser.add_argument("--device", default=None)
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--num-samples", type=int, default=-1)
    parser.add_argument("--bertscore", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def source_id(text: str) -> str:
    import hashlib

    normalized = " ".join(text.casefold().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def selected_runs(args: argparse.Namespace):
    runs = experiment_matrix()
    if args.backbone != "all":
        runs = [run for run in runs if run[0] == args.backbone]
    if args.experiment != "all":
        runs = [run for run in runs if run[1].experiment_id == args.experiment]
    if args.checkpoint and len(runs) != 1:
        raise ValueError("--checkpoint requires one --backbone and one --experiment")
    if args.prompt_profile == "legacy-full" and any(
        not experiment.uses_full_pipeline for _, experiment in runs
    ):
        raise ValueError("--prompt-profile legacy-full can evaluate only F-N or F-A")
    return runs


def checkpoint_for(args: argparse.Namespace, backbone_key: str, experiment) -> Path:
    if args.checkpoint:
        checkpoint = args.checkpoint
    else:
        parent = args.checkpoint_root / run_name(backbone_key, experiment.experiment_id)
        adapter = parent / "final_adapter"
        full = parent / "final_model"
        checkpoint = adapter if adapter.is_dir() else full
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    return checkpoint


def require_source(source: str, allow_hub: bool) -> tuple[str, bool]:
    path = Path(source).expanduser()
    if path.is_dir():
        return str(path), True
    if path.is_absolute():
        raise FileNotFoundError(f"Local model not found: {path}")
    if not allow_hub:
        raise FileNotFoundError(
            f"Model {source!r} is not local; pass --allow-hub to permit Hub access"
        )
    return source, False


def load_model(
    checkpoint: Path,
    *,
    explicit_base: str | None,
    allow_hub: bool,
    device: str,
    load_in_4bit: bool,
):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    adapter_config = checkpoint / "adapter_config.json"
    is_adapter = adapter_config.is_file()
    if is_adapter:
        with adapter_config.open(encoding="utf-8") as file:
            adapter_values = json.load(file)
        base = explicit_base or adapter_values.get("base_model_name_or_path")
        if not base:
            raise ValueError(f"No base model recorded in {adapter_config}")
        model_source, model_local = require_source(str(base), allow_hub)
    else:
        model_source, model_local = str(checkpoint), True

    tokenizer_source = checkpoint if (checkpoint / "tokenizer_config.json").is_file() else model_source
    tokenizer_local = Path(tokenizer_source).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=True,
        local_files_only=tokenizer_local,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    dtype = (
        torch.float32
        if not device.startswith("cuda")
        else torch.bfloat16
        if torch.cuda.is_bf16_supported()
        else torch.float16
    )
    kwargs = {
        "trust_remote_code": True,
        "local_files_only": model_local,
        "torch_dtype": dtype,
        "attn_implementation": "eager",
    }
    if load_in_4bit:
        if not device.startswith("cuda"):
            raise ValueError("--load-in-4bit requires CUDA")
        kwargs.update(
            quantization_config=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=dtype,
                bnb_4bit_use_double_quant=True,
            ),
            device_map={"": device},
        )
    model = AutoModelForCausalLM.from_pretrained(model_source, **kwargs)
    if not load_in_4bit:
        model.to(device)
    if is_adapter:
        model = PeftModel.from_pretrained(model, str(checkpoint), local_files_only=True)
    model.eval()
    return model, tokenizer


def model_device(model):
    return next(parameter.device for parameter in model.parameters() if parameter.device.type != "meta")


def generate(model, tokenizer, messages: list[dict], args: argparse.Namespace) -> str:
    import torch

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=args.max_input_tokens,
    ).to(model_device(model))
    with torch.inference_mode():
        output = model.generate(
            **inputs,
            max_new_tokens=args.max_new_tokens,
            do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )
    new_tokens = output[0, inputs["input_ids"].shape[-1] :]
    return strip_generation_wrappers(tokenizer.decode(new_tokens, skip_special_tokens=True))


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).casefold()
    return re.findall(r"\w+", text, flags=re.UNICODE)


def token_f1(left: str, right: str) -> float:
    left_counts, right_counts = Counter(tokens(left)), Counter(tokens(right))
    overlap = sum((left_counts & right_counts).values())
    if not left_counts or not right_counts or not overlap:
        return 0.0
    precision = overlap / sum(left_counts.values())
    recall = overlap / sum(right_counts.values())
    return 2 * precision * recall / (precision + recall)


def order_score(sequence: list[int]) -> float:
    pairs = [(a, b) for i, a in enumerate(sequence) for b in sequence[i + 1 :] if a != b]
    return sum(a < b for a, b in pairs) / len(pairs) if pairs else (1.0 if sequence else 0.0)


def structure_scores(prediction: str, record: dict) -> dict[str, float]:
    reference_sections = role_sections(record["abstractive_summary"])
    roles = [role for role, _ in reference_sections] or expected_roles(record)
    predicted_sections = role_sections(prediction)
    predicted_roles = [role for role, _ in predicted_sections]

    role_recall = (
        sum(role in predicted_roles for role in roles) / len(roles) if roles else 0.0
    )
    role_exact = float(predicted_roles == roles)
    known_indices = [roles.index(role) for role in predicted_roles if role in roles]
    explicit_order = order_score(known_indices)

    if predicted_sections:
        units = [content for _, content in predicted_sections if content]
    else:
        units = [unit.strip() for unit in SENTENCE_RE.split(naturalize(prediction)) if unit.strip()]

    if not reference_sections or not units:
        semantic_content = semantic_coverage = semantic_order = 0.0
    else:
        similarities = [
            [token_f1(unit, reference_content) for _, reference_content in reference_sections]
            for unit in units
        ]
        semantic_content = sum(max(row[index] for row in similarities) for index in range(len(roles))) / len(roles)
        assignments = [max(range(len(roles)), key=lambda index: row[index]) for row in similarities]
        positive_assignments = [
            assignment
            for assignment, row in zip(assignments, similarities)
            if row[assignment] > 0
        ]
        semantic_coverage = len(set(positive_assignments)) / len(roles)
        semantic_order = order_score(positive_assignments)

    role_alignment = 100 * (
        0.50 * semantic_content + 0.25 * semantic_coverage + 0.25 * semantic_order
    )
    return {
        "role_label_recall": role_recall * 100,
        "role_label_exact": role_exact * 100,
        "role_label_order": explicit_order * 100,
        "semantic_role_content": semantic_content * 100,
        "semantic_role_coverage": semantic_coverage * 100,
        "semantic_role_order": semantic_order * 100,
        "role_alignment": role_alignment,
    }


def content_scores(prediction: str, record: dict) -> dict[str, float]:
    from rouge_score import rouge_scorer

    scorer = rouge_scorer.RougeScorer(
        ["rouge1", "rouge2", "rougeL"], use_stemmer=False
    )
    prediction_natural = naturalize(prediction)
    reference = record["natural_summary"]
    scores = scorer.score(reference, prediction_natural)
    return {
        "rouge1": scores["rouge1"].fmeasure * 100,
        "rouge2": scores["rouge2"].fmeasure * 100,
        "rougeL": scores["rougeL"].fmeasure * 100,
    }


def mean_metrics(rows: list[dict]) -> dict[str, float]:
    metric_keys = [
        "rouge1",
        "rouge2",
        "rougeL",
        "role_label_recall",
        "role_label_exact",
        "role_label_order",
        "semantic_role_content",
        "semantic_role_coverage",
        "semantic_role_order",
        "role_alignment",
    ]
    return {
        key: sum(float(row[key]) for row in rows) / len(rows)
        for key in metric_keys
    }


def add_bertscore(rows: list[dict]) -> float:
    import evaluate

    metric = evaluate.load("bertscore")
    result = metric.compute(
        predictions=[row["prediction_natural"] for row in rows],
        references=[row["reference_natural"] for row in rows],
        lang="vi",
    )
    return sum(result["f1"]) / len(result["f1"]) * 100


def component_modes(experiment, requested: str) -> list[str]:
    if not experiment.uses_full_pipeline:
        return ["oracle"]
    return ["oracle", "predicted"] if requested == "both" else [requested]


def evaluate_one(
    args: argparse.Namespace,
    backbone_key: str,
    experiment,
    mode: str,
    records: list[dict],
    predicted: dict[str, dict],
) -> dict:
    import torch

    checkpoint = checkpoint_for(args, backbone_key, experiment)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, tokenizer = load_model(
        checkpoint,
        explicit_base=args.base_model,
        allow_hub=args.allow_hub,
        device=device,
        load_in_4bit=args.load_in_4bit,
    )
    name = run_name(backbone_key, experiment.experiment_id)
    print(f"\nEvaluating {name} components={mode} samples={len(records)}")
    rows = []
    for index, record in enumerate(records, 1):
        components = None
        if mode == "predicted":
            sid = source_id(record["source_text"])
            if sid not in predicted:
                raise KeyError(
                    f"No predicted components for source {sid}; run predict_sft_components.py"
                )
            components = predicted[sid]
        messages = build_messages(
            record,
            experiment,
            components=components,
            include_target=False,
            prompt_profile=args.prompt_profile,
        )
        prediction = generate(model, tokenizer, messages, args)
        row = {
            "source_id": source_id(record["source_text"]),
            "style_key": record.get("style_key"),
            "backbone": backbone_key,
            "experiment_id": experiment.experiment_id,
            "input_design": experiment.input_design,
            "output_target": experiment.output_target,
            "component_mode": mode,
            "prediction": prediction,
            "prediction_natural": naturalize(prediction),
            "reference_natural": record["natural_summary"],
            **content_scores(prediction, record),
            **structure_scores(prediction, record),
        }
        rows.append(row)
        print(
            f"[{index}/{len(records)}] R-L={row['rougeL']:.2f} "
            f"role={row['role_alignment']:.2f}"
        )

    metrics = mean_metrics(rows)
    if mode == "predicted":
        metrics["component_style_accuracy"] = (
            sum(
                predicted[row["source_id"]].get("predicted_style_key")
                == row["style_key"]
                for row in rows
            )
            / len(rows)
            * 100
        )
        metrics["component_structure_exact"] = (
            sum(
                normalize_role(
                    predicted[row["source_id"]].get("predicted_structure", "")
                )
                == normalize_role(record["target_structure"])
                for row, record in zip(rows, records)
            )
            / len(rows)
            * 100
        )
    if args.bertscore:
        metrics["bertscore_f1"] = add_bertscore(rows)
    mode_dir = (
        mode
        if args.prompt_profile == "study"
        else f"{mode}__{args.prompt_profile}"
    )
    output_dir = args.output_root / name / mode_dir
    write_jsonl(output_dir / "predictions.jsonl", rows)
    output_dir.mkdir(parents=True, exist_ok=True)
    aggregate = {
        "backbone": backbone_key,
        "model_id": BACKBONES[backbone_key],
        "experiment_id": experiment.experiment_id,
        "input_design": experiment.input_design,
        "output_target": experiment.output_target,
        "component_mode": mode,
        "prompt_profile": args.prompt_profile,
        "checkpoint": str(checkpoint.resolve()),
        "num_samples": len(rows),
        **metrics,
    }
    with (output_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(aggregate, file, ensure_ascii=False, indent=2)
    print(json.dumps(aggregate, ensure_ascii=False, indent=2))
    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return aggregate


def average(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def difference(rows: list[dict], filters_a: dict, filters_b: dict, metric: str) -> float | None:
    def matches(row, filters):
        return all(row.get(key) == value for key, value in filters.items())

    a = [row[metric] for row in rows if matches(row, filters_a)]
    b = [row[metric] for row in rows if matches(row, filters_b)]
    if not a or not b:
        return None
    return average(a) - average(b)


def build_study_summary(aggregates: list[dict]) -> dict:
    pipeline_gains = []
    annotation_gains = []
    predicted_retention = []
    predicted_vs_direct = []
    for backbone in BACKBONES:
        for target_code, target in (("N", "natural"), ("A", "annotated")):
            common = {
                "backbone": backbone,
                "output_target": target,
                "component_mode": "oracle",
            }
            gain = difference(
                aggregates,
                {**common, "input_design": "full"},
                {**common, "input_design": "direct"},
                "rougeL",
            )
            if gain is not None:
                pipeline_gains.append(
                    {"backbone": backbone, "target": target_code, "rougeL_gain": gain}
                )
        for input_code, input_design in (("D", "direct"), ("F", "full")):
            common = {
                "backbone": backbone,
                "input_design": input_design,
                "component_mode": "oracle",
            }
            gain = difference(
                aggregates,
                {**common, "output_target": "annotated"},
                {**common, "output_target": "natural"},
                "role_alignment",
            )
            if gain is not None:
                annotation_gains.append(
                    {"backbone": backbone, "input": input_code, "role_alignment_gain": gain}
                )
        for target in ("natural", "annotated"):
            oracle = next(
                (
                    row
                    for row in aggregates
                    if row["backbone"] == backbone
                    and row["input_design"] == "full"
                    and row["output_target"] == target
                    and row["component_mode"] == "oracle"
                ),
                None,
            )
            predicted = next(
                (
                    row
                    for row in aggregates
                    if row["backbone"] == backbone
                    and row["input_design"] == "full"
                    and row["output_target"] == target
                    and row["component_mode"] == "predicted"
                ),
                None,
            )
            direct = next(
                (
                    row
                    for row in aggregates
                    if row["backbone"] == backbone
                    and row["input_design"] == "direct"
                    and row["output_target"] == target
                    and row["component_mode"] == "oracle"
                ),
                None,
            )
            if oracle and predicted:
                predicted_retention.append(
                    {
                        "backbone": backbone,
                        "target": target,
                        "rougeL_delta": predicted["rougeL"] - oracle["rougeL"],
                        "rougeL_retention": (
                            predicted["rougeL"] / oracle["rougeL"]
                            if oracle["rougeL"]
                            else math.nan
                        ),
                    }
                )
            if predicted and direct:
                predicted_vs_direct.append(
                    {
                        "backbone": backbone,
                        "target": target,
                        "rougeL_gain": predicted["rougeL"] - direct["rougeL"],
                    }
                )

    pipeline_values = [row["rougeL_gain"] for row in pipeline_gains]
    annotation_values = [row["role_alignment_gain"] for row in annotation_gains]
    predicted_values = [row["rougeL_gain"] for row in predicted_vs_direct]
    return {
        "warning": (
            "These are descriptive paired-cell contrasts. Use repeated seeds or paired "
            "bootstrap confidence intervals before making significance claims."
        ),
        "claim_1_decomposed_over_direct": {
            "contrast": pipeline_gains,
            "mean_rougeL_gain": average(pipeline_values),
            "supported_descriptively": bool(pipeline_values) and min(pipeline_values) > 0,
        },
        "claim_2_annotations_structure": {
            "contrast": annotation_gains,
            "mean_role_alignment_gain": average(annotation_values),
            "supported_descriptively": bool(annotation_values) and min(annotation_values) > 0,
        },
        "claim_3_not_only_size_or_instruction": {
            "evidence": pipeline_gains,
            "criterion": "Full-minus-Direct ROUGE-L is positive for every backbone/target pair.",
            "supported_descriptively": bool(pipeline_values) and min(pipeline_values) > 0,
        },
        "claim_4_predicted_components": {
            "oracle_to_predicted": predicted_retention,
            "predicted_full_vs_direct": predicted_vs_direct,
            "criterion": "Predicted Full remains above its paired Direct configuration.",
            "supported_descriptively": bool(predicted_values) and min(predicted_values) > 0,
        },
        "all_aggregate_metrics": aggregates,
    }


def main() -> None:
    args = parse_args()
    import torch

    torch.manual_seed(args.seed)
    records = read_jsonl(args.test_file)
    if args.num_samples > 0:
        records = records[: args.num_samples]
    if not records:
        raise ValueError("Test split is empty")

    runs = selected_runs(args)
    needs_predicted = any(
        experiment.uses_full_pipeline
        and args.component_mode in ("predicted", "both")
        for _, experiment in runs
    )
    predicted = {}
    if needs_predicted:
        if not args.predicted_components.is_file():
            raise FileNotFoundError(
                f"Predicted component file not found: {args.predicted_components}. "
                "Run predict_sft_components.py first or use --component-mode oracle."
            )
        predicted = {
            row["source_id"]: row for row in read_jsonl(args.predicted_components)
        }

    aggregates = []
    for backbone_key, experiment in runs:
        for mode in component_modes(experiment, args.component_mode):
            aggregates.append(
                evaluate_one(
                    args, backbone_key, experiment, mode, records, predicted
                )
            )
    summary = build_study_summary(aggregates)
    args.summary_file.parent.mkdir(parents=True, exist_ok=True)
    with args.summary_file.open("w", encoding="utf-8") as file:
        json.dump(summary, file, ensure_ascii=False, indent=2)
    print(f"Study summary saved to {args.summary_file}")


if __name__ == "__main__":
    main()
