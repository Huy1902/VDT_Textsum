#!/usr/bin/env python3
"""Run the local Classifier -> Structure/Plan Extractor -> Abstractor pipeline."""

from __future__ import annotations

import argparse
import json
import os
import re
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CLASSIFIER_PATH = (
    REPO_ROOT / "checkpoints" / "classifier" / "xlm-roberta-base" / "final_adapter"
)
DEFAULT_EXTRACTOR_PATH = (
    REPO_ROOT / "checkpoints" / "extractor" / "Qwen2.5-0.5B-Instruct" / "final_adapter"
)
DEFAULT_ABSTRACTOR_PATH = (
    REPO_ROOT / "checkpoints" / "abstractor" / "Qwen2.5-0.5B-Instruct" / "final_adapter"
)

LABEL_MAP: dict[int, str] = {
    0: "Báo chí",
    1: "Khoa học",
    2: "Chính luận",
    3: "Hành chính",
}
STYLE_KEYS: dict[int, str] = {
    0: "báo_chí",
    1: "khoa_học",
    2: "chính_luận",
    3: "hành_chính",
}

EXTRACTOR_SYSTEM = (
    "Bạn là một mô hình AI chuyên trích xuất thông tin tiếng Việt. "
    "Nhiệm vụ của bạn là xác định chuỗi cấu trúc dựa trên văn phong được yêu cầu, "
    "sau đó trích xuất 2-3 câu then chốt nhất từ văn bản gốc."
)
ABSTRACTOR_SYSTEM = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Bạn phải viết bản tóm tắt trừu tượng tuân thủ nghiêm ngặt chuỗi cấu trúc được yêu cầu, "
    "sử dụng thông tin từ bản kế hoạch <plan> và văn bản gốc."
)


def build_extractor_messages(text: str, style: str) -> list[dict]:
    """Build the same structure-and-plan prompt used during extractor SFT."""
    return [
        {"role": "system", "content": EXTRACTOR_SYSTEM},
        {
            "role": "user",
            "content": f"[Văn phong: {style}]\n\nVăn bản gốc:\n{text}",
        },
    ]


def build_abstractor_messages(
    text: str,
    style: str,
    structure: str,
    plan: str,
) -> list[dict]:
    """Build the same style + structure + plan prompt used during abstractor SFT."""
    return [
        {"role": "system", "content": ABSTRACTOR_SYSTEM},
        {
            "role": "user",
            "content": (
                f"[Văn phong: {style}]\n"
                f"[Cấu trúc: {structure}]\n\n"
                f"{plan}\n\n"
                f"Văn bản gốc:\n{text}"
            ),
        },
    ]


def strip_model_wrappers(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


STRUCTURE_RE = re.compile(r"\[Cấu trúc:\s*([^\]]+)\]", re.IGNORECASE)


def parse_extractor_output(text: str) -> tuple[str, str]:
    """Parse an extractor response into its structure label and plan."""
    text = strip_model_wrappers(text)
    match = STRUCTURE_RE.search(text)
    structure = match.group(1).strip() if match else ""
    plan = text[match.end():].strip() if match else text
    tagged_plan = re.search(r"<plan>(.*?)</plan>", plan, flags=re.DOTALL)
    if tagged_plan:
        plan = tagged_plan.group(1).strip()
    return structure, plan


def parse_abstractor_output(text: str) -> str:
    """Return the <summary> body, falling back to the model's plain response."""
    text = strip_model_wrappers(text)
    match = re.search(r"<summary>(.*?)</summary>", text, flags=re.DOTALL)
    return (match.group(1) if match else text).strip()


def _require_source(source: str | Path, allow_hub: bool, name: str) -> tuple[str, bool]:
    source = str(source)
    local_path = Path(source).expanduser()
    if local_path.is_dir():
        return str(local_path), True
    if local_path.is_absolute():
        raise FileNotFoundError(f"Local {name} directory not found: {local_path}")
    if allow_hub:
        return source, False
    raise FileNotFoundError(
        f"Local {name} directory not found: {source}. "
        "Provide a local path or explicitly pass --allow-hub."
    )


def _adapter_base(adapter_path: str, explicit_base: str | None) -> str:
    if explicit_base:
        return explicit_base
    config_path = Path(adapter_path) / "adapter_config.json"
    with config_path.open(encoding="utf-8") as file:
        config = json.load(file)
    base = config.get("base_model_name_or_path")
    if not base:
        raise ValueError(
            f"No base_model_name_or_path in {config_path}; provide an explicit base model"
        )
    return str(base)


def _tokenizer_source(
    checkpoint: str,
    base: str | None,
    explicit_tokenizer: str | None,
) -> str:
    if explicit_tokenizer:
        return explicit_tokenizer
    if Path(checkpoint, "tokenizer_config.json").is_file():
        return checkpoint
    return base or checkpoint


def _dtype(device: str):
    if not device.startswith("cuda"):
        return torch.float32
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_classifier(
    checkpoint: str | Path,
    device: str,
    *,
    base_model: str | None = None,
    tokenizer_path: str | None = None,
    allow_hub: bool = False,
):
    checkpoint, checkpoint_local = _require_source(
        checkpoint, allow_hub, "classifier checkpoint"
    )
    is_adapter = checkpoint_local and Path(checkpoint, "adapter_config.json").is_file()
    base = _adapter_base(checkpoint, base_model) if is_adapter else None
    model_source, model_local = _require_source(
        base or checkpoint, allow_hub, "classifier base model"
    )
    tokenizer_source, tokenizer_local = _require_source(
        _tokenizer_source(checkpoint, base, tokenizer_path),
        allow_hub,
        "classifier tokenizer",
    )

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source, local_files_only=tokenizer_local
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        model_source,
        local_files_only=model_local,
        num_labels=len(LABEL_MAP),
        id2label=LABEL_MAP,
        label2id={label: index for index, label in LABEL_MAP.items()},
        torch_dtype=_dtype(device),
    )
    if is_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, checkpoint, local_files_only=True
        )
    model.to(device).eval()
    return model, tokenizer


def load_causal_lm(
    checkpoint: str | Path,
    device: str,
    *,
    base_model: str | None = None,
    tokenizer_path: str | None = None,
    allow_hub: bool = False,
    load_in_4bit: bool = False,
):
    checkpoint, checkpoint_local = _require_source(
        checkpoint, allow_hub, "causal-LM checkpoint"
    )
    is_adapter = checkpoint_local and Path(checkpoint, "adapter_config.json").is_file()
    base = _adapter_base(checkpoint, base_model) if is_adapter else None
    model_source, model_local = _require_source(
        base or checkpoint, allow_hub, "causal-LM base model"
    )
    tokenizer_source, tokenizer_local = _require_source(
        _tokenizer_source(checkpoint, base, tokenizer_path),
        allow_hub,
        "causal-LM tokenizer",
    )
    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_source,
        trust_remote_code=True,
        local_files_only=tokenizer_local,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"

    if load_in_4bit and not device.startswith("cuda"):
        raise ValueError("4-bit inference requires a CUDA device")
    model_kwargs = {
        "trust_remote_code": True,
        "torch_dtype": _dtype(device),
    }
    if load_in_4bit:
        model_kwargs.update(
            quantization_config=_bnb_config(),
            device_map={"": device},
        )
    model = AutoModelForCausalLM.from_pretrained(
        model_source, local_files_only=model_local, **model_kwargs
    )
    if not load_in_4bit:
        model.to(device)
    if is_adapter:
        from peft import PeftModel

        model = PeftModel.from_pretrained(
            model, checkpoint, local_files_only=True
        )
    model.eval()
    return model, tokenizer


def _model_device(model) -> torch.device:
    for parameter in model.parameters():
        if parameter.device.type != "meta":
            return parameter.device
    raise RuntimeError("Could not determine model input device")


def _generate(
    model,
    tokenizer,
    messages: list[dict],
    *,
    max_input_tokens: int,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
) -> str:
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    ).to(_model_device(model))
    generation_args = {
        "max_new_tokens": max_new_tokens,
        "do_sample": temperature > 0,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
    }
    if temperature > 0:
        generation_args.update(temperature=temperature, top_p=top_p)
    with torch.inference_mode():
        output_ids = model.generate(**inputs, **generation_args)
    new_ids = output_ids[0, inputs["input_ids"].shape[-1] :]
    return strip_model_wrappers(tokenizer.decode(new_ids, skip_special_tokens=True))


@torch.inference_mode()
def run_classifier(
    text: str,
    model,
    tokenizer,
    *,
    max_length: int = 512,
) -> tuple[int, str, str, float]:
    device = _model_device(model)
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    ).to(device)
    probabilities = model(**inputs).logits.softmax(dim=-1)[0]
    style_id = int(probabilities.argmax().item())
    if style_id not in LABEL_MAP:
        raise ValueError(f"Classifier returned invalid style ID: {style_id}")
    return (
        style_id,
        LABEL_MAP[style_id],
        STYLE_KEYS[style_id],
        float(probabilities[style_id].item()),
    )


def run_extractor(
    text: str,
    style: str,
    model,
    tokenizer,
    *,
    max_input_tokens: int = 4096,
    max_new_tokens: int = 2048,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> tuple[str, str]:
    raw = _generate(
        model,
        tokenizer,
        build_extractor_messages(text, style),
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    return parse_extractor_output(raw)


def run_abstractor(
    text: str,
    style: str,
    structure: str,
    plan: str,
    model,
    tokenizer,
    *,
    max_input_tokens: int = 4096,
    max_new_tokens: int = 512,
    temperature: float = 0.0,
    top_p: float = 0.9,
) -> str:
    summary = _generate(
        model,
        tokenizer,
        build_abstractor_messages(text, style, structure, plan),
        max_input_tokens=max_input_tokens,
        max_new_tokens=max_new_tokens,
        temperature=temperature,
        top_p=top_p,
    )
    summary = parse_abstractor_output(summary)
    if not summary:
        raise ValueError("Abstractor returned an empty summary")
    return summary


class SummarizationPipeline:
    """Load the three local models once and run them sequentially."""

    def __init__(
        self,
        classifier_path: str | Path = DEFAULT_CLASSIFIER_PATH,
        extractor_path: str | Path = DEFAULT_EXTRACTOR_PATH,
        abstractor_path: str | Path = DEFAULT_ABSTRACTOR_PATH,
        *,
        classifier_base_model: str | None = None,
        extractor_base_model: str | None = None,
        abstractor_base_model: str | None = None,
        classifier_tokenizer: str | None = None,
        extractor_tokenizer: str | None = None,
        abstractor_tokenizer: str | None = None,
        device: str | None = None,
        allow_hub: bool = False,
        load_in_4bit: bool = False,
        classifier_max_length: int = 512,
        max_input_tokens: int = 4096,
        extractor_max_new_tokens: int = 2048,
        abstractor_max_new_tokens: int = 512,
        temperature: float = 0.0,
        top_p: float = 0.9,
    ):
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.classifier_max_length = classifier_max_length
        self.max_input_tokens = max_input_tokens
        self.extractor_max_new_tokens = extractor_max_new_tokens
        self.abstractor_max_new_tokens = abstractor_max_new_tokens
        self.temperature = temperature
        self.top_p = top_p
        if not 0 <= temperature:
            raise ValueError("temperature must be non-negative")
        if not 0 < top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if not allow_hub:
            os.environ["TRANSFORMERS_OFFLINE"] = "1"
            os.environ["HF_HUB_OFFLINE"] = "1"

        print(f"Loading pipeline on {self.device}")
        self.classifier, self.classifier_tokenizer = load_classifier(
            classifier_path,
            self.device,
            base_model=classifier_base_model,
            tokenizer_path=classifier_tokenizer,
            allow_hub=allow_hub,
        )
        self.extractor, self.extractor_tokenizer = load_causal_lm(
            extractor_path,
            self.device,
            base_model=extractor_base_model,
            tokenizer_path=extractor_tokenizer,
            allow_hub=allow_hub,
            load_in_4bit=load_in_4bit,
        )
        self.abstractor, self.abstractor_tokenizer = load_causal_lm(
            abstractor_path,
            self.device,
            base_model=abstractor_base_model,
            tokenizer_path=abstractor_tokenizer,
            allow_hub=allow_hub,
            load_in_4bit=load_in_4bit,
        )

    def __call__(
        self,
        text: str,
        *,
        verbose: bool = False,
    ) -> dict:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("text must be a non-empty string")
        style_id, style, style_key, confidence = run_classifier(
            text,
            self.classifier,
            self.classifier_tokenizer,
            max_length=self.classifier_max_length,
        )
        if verbose:
            print(f"style={style} id={style_id} confidence={confidence:.4f}")

        structure, plan = run_extractor(
            text,
            style,
            self.extractor,
            self.extractor_tokenizer,
            max_input_tokens=self.max_input_tokens,
            max_new_tokens=self.extractor_max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        if verbose:
            print(f"structure={structure or '(not found)'}")
            print(f"plan={plan}")

        summary = run_abstractor(
            text,
            style,
            structure,
            plan,
            self.abstractor,
            self.abstractor_tokenizer,
            max_input_tokens=self.max_input_tokens,
            max_new_tokens=self.abstractor_max_new_tokens,
            temperature=self.temperature,
            top_p=self.top_p,
        )
        if verbose:
            print(f"summary={summary}")

        return {
            "source_text": text,
            "style_id": style_id,
            "style_label": style,
            "style_key": style_key,
            "style_confidence": confidence,
            "structure": structure,
            "plan": plan,
            "summary": summary,
            "observed_len": len(summary.split()),
        }


def read_input(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as file:
        for line_number, line in enumerate(file, 1):
            if not line.strip():
                continue
            record = json.loads(line)
            text = record.get("source_text", record.get("text"))
            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"{path}:{line_number} is missing non-empty 'source_text' or 'text'"
                )
            record["source_text"] = text
            records.append(record)
    return records


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--text")
    inputs.add_argument(
        "--input-file", type=Path, help="JSONL containing source_text (or text)"
    )
    parser.add_argument("--output-file", type=Path)

    parser.add_argument("--classifier-path", default=str(DEFAULT_CLASSIFIER_PATH))
    parser.add_argument("--extractor-path", default=str(DEFAULT_EXTRACTOR_PATH))
    parser.add_argument("--abstractor-path", default=str(DEFAULT_ABSTRACTOR_PATH))
    parser.add_argument("--classifier-base-model")
    parser.add_argument("--extractor-base-model")
    parser.add_argument("--abstractor-base-model")
    parser.add_argument("--classifier-tokenizer")
    parser.add_argument("--extractor-tokenizer")
    parser.add_argument("--abstractor-tokenizer")
    parser.add_argument("--allow-hub", action="store_true")

    parser.add_argument("--device", help="cpu, cuda, or cuda:N")
    parser.add_argument("--load-in-4bit", action="store_true")
    parser.add_argument("--classifier-max-length", type=int, default=512)
    parser.add_argument("--max-input-tokens", type=int, default=4096)
    parser.add_argument("--extractor-max-new-tokens", type=int, default=2048)
    parser.add_argument("--abstractor-max-new-tokens", type=int, default=512)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    pipeline = SummarizationPipeline(
        classifier_path=args.classifier_path,
        extractor_path=args.extractor_path,
        abstractor_path=args.abstractor_path,
        classifier_base_model=args.classifier_base_model,
        extractor_base_model=args.extractor_base_model,
        abstractor_base_model=args.abstractor_base_model,
        classifier_tokenizer=args.classifier_tokenizer,
        extractor_tokenizer=args.extractor_tokenizer,
        abstractor_tokenizer=args.abstractor_tokenizer,
        device=args.device,
        allow_hub=args.allow_hub,
        load_in_4bit=args.load_in_4bit,
        classifier_max_length=args.classifier_max_length,
        max_input_tokens=args.max_input_tokens,
        extractor_max_new_tokens=args.extractor_max_new_tokens,
        abstractor_max_new_tokens=args.abstractor_max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )
    input_records = (
        [{"source_text": args.text}]
        if args.text is not None
        else read_input(args.input_file)
    )

    outputs = []
    for index, record in enumerate(input_records, 1):
        if not args.quiet:
            print(f"[{index}/{len(input_records)}]")
        result = pipeline(record["source_text"], verbose=not args.quiet)
        outputs.append({**record, **result})

    if args.output_file:
        write_jsonl(args.output_file, outputs)
        print(f"Saved {len(outputs)} records to {args.output_file}")
    else:
        for output in outputs:
            print(json.dumps(output, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
