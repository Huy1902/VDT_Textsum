"""
inference_pipeline.py
─────────────────────
Full local inference for the Vietnamese Classify → Extract → Abstract pipeline.

Mirrors prep_data.py but replaces every API call with local fine-tuned models:

  Stage 1 — Classifier  : XLM-RoBERTa  → style label + display name + structure tag
  Stage 2 — Extractor   : Qwen3-0.6B   → <plan>key sentences</plan>
  Stage 3 — Abstractor  : Qwen3-0.6B   → <summary>abstractive summary</summary>

Usage:
  # Single text (interactive)
  python inference_pipeline.py --text "Văn bản cần tóm tắt..."

  # Batch from JSONL file (field: "source_text")
  python inference_pipeline.py --input-file dataset/sample.jsonl --output-file out.jsonl

  # Override model paths if your layout differs
  python inference_pipeline.py --text "..." \\
      --classifier-path classifier_checkpoints/best_xlmr \\
      --extractor-path  extractor/.space/.../model.safetensors_dir \\
      --abstractor-path abstractor/.space/.../model.safetensors_dir

  # Use 4-bit quantisation to fit on a 16 GB GPU (recommended for T4)
  python inference_pipeline.py --text "..." --load-in-4bit
"""

import os
import re
import json
import argparse
from typing import Optional

import torch
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
)

# ──────────────────────────────────────────────────────────────────────────────
# Default model paths  (update if your .space IDs differ)
# ──────────────────────────────────────────────────────────────────────────────

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# extractor/ and abstractor/ are symlink directories created by the FPT CLI.
# Every file inside (model.safetensors, tokenizer.json, …) is a symlink that
# resolves to the real file stored under .space/<model-id>/<version-id>/.
# Using the top-level symlink dir is cleaner and works identically.
DEFAULT_CLASSIFIER_PATH = os.path.join(BASE_DIR, "classifier_checkpoints", "best_xlmr")
DEFAULT_EXTRACTOR_PATH  = os.path.join(BASE_DIR, "extractor")   # symlinks → .space/
DEFAULT_ABSTRACTOR_PATH = os.path.join(BASE_DIR, "abstractor")  # symlinks → .space/

# ──────────────────────────────────────────────────────────────────────────────
# Label maps  (must match finetune_classifier.py)
# ──────────────────────────────────────────────────────────────────────────────

LABEL_MAP: dict[int, str] = {
    0: "Báo chí",
    1: "Chính luận",
    2: "Khoa học",
    3: "Hành chính",
    4: "Sinh hoạt",
}

# Internal style key for structure tagging (same as prep_data.py)
_LABEL_TO_STYLE_KEY: dict[int, str] = {
    0: "báo_chí",
    1: "chính_luận",
    2: "khoa_học",
    3: "hành_chính",
    4: "mạng_xã_hội",
}

STRUCTURE_LABELS: dict[str, str] = {
    "báo_chí":     "inverted-pyramid",
    "chính_luận":  "premise-argument-conclusion",
    "khoa_học":    "problem-method-result",
    "hành_chính":  "directive-formal",
    "mạng_xã_hội": "chronological-narrative",
}

# ──────────────────────────────────────────────────────────────────────────────
# Prompt templates  (copied verbatim from prep_data.py / split_master_dataset.py)
# ──────────────────────────────────────────────────────────────────────────────

# System prompts — must exactly match split_master_dataset.py (training-time format)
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


def build_extractor_user(source_text: str, style_display: str) -> str:
    """Extractor user turn — matches split_master_dataset.py make_extractor_record()."""
    return (
        f"[Văn phong: {style_display}]\n\n"
        f"Văn bản gốc:\n{source_text}"
    )


def build_abstractor_user(
    source_text: str,
    style_display: str,
    structure: str,
    plan_block: str,
) -> str:
    """
    Abstractor user turn — matches split_master_dataset.py make_abstractor_record().
    Format: [Văn phong] + [Cấu trúc] + plan + source text.
    """
    return (
        f"[Văn phong: {style_display}]\n"
        f"[Cấu trúc: {structure}]\n\n"
        f"{plan_block}\n\n"
        f"Văn bản gốc:\n{source_text}"
    )


# ──────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ──────────────────────────────────────────────────────────────────────────────

def strip_thinking(text: str) -> str:
    """Remove Qwen3 <think>...</think> reasoning blocks, even if unclosed."""
    # First, strip all perfectly closed think blocks
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL)
    
    # Check if there is an unclosed <think> tag left
    start = text.find("<think>")
    if start != -1:
        # Search for boundaries that indicate the end of reasoning
        tag_start = text.find("<summary>", start)
        plan_start = text.find("<plan>", start)
        
        stops = [s for s in (tag_start, plan_start) if s != -1]
        
        # Also look for a structural label like `[Label]:` as a boundary
        label_match = re.search(r"\n\s*\[.*?\]\s*:", text[start:])
        if label_match:
            stops.append(start + label_match.start())
            
        if stops:
            # Strip from <think> to the first boundary
            text = text[:start] + text[min(stops):]
        else:
            # Fallback: We can't find where reasoning ends. 
            # To avoid returning an empty string, just remove the <think> literal.
            text = text.replace("<think>", "", 1)
            
    return text.strip()


def extract_tag(text: str, tag: str) -> str:
    """Pull content from <tag>...</tag>; returns stripped inner text or ''."""
    m = re.search(rf"<{tag}>(.*?)</{tag}>", text, re.DOTALL)
    return m.group(1).strip() if m else ""


# Pattern: [Label] or [Label]: at the start of a line
_LABEL_RE = re.compile(r"^\[[^\]]+\]\s*:?\s*", re.MULTILINE)


def naturalize_summary(text: str) -> str:
    """
    Strip structural annotation labels from the abstractor's output and join
    the remaining sentences into fluent natural-language prose.

    The abstractor is trained to output structured segments like:
        [Tiêu điểm]: Khang Điền hợp tác ...
        [Bối cảnh]: Coteccons là ...
        [Chi tiết]: Coteccons đảm nhận ...

    This function removes the bracketed labels and merges the remaining
    sentences into a single paragraph for end-user consumption.

    Keep the raw structured output for GRPO training / evaluation;
    only call this for final display or downstream NLP.
    """
    # Remove <summary> wrapper if present
    inner = extract_tag(text, "summary")
    if not inner:
        inner = text.strip()

    # Strip [Label]: prefixes from each line
    clean = _LABEL_RE.sub("", inner)

    # Collapse blank lines, join into a single paragraph
    sentences = [s.strip() for s in clean.split("\n") if s.strip()]
    return " ".join(sentences)


# ──────────────────────────────────────────────────────────────────────────────
# Extractor output parser
# ──────────────────────────────────────────────────────────────────────────────
# NOTE: The heuristic tag_structure() from prep_data.py is NOT used here.
# After SFT the extractor learned to output its own structure tag as the first
# line of the assistant response:
#   [Cấu trúc: inverted-pyramid]
#
#   <key sentence 1>\n<key sentence 2>…
# We parse that directly — no hand-crafted rules needed.

_STRUCT_RE = re.compile(r"\[Cấu trúc:\s*([^\]]+)\]", re.IGNORECASE)


def parse_extractor_output(raw: str) -> tuple[str, str]:
    """
    Parse the extractor's assistant output into (structure_tag, key_sentences).

    Training format (split_master_dataset.py make_extractor_record):
        assistant: "[Cấu trúc: {target_struct}]\n\n{key_sentences}"

    Returns:
        structure    — e.g. "inverted-pyramid"  (empty str if not found)
        key_sentences — the extracted sentences (everything after the tag line)
    """
    raw = raw.strip()
    m = _STRUCT_RE.search(raw)
    structure = m.group(1).strip() if m else ""

    if m:
        # Drop the [Cấu trúc: ...] line; keep everything that follows
        after = raw[m.end():].strip()
    else:
        after = raw

    return structure, after


# ──────────────────────────────────────────────────────────────────────────────
# Model loader helpers
# ──────────────────────────────────────────────────────────────────────────────

def _bnb_config() -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )


def load_classifier(path: str, device: str):
    """Load XLM-R sequence classifier.  Returns (model, tokenizer)."""
    print(f"  [Classifier] Loading from: {path}")
    tokenizer = AutoTokenizer.from_pretrained(path)
    model = AutoModelForSequenceClassification.from_pretrained(
        path, torch_dtype=torch.float16 if device == "cuda" else torch.float32
    ).to(device)
    model.eval()
    return model, tokenizer


def load_causal_lm(path: str, device: str, load_in_4bit: bool = False):
    """Load a Qwen causal LM (either full model or LoRA adapter). Returns (model, tokenizer)."""
    import os
    import json
    
    print(f"  [CausalLM]   Loading from: {path}")
    
    adapter_config_path = os.path.join(path, "adapter_config.json")
    is_adapter = os.path.exists(adapter_config_path)
    
    if is_adapter:
        with open(adapter_config_path, "r", encoding="utf-8") as f:
            adapter_config = json.load(f)
        base_model_path = adapter_config.get("base_model_name_or_path")
        if not base_model_path:
            raise ValueError(f"Could not find base_model_name_or_path in {adapter_config_path}")
            
        if not os.path.exists(base_model_path) and base_model_path.startswith("/"):
            parts = base_model_path.rstrip("/").split("/")
            if len(parts) >= 2:
                fallback_repo = f"{parts[-2]}/{parts[-1]}"
                print(f"  [CausalLM]   Base model path {base_model_path} not found. Falling back to repo: {fallback_repo}")
                base_model_path = fallback_repo
                
        print(f"  [CausalLM]   Detected adapter. Loading base model: {base_model_path}")
        model_path = base_model_path
        # Use adapter's tokenizer if saved, else base model's
        tokenizer_path = path if os.path.exists(os.path.join(path, "tokenizer_config.json")) else base_model_path
    else:
        model_path = path
        tokenizer_path = path

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, trust_remote_code=True, use_fast=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"   # for generation

    kwargs: dict = {"trust_remote_code": True}
    if load_in_4bit and device == "cuda":
        kwargs["quantization_config"] = _bnb_config()
        kwargs["device_map"]          = "auto"
    else:
        # Use 'auto' to let transformers choose bfloat16/float16 based on the model's config
        # This prevents NaN loss/probabilities caused by forced float16 downcasting.
        kwargs["torch_dtype"] = "auto" if device == "cuda" else torch.float32
        kwargs["device_map"]  = device

    model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
    
    if is_adapter:
        from peft import PeftModel
        print(f"  [CausalLM]   Merging adapter from: {path}")
        model = PeftModel.from_pretrained(model, path)
        model = model.merge_and_unload()

    model.eval()
    return model, tokenizer


# ──────────────────────────────────────────────────────────────────────────────
# Stage implementations
# ──────────────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_classifier(
    text: str,
    model,
    tokenizer,
    device: str,
    max_length: int = 256,
) -> tuple[int, str, str]:
    """
    Stage 1: Classify style.

    Returns:
        label_id   (int) — 0-4
        label_name (str) — e.g. "Báo chí"  (used as [Văn phong:] in extractor)
        style_key  (str) — e.g. "báo_chí"
    """
    enc = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
        padding=True,
    ).to(device)

    logits     = model(**enc).logits
    label_id   = int(logits.argmax(dim=-1).item())
    label_name = LABEL_MAP[label_id]
    style_key  = _LABEL_TO_STYLE_KEY[label_id]

    return label_id, label_name, style_key


@torch.no_grad()
def run_extractor(
    source_text: str,
    style_display: str,
    model,
    tokenizer,
    device: str,
    max_new_tokens: int = 512,
    temperature: float = 0.3,
) -> tuple[str, str]:
    """
    Stage 2: Extract structure tag + key sentences.

    The SFT extractor was trained to output:
        [Cấu trúc: {structure}]\n\n{key_sentences}

    Returns:
        structure     — tag parsed from model output (e.g. "inverted-pyramid")
        key_sentences — the extracted sentences block
    """
    messages = [
        {"role": "system", "content": EXTRACTOR_SYSTEM},
        {"role": "user",   "content": build_extractor_user(source_text, style_display)},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_ids = out_ids[0][inputs["input_ids"].shape[-1]:]
    raw = tokenizer.decode(new_ids, skip_special_tokens=True)
    raw = strip_thinking(raw)

    # Model output owns the structure tag — parse it directly
    structure, key_sentences = parse_extractor_output(raw)
    return structure, key_sentences


@torch.no_grad()
def run_abstractor(
    source_text: str,
    style_display: str,
    structure: str,
    plan_block: str,
    model,
    tokenizer,
    device: str,
    max_new_tokens: int = 768,
    temperature: float = 0.4,
) -> tuple[str, str]:
    """
    Stage 3: Generate abstractive summary → <plan> + <summary> blocks.

    The abstractor is trained to output both tags; we extract <summary>.
    Returns (plan_from_abstractor, summary_text).
    """
    messages = [
        {"role": "system", "content": ABSTRACTOR_SYSTEM},
        {"role": "user",   "content": build_abstractor_user(
            source_text, style_display, structure, plan_block
        )},
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(prompt, return_tensors="pt").to(model.device)

    with torch.inference_mode():
        out_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            do_sample=temperature > 0,
            pad_token_id=tokenizer.eos_token_id,
        )

    new_ids = out_ids[0][inputs["input_ids"].shape[-1]:]
    raw = tokenizer.decode(new_ids, skip_special_tokens=True)
    raw = strip_thinking(raw)

    plan    = extract_tag(raw, "plan")
    summary = extract_tag(raw, "summary")

    # Fallback: abstractor might just output <summary> directly
    if not summary:
        summary = raw.strip()

    return plan, summary


# ──────────────────────────────────────────────────────────────────────────────
# Full pipeline
# ──────────────────────────────────────────────────────────────────────────────

class SummarizationPipeline:
    """
    Three-stage local pipeline: Classify → Extract → Abstract.
    All models are loaded once and kept in memory.
    """

    def __init__(
        self,
        classifier_path: str  = DEFAULT_CLASSIFIER_PATH,
        extractor_path: str   = DEFAULT_EXTRACTOR_PATH,
        abstractor_path: str  = DEFAULT_ABSTRACTOR_PATH,
        device: Optional[str] = None,
        load_in_4bit: bool    = False,
        naturalize: bool      = False,   # strip [Label]: markers from final summary
    ):
        self.device      = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.naturalize  = naturalize
        print(f"\n{'=' * 60}")
        print(f"  Summarization Pipeline — device: {self.device}")
        print(f"{'=' * 60}")

        print("\n[1/3] Loading Classifier (XLM-RoBERTa) …")
        self.clf_model, self.clf_tok = load_classifier(classifier_path, self.device)

        print("\n[2/3] Loading Extractor (Qwen3-0.6B merged) …")
        self.ext_model, self.ext_tok = load_causal_lm(
            extractor_path, self.device, load_in_4bit
        )

        print("\n[3/3] Loading Abstractor (Qwen3-0.6B merged) …")
        self.abs_model, self.abs_tok = load_causal_lm(
            abstractor_path, self.device, load_in_4bit
        )

        print("\n✅  All models loaded.\n")

    def __call__(
        self,
        source_text: str,
        verbose: bool = True,
    ) -> dict:
        """
        Run the full pipeline on a single source text.

        Returns a dict with all intermediate and final outputs:
          {
            "source_text":    str,
            "style_label":    str,   # e.g. "Báo chí"
            "style_key":      str,   # e.g. "báo_chí"
            "structure":      str,   # e.g. "inverted-pyramid"
            "plan":           str,   # key sentences from Extractor
            "summary":        str,   # final abstractive summary
          }
        """
        if verbose:
            print("─" * 60)
            print(f"[Stage 1] Classifying style …")

        label_id, label_name, style_key = run_classifier(
            source_text, self.clf_model, self.clf_tok, self.device
        )
        style_display = label_name   # e.g. "Báo chí" → [Văn phong: Báo chí]

        if verbose:
            print(f"  → Style : {label_name} (id={label_id}, key={style_key})")
            print(f"\n[Stage 2] Extractor → structure + key sentences …")

        # Structure is determined by the fine-tuned extractor itself,
        # NOT by any heuristic — it was trained to output [Cấu trúc: ...]
        structure, plan = run_extractor(
            source_text, style_display,
            self.ext_model, self.ext_tok, self.device,
        )

        if verbose:
            print(f"  → Structure (from model): {structure or '(not found)'}")
            print(f"  → Plan:\n    {plan[:200]}{'…' if len(plan) > 200 else ''}")
            print(f"\n[Stage 3] Abstractor → summary …")

        _, summary = run_abstractor(
            source_text, style_display, structure, plan,
            self.abs_model, self.abs_tok, self.device,
        )

        # Optional: strip [Label]: markers for natural-language output
        if self.naturalize:
            summary = naturalize_summary(summary)

        if verbose:
            print(f"  → Summary:\n    {summary}")
            print("─" * 60)

        return {
            "source_text":  source_text,
            "style_label":  label_name,
            "style_key":    style_key,
            "structure":    structure,   # comes from extractor model output
            "plan":         plan,
            "summary":      summary,
        }


# ──────────────────────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser(
        description="Full local inference: Classify → Extract → Abstract"
    )
    # Input
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--text",        type=str, help="Single source text string")
    g.add_argument("--input-file",  type=str, help="JSONL with 'source_text' field")

    p.add_argument("--output-file", type=str, default=None,
                   help="Save results to JSONL (default: print to stdout)")

    # Model paths
    p.add_argument("--classifier-path", type=str, default=DEFAULT_CLASSIFIER_PATH)
    p.add_argument("--extractor-path",  type=str, default=DEFAULT_EXTRACTOR_PATH)
    p.add_argument("--abstractor-path", type=str, default=DEFAULT_ABSTRACTOR_PATH)

    # Hardware
    p.add_argument("--device",       type=str, default=None,
                   help="'cuda' or 'cpu' (default: auto-detect)")
    p.add_argument("--load-in-4bit", action="store_true",
                   help="4-bit NF4 quantisation — fits T4/16 GB GPU")
    p.add_argument("--naturalize",   action="store_true",
                   help="Strip [Label]: markers from summary for natural-language output")

    return p.parse_args()


def main():
    args = parse_args()

    pipeline = SummarizationPipeline(
        classifier_path = args.classifier_path,
        extractor_path  = args.extractor_path,
        abstractor_path = args.abstractor_path,
        device          = args.device,
        load_in_4bit    = args.load_in_4bit,
        naturalize      = args.naturalize,
    )

    # ── Collect source texts ──────────────────────────────────────────
    if args.text:
        records = [{"source_text": args.text}]
    else:
        records = []
        with open(args.input_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    obj = json.loads(line)
                    if "source_text" not in obj:
                        if "messages" in obj:
                            for msg in obj["messages"]:
                                if msg.get("role") == "user":
                                    content = msg.get("content", "")
                                    if content.startswith("Văn bản gốc:\n"):
                                        obj["source_text"] = content.replace("Văn bản gốc:\n", "", 1).strip()
                                        break
                    
                    if "source_text" not in obj:
                        print(f"  WARNING: skipping record without 'source_text' key")
                        continue
                    records.append(obj)
        print(f"Loaded {len(records)} records from {args.input_file}\n")

    # ── Run pipeline ──────────────────────────────────────────────────
    results = []
    for i, rec in enumerate(records):
        print(f"\n[{i+1}/{len(records)}] Processing …")
        result = pipeline(rec["source_text"], verbose=True)
        # carry over any extra fields from the input record
        for k, v in rec.items():
            if k not in result:
                result[k] = v
        results.append(result)

    # ── Output ────────────────────────────────────────────────────────
    if args.output_file:
        with open(args.output_file, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"\n✅  Saved {len(results)} results → {args.output_file}")
    else:
        print("\n\n" + "=" * 60)
        print("RESULTS")
        print("=" * 60)
        for i, r in enumerate(results):
            print(f"\n[{i+1}]")
            print(f"  Style    : {r['style_label']} / {r['structure']}")
            print(f"  Plan     : {r['plan'][:300]}{'…' if len(r['plan']) > 300 else ''}")
            print(f"  Summary  : {r['summary']}")


if __name__ == "__main__":
    main()
