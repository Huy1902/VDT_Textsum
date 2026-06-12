"""
Inference with a trained QLoRA adapter
======================================
Loads the base model + LoRA adapter and runs summarization.

Usage:
  python inference_qlora.py --adapter_path ./checkpoints/qwen3-sft-qlora/final_adapter
  python inference_qlora.py --adapter_path ./checkpoints/qwen3-sft-qlora/final_adapter --input_file data_splits/test.jsonl --num_samples 5
"""

import argparse
import json
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel


SYSTEM_PROMPT = (
    "Bạn là một trợ lý AI chuyên tóm tắt văn bản tiếng Việt. "
    "Hãy đọc văn bản nguồn và viết một bản tóm tắt ngắn gọn, chính xác và trung thực."
)


def load_model(base_model: str, adapter_path: str, use_4bit: bool = True):
    """Load quantized base model and merge LoRA adapter."""
    bnb_config = None
    if use_4bit:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            # Use float32 to prevent T4 CUBLAS_STATUS_EXECUTION_FAILED during inference
            bnb_4bit_compute_dtype=torch.float32,
            bnb_4bit_use_double_quant=True,
        )

    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)

    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )
    model = PeftModel.from_pretrained(model, adapter_path)
    model.eval()

    return model, tokenizer


def summarize(model, tokenizer, source_text: str, max_new_tokens: int = 512):
    """Generate a summary for a single source text."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": source_text},
    ]
    inputs = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,       # greedy for reproducibility
            temperature=1.0,
            top_p=1.0,
            repetition_penalty=1.1,
        )

    # Decode only the generated portion
    generated_ids = outputs[0][inputs["input_ids"].shape[-1]:]
    return tokenizer.decode(generated_ids, skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_model", type=str, default="Qwen/Qwen3-0.6B")
    parser.add_argument("--adapter_path", type=str, required=True)
    parser.add_argument("--input_file", type=str, default=None,
                        help="JSONL file with source_text / target_text. If not set, uses interactive mode.")
    parser.add_argument("--num_samples", type=int, default=3)
    parser.add_argument("--max_new_tokens", type=int, default=512)
    args = parser.parse_args()

    print(f"Loading model: {args.base_model} + adapter: {args.adapter_path}")
    model, tokenizer = load_model(args.base_model, args.adapter_path)
    print("Model loaded!\n")

    if args.input_file:
        # Batch inference from file
        with open(args.input_file, "r", encoding="utf-8") as f:
            lines = [json.loads(line) for line in f if line.strip()]

        for i, sample in enumerate(lines[:args.num_samples]):
            source = sample["source_text"]
            reference = sample.get("target_text", "N/A")

            print(f"{'='*60}")
            print(f"Sample {i+1}")
            print(f"{'='*60}")
            print(f"Source (first 300 chars): {source[:300]}...")
            print(f"\nReference: {reference[:300]}")

            prediction = summarize(model, tokenizer, source, args.max_new_tokens)
            print(f"\nPrediction: {prediction}")
            print()
    else:
        # Interactive mode
        print("Interactive mode — type your text (or 'quit' to exit):\n")
        while True:
            text = input(">>> ").strip()
            if text.lower() in ("quit", "exit", "q"):
                break
            if not text:
                continue
            result = summarize(model, tokenizer, text, args.max_new_tokens)
            print(f"\n📝 Summary: {result}\n")


if __name__ == "__main__":
    main()
