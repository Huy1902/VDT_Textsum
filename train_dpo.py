import os
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments
)
from peft import LoraConfig, prepare_model_for_kbit_training, get_peft_model
from trl import DPOTrainer, DPOConfig

def format_dataset(example):
    # DPO requires 'prompt', 'chosen', 'rejected'
    # For Qwen models, we should apply ChatML or the tokenizer's chat template.
    prompt_messages = [
        {"role": "system", "content": "Bạn là trợ lý tóm tắt văn bản tiếng Việt."},
        {"role": "user", "content": example["prompt"]}
    ]
    # We leave the assistant generation part out so DPOTrainer can append chosen/rejected
    # DPOTrainer typically expects prompt, chosen, rejected as strings.
    # TRL automatically handles the chat templates if we pass the messages, but to be safe and compatible
    # with older TRL, we format it manually into strings.
    
    # Normally, if tokenizer.chat_template is used:
    # prompt = tokenizer.apply_chat_template(prompt_messages, tokenize=False, add_generation_prompt=True)
    # chosen = example["chosen"] + tokenizer.eos_token
    # rejected = example["rejected"] + tokenizer.eos_token
    # However, DPOTrainer can handle a standard format if prompt/chosen/rejected are columns.
    return example

import argparse
from peft import PeftModel

def main():
    parser = argparse.ArgumentParser(description="DPO Training for Text Summarization")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-0.6B-base", help="Base model ID")
    parser.add_argument("--sft_adapter_path", type=str, default=None, help="Path to SFT adapter (optional)")
    parser.add_argument("--dataset_dir", type=str, default="dpo_data", help="Directory containing DPO dataset")
    parser.add_argument("--output_dir", type=str, default="qwen-dpo-summary", help="Output directory")
    parser.add_argument("--dry_run", action="store_true", help="Run a quick test on CPU or laptop")
    args = parser.parse_args()

    # 1. Load Dataset
    print("Loading dataset...")
    dataset = load_dataset(
        "json",
        data_files={
            "train": os.path.join(args.dataset_dir, "train_dpo.jsonl"),
            "test": os.path.join(args.dataset_dir, "val_dpo.jsonl")
        }
    )

    # 2. Setup Tokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def preprocess_dpo(example):
        messages = [
            {"role": "system", "content": "Bạn là trợ lý tóm tắt văn bản tiếng Việt."},
            {"role": "user", "content": example["prompt"]}
        ]
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return {
            "prompt": prompt,
            "chosen": example["chosen"] + tokenizer.eos_token,
            "rejected": example["rejected"] + tokenizer.eos_token
        }

    dataset = dataset.map(preprocess_dpo)

    # 3. Setup QLoRA
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    print("Loading model in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        quantization_config=bnb_config,
        device_map="auto",
        torch_dtype=torch.bfloat16,
    )
    
    model = prepare_model_for_kbit_training(model)
    model.config.use_cache = False

    # 4. LoRA / PEFT Configuration
    peft_config = None
    if args.sft_adapter_path:
        print(f"Loading SFT adapter from {args.sft_adapter_path}...")
        model = PeftModel.from_pretrained(model, args.sft_adapter_path, is_trainable=True)
        # We pass peft_config=None to DPOTrainer because the model is already a PEFT model
    else:
        print("No SFT adapter provided. Creating a new LoRA adapter...")
        peft_config = LoraConfig(
            r=16,
            lora_alpha=32,
            lora_dropout=0.05,
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        )

    # 5. DPO Config
    has_gpu = torch.cuda.is_available()
    training_args = DPOConfig(
        output_dir=args.output_dir,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=16,
        learning_rate=5e-5,
        lr_scheduler_type="cosine",
        warmup_steps=100 if not args.dry_run else 1,
        num_train_epochs=1,
        max_steps=2 if args.dry_run else -1,
        eval_strategy="steps",
        eval_steps=50 if not args.dry_run else 1,
        save_strategy="steps",
        save_steps=50 if not args.dry_run else 1,
        logging_steps=10 if not args.dry_run else 1,
        bf16=has_gpu, # Disable bf16 if CPU
        use_cpu=not has_gpu,
        gradient_checkpointing=True,
        remove_unused_columns=False,
        ddp_find_unused_parameters=False,
        beta=0.1,
        max_length=1024,
    )

    # 6. Initialize DPOTrainer
    print("Initializing DPOTrainer...")
    trainer = DPOTrainer(
        model=model,
        ref_model=None, # TRL uses adapter-disabled model as reference if PeftModel is passed
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["test"],
        processing_class=tokenizer,
        peft_config=peft_config,
    )

    # 7. Train
    print("Starting DPO training...")
    trainer.train()

    # 8. Save final model
    trainer.save_model(args.output_dir)
    print("Training complete! Model saved to", args.output_dir)

if __name__ == "__main__":
    main()
