Generate the Vietnamese structure dataset, then create deterministic 80/10/10
train/validation/test splits:

```bash
export QWEN_API_KEY=...
python src/data/vietnamese/generate_master_dataset.py --overwrite
python src/data/vietnamese/split_master_dataset.py
```

The source file `data/vietnamese/master_data.jsonl` is never modified. Generated
annotations are written to `master_dataset.jsonl`, then split into `train.jsonl`,
`val.jsonl`, and `test.jsonl` in the same directory. Generation is resumable
unless `--overwrite` is provided.

Fine-tuning commands:

```
python src/train/finetune_classifier.py \
  --model /local/models/xlm-roberta-base \
  --no-wandb
```

```
python src/train/finetune_extractor.py \
  --config h100/lora_extractor.json \
  --model /local/models/Qwen2.5-0.5B-Instruct \
  --no-wandb
```


```
python src/train/finetune_abstractor.py \
  --model /local/models/Qwen2.5-0.5B-Instruct \
  --no-wandb
```

```
python src/train/finetune_abstractor.py \
  --config b200/full_abstractor.json \
  --model /local/models/Qwen2.5-0.5B-Instruct \
  --no-wandb
```
