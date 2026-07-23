Command finetune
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