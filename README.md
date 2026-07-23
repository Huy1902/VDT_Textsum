Generate the Vietnamese structure dataset, then create deterministic 80/10/10
train/validation/test splits:

```bash
export FPT_KEY=...
python src/data/vietnamese/generate_master_dataset.py --overwrite
python src/data/vietnamese/split_master_dataset.py
```

The source file `data/vietnamese/master_data.jsonl` is never modified. Generated
annotations are written to `master_dataset.jsonl`. The splitter produces:

```text
data/vietnamese/
├── splits/{train,val,test}.jsonl
├── classifier/{train,val}.jsonl
├── extractor/{train,val}.jsonl
├── abstractor_annotated/{train,val}.jsonl
└── abstractor_natural/{train,val}.jsonl
```

Natural summaries use an existing human/teacher reference when present and
otherwise remove the teacher annotation tags and labels. Each canonical split
records the selected summary and its source. Generation is resumable unless
`--overwrite` is provided.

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

The abstractor defaults to `abstractor_annotated`. To train the natural model:

```bash
python src/train/finetune_abstractor.py \
  --train-path data/vietnamese/abstractor_natural/train.jsonl \
  --val-path data/vietnamese/abstractor_natural/val.jsonl \
  --output-dir checkpoints/abstractor_natural \
  --model /local/models/Qwen2.5-0.5B-Instruct \
  --no-wandb
```

```
python src/train/finetune_abstractor.py \
  --config b200/full_abstractor.json \
  --model /local/models/Qwen2.5-0.5B-Instruct \
  --no-wandb
```
