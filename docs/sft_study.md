# SFT study: 2×2×4 matrix

The study scripts build every prompt directly from the canonical
`data/vietnamese/splits/{train,val,test}.jsonl` files. This guarantees that all
16 configurations use the same examples and references.

## Matrix

| ID | Input | Target |
|---|---|---|
| D-N | source + oracle style | natural summary |
| D-A | source + oracle style | role-annotated summary |
| F-N | source + oracle style + oracle structure + oracle evidence | natural summary |
| F-A | source + oracle style + oracle structure + oracle evidence | role-annotated summary |

The backbone keys map to these Hugging Face repositories:

| Study backbone | Repository |
|---|---|
| Qwen3-0.6B-Base | `Qwen/Qwen3-0.6B-Base` |
| Qwen3-0.6B-Instruct | `Qwen/Qwen3-0.6B` |
| Qwen3-4B-Base | `Qwen/Qwen3-4B-Base` |
| Qwen3-4B-Instruct | `Qwen/Qwen3-4B` |

Qwen3's official instruction-tuned repository names omit the `-Instruct`
suffix; the study keys retain it to make the Base/Instruct factor explicit.

## 1. Verify the run matrix

```bash
python src/train/train_sft_study.py --list
```

## 2. Train

Run all 16 configurations sequentially from the Hub:

```bash
python src/train/train_sft_study.py \
  --backbone all \
  --experiment all \
  --allow-hub \
  --no-wandb
```

For offline/local training, put the four model directories under one root. Each
folder must have the repository basename shown above:

```bash
python src/train/train_sft_study.py \
  --model-root /local/models \
  --backbone all \
  --experiment all \
  --no-wandb
```

To schedule runs independently (recommended for a cluster), select one cell:

```bash
python src/train/train_sft_study.py \
  --backbone qwen3-4b-instruct \
  --experiment F-A \
  --model /local/models/Qwen3-4B \
  --no-wandb
```

The default is 4-bit LoRA training. Full fine-tuning requires
`--training-mode full --quantization none`. Outputs are stored under
`checkpoints/sft_study/<backbone>__<cell>/`.

## 3. Materialize predicted pipeline components

Run the trained classifier and extractor once on the canonical test split:

```bash
python src/evaluate/predict_sft_components.py \
  --classifier-path checkpoints/classifier/xlm-roberta-base/final_adapter \
  --extractor-path checkpoints/extractor/Qwen2.5-0.5B-Instruct/final_adapter \
  --load-in-4bit
```

The command is resumable. Use `--overwrite` to intentionally replace its
output at `artifacts/sft_study/predicted_components.jsonl`.

## 4. Evaluate all configurations

```bash
python src/evaluate/evaluate_sft_study.py \
  --backbone all \
  --experiment all \
  --component-mode both \
  --allow-hub \
  --load-in-4bit
```

Omit `--allow-hub` when every adapter records a valid local base-model path.

Direct configurations are evaluated once. Full configurations are evaluated
with both oracle and predicted style/structure/evidence, producing 24 result
sets from the 16 trained checkpoints.

Predictions and aggregate metrics are written below
`artifacts/sft_study/results/`. The planned contrasts and descriptive
claim checks are written to `artifacts/sft_study/study_summary.json`.

Content ROUGE is always computed after removing XML and role labels, so
annotated targets do not receive markup credit. `role_alignment` measures role
content coverage and ordering against the common annotated reference for both
Natural and Annotated outputs. For publication claims, repeat training with
multiple seeds or add paired bootstrap confidence intervals; the generated
claim flags are descriptive, not significance tests.
