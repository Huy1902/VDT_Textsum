from datasets import load_dataset

ds = load_dataset("FiscalNote/billsum")

train = ds['train']
test = ds['test']

split_ds = train.train_test_split(test_size=0.2, seed=42)
train = split_ds['train']
val = split_ds['test']

train.to_json("../../dataset/billsum/train.jsonl")
val.to_json("../../dataset/billsum/val.jsonl")
test.to_json("../../dataset/billsum/test.jsonl")