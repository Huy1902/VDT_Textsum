from datasets import load_dataset

ds = load_dataset("Hellisotherpeople/DebateSum")

split = ds['train'].train_test_split(test_size=0.4, seed=42)
train = split['train']

split = split['test'].train_test_split(test_size=0.5, seed=42)
val = split['train']
test = split['test']

train.to_json("../../dataset/debate/train.jsonl")
val.to_json("../../dataset/debate/val.jsonl")
test.to_json("../../dataset/debate/test.jsonl")