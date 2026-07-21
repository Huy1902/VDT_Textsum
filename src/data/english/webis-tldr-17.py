from datasets import load_dataset
dataset = load_dataset("CarperAI/openai_summarize_tldr")

train = dataset['train'] 
val = dataset['valid']

split = train.train_test_split(test_size = 0.1, seed=42)
train = split['train']
test = split['test']
total = len(train) + len(val) + len(test)
print(len(train) / total)
print(len(val) / total)
print(len(test) / total)

train.to_json("../../dataset/reddit/train.jsonl")
val.to_json("../../dataset/reddit/val.jsonl")
test.to_json("../../dataset/reddit/test.jsonl")