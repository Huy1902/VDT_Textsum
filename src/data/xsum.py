from datasets import load_dataset

dataset = load_dataset("EdinburghNLP/xsum")

train_data = dataset["train"]
val_data = dataset["validation"]
test_data = dataset["test"]


train_data.to_json(".../dataset/xsum/train.json")
val_data.to_json(".../dataset/xsum/val.json")
test_data.to_json(".../dataset/xsum/test.json")