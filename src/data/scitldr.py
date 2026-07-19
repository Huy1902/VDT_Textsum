from datasets import load_dataset

ds = load_dataset(
    "parquet", 
    data_files={
        "train": "hf://datasets/allenai/scitldr@refs/convert/parquet/Abstract/train/*.parquet",
        "validation": "hf://datasets/allenai/scitldr@refs/convert/parquet/Abstract/validation/*.parquet",
        "test": "hf://datasets/allenai/scitldr@refs/convert/parquet/Abstract/test/*.parquet"
    }
)
print(ds)
train = ds['train']
val = ds['validation']
test = ds['test']

train.to_json("../../dataset/scitldr/train.jsonl")
val.to_json("../../dataset/scitldr/val.jsonl")
test.to_json("../../dataset/scitldr/test.jsonl")