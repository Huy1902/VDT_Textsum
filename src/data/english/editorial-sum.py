import pandas as pd
import os

RAW_PATH = "../../dataset/editorial-sum/"

corpus = pd.read_csv(os.path.join(RAW_PATH, "corpus.csv"))
quality = pd.read_csv(os.path.join(RAW_PATH, "quality-groups.csv"))

print(corpus.columns.tolist())
print(corpus.info())
print(corpus.head())


print(quality.columns.tolist())
print(quality.info())
print(quality.head())