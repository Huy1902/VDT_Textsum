# V2 Style Classification Dataset

Dataset for 3-class Vietnamese text style classification:
- **báo_chí** (News)
- **hành_chính** (Administrative/Legal)
- **chính_luận** (Political/Commentary)

## Dataset Statistics
- **Total records**: 299
- **Class distribution**:
  - **chính_luận**: 99 samples
  - **hành_chính**: 100 samples
  - **báo_chí**: 100 samples
- **Crawl Date**: 2026-06-18

## Schema Description
Each line in `data_v2.jsonl` is a JSON object with the following fields:
- `text` (str): Raw cleaned text content.
- `label` (str): Style category (`báo_chí`, `hành_chính`, `chính_luận`).
- `source` (str): Origin of the sample (e.g., `vietnews`, `legal_100_summarization`, `nhandan.vn/xa-luan`).
- `date` (str): Publication date in DD/MM/YYYY format (empty string if unavailable).
- `length` (int): Text length in characters.
