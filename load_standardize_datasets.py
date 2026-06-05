import os
import json
import pandas as pd
import glob
import random

def desegment_text(text: str) -> str:
    """Replaces underscores with spaces to de-segment Vietnamese text."""
    if not isinstance(text, str):
        return text
    return text.replace('_', ' ')

def load_vietnews(data_dir: str) -> pd.DataFrame:
    """
    Loads Vietnews from .txt.seg files.
    The format typically contains the title on line 1, abstract (summary) on line 3, 
    and the main article body from line 5 onwards.
    """
    data = []
    file_pattern = os.path.join(data_dir, "*.txt.seg")
    
    for filepath in glob.glob(file_pattern):
        with open(filepath, 'r', encoding='utf-8') as f:
            lines = f.read().splitlines()
            
            # Ensure file has enough lines to extract summary and body
            if len(lines) >= 3:
                # Typically line index 2 is the summary
                summary = lines[2]
                # Body typically starts at line index 4
                source = " ".join(lines[4:])
                
                # Desegment text
                desegmented_source = desegment_text(source)
                desegmented_summary = desegment_text(summary)
                
                # Check for empty body to maintain clean data
                if desegmented_source.strip() and desegmented_summary.strip():
                    data.append({
                        "source_text": desegmented_source,
                        "target_text": desegmented_summary
                    })
                
    df_vietnews = pd.DataFrame(data)
    return df_vietnews

def load_wikilingua(filepath: str) -> pd.DataFrame:
    """
    Loads WikiLingua from a JSON lines (.json) file.
    The file contains 'src' and 'tgt' fields as lists of sentences.
    """
    data = []
    
    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            try:
                record = json.loads(line)
                
                # WikiLingua stores sentences in lists; we join them with spaces
                source = " ".join(record.get("src", []))
                target = " ".join(record.get("tgt", []))
                
                if source.strip() and target.strip():
                    data.append({
                        "source_text": source,
                        "target_text": target
                    })
            except json.JSONDecodeError:
                continue
                
    df_wikilingua = pd.DataFrame(data)
    return df_wikilingua

def save_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    output_dir: str = "data_splits"
):
    """Saves pre-split train, val, and test dataframes as JSONL files."""
    os.makedirs(output_dir, exist_ok=True)

    print(f"Train size: {len(train_df)}")
    print(f"Val size:   {len(val_df)}")
    print(f"Test size:  {len(test_df)}")

    train_df.to_json(os.path.join(output_dir, "train.jsonl"), orient="records", lines=True, force_ascii=False)
    val_df.to_json(os.path.join(output_dir, "val.jsonl"),   orient="records", lines=True, force_ascii=False)
    test_df.to_json(os.path.join(output_dir, "test.jsonl"), orient="records", lines=True, force_ascii=False)
    print(f"Splits saved to '{output_dir}/'")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Load and standardize Vietnamese summarization datasets")
    parser.add_argument("--vietnews_dir", type=str, default="vietnews-master/data",
                        help="Root dir of Vietnews (contains train_tokenized/, val_tokenized/, test_tokenized/)")
    parser.add_argument("--wikilingua_dir", type=str, default="wikilingua",
                        help="Root dir of WikiLingua (contains train.json, val.json, test.json)")
    parser.add_argument("--output_dir", type=str, default="data_splits",
                        help="Where to save train.jsonl, val.jsonl, test.jsonl")
    args = parser.parse_args()

    # --- Build paths for each split ---
    vietnews_dirs = {
        "train": os.path.join(args.vietnews_dir, "train_tokenized"),
        "val":   os.path.join(args.vietnews_dir, "val_tokenized"),
        "test":  os.path.join(args.vietnews_dir, "test_tokenized"),
    }
    wikilingua_paths = {
        "train": os.path.join(args.wikilingua_dir, "train.json"),
        "val":   os.path.join(args.wikilingua_dir, "val.json"),
        "test":  os.path.join(args.wikilingua_dir, "test.json"),
    }

    combined_splits = {}
    for split in ["train", "val", "test"]:
        print(f"\n{'='*50}")
        print(f"Loading split: {split.upper()}")
        print(f"{'='*50}")

        df_vietnews = load_vietnews(vietnews_dirs[split])
        df_wikilingua = load_wikilingua(wikilingua_paths[split])

        print(f"  Vietnews  {split}: {df_vietnews.shape}")
        print(f"  WikiLingua {split}: {df_wikilingua.shape}")

        # Add domain control tokens
        df_vietnews["source_text"]  = "[TÓM TẮT TIN TỨC] "   + df_vietnews["source_text"]
        df_wikilingua["source_text"] = "[TÓM TẮT HƯỚNG DẪN] " + df_wikilingua["source_text"]

        combined_splits[split] = pd.concat(
            [df_vietnews, df_wikilingua], ignore_index=True
        ).sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle
        print(f"  Combined {split}: {combined_splits[split].shape}")

    print("\nSaving splits...")
    save_splits(
        train_df=combined_splits["train"],
        val_df=combined_splits["val"],
        test_df=combined_splits["test"],
        output_dir=args.output_dir,
    )



