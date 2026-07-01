import json
import os
import re

INPUT_DIR = "sharegpt_data/abstractor"
OUTPUT_DIR = "sharegpt_data/abstractor_natural"

os.makedirs(OUTPUT_DIR, exist_ok=True)

# Regex to remove [Label]: or [Label] prefixes at the start of lines
_LABEL_RE = re.compile(r"^\[.*?\]:?\s*", re.MULTILINE)

def extract_tag(text: str, tag: str) -> str:
    """Extracts content inside <tag>...</tag>."""
    pattern = rf"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    return match.group(1).strip() if match else text.strip()

def naturalize_summary(text: str) -> str:
    """Strips <summary> tags and [Label]: prefixes to get raw natural text."""
    # 1. Remove <summary> wrapper
    inner = extract_tag(text, "summary")
    
    # 2. Remove [Label]: prefixes from each line
    clean = _LABEL_RE.sub("", inner)
    
    # 3. Join with spaces if it's broken into hard newlines (optional, but helps natural flow)
    # Actually, let's keep paragraph breaks if they exist, but normally they are just single newlines.
    clean = "\n".join(line for line in clean.splitlines() if line.strip())
    return clean.strip()

# New system prompt for the Abstractor
NEW_SYSTEM_PROMPT = (
    "Bạn là một mô hình AI chuyên tóm tắt văn bản tiếng Việt. "
    "Bạn hãy viết một bản tóm tắt hoàn chỉnh, tự nhiên và trôi chảy bằng ngôn ngữ văn xuôi, "
    "dựa trên các ý chính từ bản kế hoạch <plan> và văn bản gốc."
)

def process_file(input_path: str, output_path: str):
    print(f"Processing {input_path} -> {output_path}")
    count = 0
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        
        for line in fin:
            if not line.strip():
                continue
            record = json.loads(line)
            
            # Update conversations
            for msg in record["conversations"]:
                if msg["from"] == "system":
                    # Update system prompt to not ask for strict structural tags
                    msg["value"] = NEW_SYSTEM_PROMPT
                elif msg["from"] == "gpt":
                    # Naturalize the output
                    msg["value"] = naturalize_summary(msg["value"])
            
            fout.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            
    print(f"  -> Converted {count} records.\n")

def main():
    splits = ["train.jsonl", "val.jsonl"]
    for split in splits:
        in_file = os.path.join(INPUT_DIR, split)
        out_file = os.path.join(OUTPUT_DIR, split)
        if os.path.exists(in_file):
            process_file(in_file, out_file)
        else:
            print(f"Skipping {in_file} (not found)")

if __name__ == "__main__":
    main()
