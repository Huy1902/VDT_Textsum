import json
import os
import re

INPUT_FILE = "master_data/abstractor_dataset/val.jsonl"
OUTPUT_FILE = "sft_style_data/sft_test_natural.jsonl"

def naturalize(text: str) -> str:
    # Remove <summary> wrappers if present
    inner = re.search(r"<summary>(.*?)</summary>", text, re.DOTALL)
    if inner:
        text = inner.group(1).strip()
    
    # Strip [Label]: prefixes from each line
    clean = re.sub(r"^\[[^\]]+\]\s*:?\s*", "", text, flags=re.MULTILINE)
    
    # Collapse blank lines, join into a single paragraph
    sentences = [s.strip() for s in clean.split("\n") if s.strip()]
    return " ".join(sentences)

def main():
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    records_out = []
    
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line: continue
            rec = json.loads(line)
            
            user = next((m["content"] for m in rec["messages"] if m["role"] == "user"), "")
            asst = next((m["content"] for m in rec["messages"] if m["role"] == "assistant"), "")
            
            src_match = re.search(r"Văn bản gốc:\n(.*)", user, re.DOTALL)
            source_text = src_match.group(1).strip() if src_match else user
            
            plan_match = re.search(r"<plan>(.*?)</plan>", user, re.DOTALL)
            gt_plan = plan_match.group(1).strip() if plan_match else ""
            
            # Naturalize the summary
            natural_summary = naturalize(asst)
            
            style_key = rec.get("style_key", "")
            style_display = style_key.replace("_", " ") if style_key else ""
            
            new_rec = {
                "messages": [
                    {
                        "role": "system",
                        "content": "Bạn là trợ lý tóm tắt văn bản tiếng Việt. Hãy tóm tắt văn bản sau."
                    },
                    {
                        "role": "user",
                        "content": f"Văn bản gốc:\n{source_text}"
                    },
                    {
                        "role": "assistant",
                        "content": f"<plan>\n{gt_plan}\n</plan>\n<summary>\n{natural_summary}\n</summary>"
                    }
                ],
                "style": style_display,
                "style_key": style_key,
                "domain": rec.get("domain", ""),
                "similarity": rec.get("similarity", 0.0)
            }
            records_out.append(new_rec)
            
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for r in records_out:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            
    print(f"Generated {len(records_out)} records in {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
