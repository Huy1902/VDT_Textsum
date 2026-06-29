import os
import json

INPUT_DIR = "sft_v1"
OUTPUT_DIR = "sft_v1_no_style"

os.makedirs(OUTPUT_DIR, exist_ok=True)

def process_file(filename):
    input_path = os.path.join(INPUT_DIR, filename)
    output_path = os.path.join(OUTPUT_DIR, filename)
    
    with open(input_path, "r", encoding="utf-8") as fin, \
         open(output_path, "w", encoding="utf-8") as fout:
        
        for line in fin:
            if not line.strip():
                continue
            
            data = json.loads(line)
            
            # Check for standard TRL messages format
            if "messages" in data:
                for msg in data["messages"]:
                    if msg.get("role") == "system":
                        msg["content"] = "Bạn là trợ lý tóm tắt văn bản tiếng Việt. Hãy tóm tắt văn bản sau."
            
            # Check for ShareGPT format
            if "system" in data:
                data["system"] = "Bạn là trợ lý tóm tắt văn bản tiếng Việt. Hãy tóm tắt văn bản sau."
                
            fout.write(json.dumps(data, ensure_ascii=False) + "\n")
            
    print(f"Processed {filename}")

if __name__ == "__main__":
    for filename in os.listdir(INPUT_DIR):
        if filename.endswith(".jsonl"):
            process_file(filename)
    print("Done converting dataset.")
