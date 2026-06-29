import json
import os
import glob

def convert_to_sharegpt(input_path, output_path):
    print(f"Converting {input_path} to {output_path}...")
    with open(input_path, 'r', encoding='utf-8') as f_in, \
         open(output_path, 'w', encoding='utf-8') as f_out:
        
        for line in f_in:
            if not line.strip():
                continue
            
            data = json.loads(line)
            
            if 'messages' not in data:
                f_out.write(line)
                continue
                
            sharegpt_data = {}
            conversations = []
            
            for msg in data['messages']:
                role = msg.get('role', '')
                content = msg.get('content', '')
                
                if role == 'system':
                    sharegpt_data['system'] = content
                elif role == 'user':
                    conversations.append({
                        'from': 'human',
                        'value': content
                    })
                elif role == 'assistant':
                    conversations.append({
                        'from': 'gpt',
                        'value': content
                    })
            
            sharegpt_data['conversations'] = conversations
            
            # Keep other metadata fields
            for key, value in data.items():
                if key != 'messages':
                    sharegpt_data[key] = value
                    
            f_out.write(json.dumps(sharegpt_data, ensure_ascii=False) + '\n')

def main():
    base_dir = '/home/lumasty/Documents/VDT/VDT_Textsum/sft_v1'
    jsonl_files = glob.glob(os.path.join(base_dir, '*.jsonl'))
    
    for file_path in jsonl_files:
        if '_sharegpt' in file_path:
            continue
            
        output_path = file_path.replace('.jsonl', '_sharegpt.jsonl')
        convert_to_sharegpt(file_path, output_path)

if __name__ == '__main__':
    main()
