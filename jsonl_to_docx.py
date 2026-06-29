import json
import argparse
try:
    from docx import Document
except ImportError:
    print("Please install python-docx: pip install python-docx")
    exit(1)

def jsonl_to_docx(input_file, output_file):
    document = Document()
    document.add_heading('JSONL Samples', 0)

    with open(input_file, 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
            except json.JSONDecodeError:
                print(f"Skipping invalid JSON on line {i+1}")
                continue

            document.add_heading(f'Sample {i + 1}', level=1)
            
            # Metadata
            style = data.get('style', 'N/A')
            domain = data.get('domain', 'N/A')
            similarity = data.get('similarity', 'N/A')
            
            if style != 'N/A' or domain != 'N/A':
                p_meta = document.add_paragraph()
                p_meta.add_run('Style: ').bold = True
                p_meta.add_run(f'{style} | ')
                p_meta.add_run('Domain: ').bold = True
                p_meta.add_run(f'{domain} | ')
                p_meta.add_run('Similarity: ').bold = True
                p_meta.add_run(f'{similarity}')
            
            # Messages
            messages = data.get('messages', [])
            for msg in messages:
                role = msg.get('role', 'unknown')
                content = msg.get('content', '')
                
                document.add_heading(role.capitalize(), level=2)
                document.add_paragraph(content)
                
            document.add_page_break()

    document.save(output_file)
    print(f"Successfully converted {input_file} to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert JSONL to DOCX for easier reading.")
    parser.add_argument("input_file", help="Path to the input JSONL file")
    parser.add_argument("output_file", help="Path to the output DOCX file")
    
    args = parser.parse_args()
    jsonl_to_docx(args.input_file, args.output_file)
