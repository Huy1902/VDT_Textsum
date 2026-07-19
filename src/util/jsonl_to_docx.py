import json
import argparse
import json
try:
    from docx import Document
except ImportError:
    print("Please install python-docx: pip install python-docx")
    exit(1)

def jsonl_to_docx(input_file, output_file, sample):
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
            style = data.get('origin_style', data.get('style', 'N/A'))
            domain = data.get('domain', 'N/A')
            target_structure = data.get('target_structure', 'N/A')
            similarity = data.get('similarity', 'N/A')
            
            p_meta = document.add_paragraph()
            p_meta.add_run('Style: ').bold = True
            p_meta.add_run(f'{style} | ')
            p_meta.add_run('Domain: ').bold = True
            p_meta.add_run(f'{domain} | ')
            p_meta.add_run('Structure: ').bold = True
            p_meta.add_run(f'{target_structure} | ')
            if isinstance(similarity, float):
                p_meta.add_run('Similarity: ').bold = True
                p_meta.add_run(f'{similarity:.4f}')
            else:
                p_meta.add_run('Similarity: ').bold = True
                p_meta.add_run(f'{similarity}')
            
            # Content
            # print(json.dumps(data, indent=4))
            for key, value in data.items():
                document.add_heading(key, level=2)
                document.add_paragraph(value)
            # source_text = data.get('source_text', '')
            # key_sentences = data.get('key_sentences', '')
            # abstractive_summary = data.get('abstractive_output', '')
            
            # if source_text:
            #     document.add_heading('Source Text', level=2)
            #     document.add_paragraph(source_text)
                
            # if key_sentences:
            #     document.add_heading('Key Sentences (Extraction)', level=2)
            #     document.add_paragraph(key_sentences)
                
            # if abstractive_summary:
            #     document.add_heading('Abstractive Summary', level=2)
            #     document.add_paragraph(abstractive_summary)
                
            document.add_page_break()

            if(i >= sample): 
                break

    document.save(output_file)
    print(f"Successfully converted {input_file} to {output_file}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert JSONL to DOCX for easier reading.")
    parser.add_argument("input_file", help="Path to the input JSONL file")
    parser.add_argument("output_file", help="Path to the output DOCX file")
    parser.add_argument("--max-sample", type=int, help="Max sample convert to DOCX")
    
    args = parser.parse_args()
    jsonl_to_docx(args.input_file, args.output_file, args.max_sample)
