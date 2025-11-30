"""
Simple ingestion helper for PYQs / text notes.
Place raw files (txt, md) under `data/pyqs/` and run this script to produce a JSONL of documents ready for embedding.
"""
import os
import json
from pathlib import Path

data_dir = Path('data/pyqs')
output = Path('data/processed/pyqs.jsonl')
output.parent.mkdir(parents=True, exist_ok=True)

docs = []
for p in data_dir.glob('**/*'):
    if p.is_file() and p.suffix.lower() in ('.txt', '.md'):
        text = p.read_text(encoding='utf-8')
        docs.append({
            'id': str(p.relative_to(data_dir)),
            'text': text,
            'source': str(p)
        })

with output.open('w', encoding='utf-8') as f:
    for d in docs:
        f.write(json.dumps(d, ensure_ascii=False) + '\n')

print(f'Wrote {len(docs)} docs to {output}')
