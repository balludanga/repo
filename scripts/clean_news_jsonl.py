#!/usr/bin/env python3
"""Clean `data/processed/news.jsonl` by removing leading header artifacts like
"Source:" or "Web source:" and other repeated-title patterns. Writes a
cleaned file and replaces the original after creating a backup.
"""
import json
import re
from pathlib import Path

in_path = Path('data/processed/news.jsonl')
if not in_path.exists():
    print('No processed JSONL found at', in_path)
    raise SystemExit(1)

bak = in_path.with_suffix('.jsonl.bak')
print('Backing up', in_path, '->', bak)
if not bak.exists():
    in_path.replace(bak)
    # Move back the backup to original location for processing
    bak.replace(in_path)

out_path = in_path.with_name(in_path.stem + '.cleaned.jsonl')
count = 0
fixed = 0
with in_path.open('r', encoding='utf-8') as inf, out_path.open('w', encoding='utf-8') as outf:
    for line in inf:
        line=line.rstrip('\n')
        if not line:
            continue
        try:
            obj = json.loads(line)
        except Exception:
            continue
        txt = obj.get('text') or obj.get('content') or ''
        orig = txt
        # Remove leading 'Source:' or 'Web source:' lines (case-insensitive) and BOMs
        txt = re.sub(r'(?im)^[\s\ufeff]*source\s*[:\-]?[^\n]*\n+', '', txt)
        txt = re.sub(r'(?im)^[\s\ufeff]*web[- ]?source\s*[:\-]?[^\n]*\n+', '', txt)
        # Remove identical repeated title lines (Title\nTitle\n -> Title\n)
        txt = re.sub(r'(?m)^(?P<h>[^\n]{3,200})\n(?P=h)\n+', r'\g<h>\n', txt)
        # Remove short all-caps header followed by blank line
        txt = re.sub(r'(?m)^[A-Z0-9 \-\'"_]{2,120}\n\n+', '', txt)
        # Strip leading blank lines/BOM
        txt = re.sub(r'^[\s\ufeff\n]+', '', txt)
        if txt != orig:
            fixed += 1
            obj['text'] = txt
        outf.write(json.dumps(obj, ensure_ascii=False) + '\n')
        count += 1

print(f'Processed {count} documents, cleaned {fixed} documents.')
# Replace original with cleaned file (backup already exists)
in_path.unlink()
out_path.rename(in_path)
print('Replaced original JSONL with cleaned version.')
