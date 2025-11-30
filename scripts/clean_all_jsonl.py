#!/usr/bin/env python3
"""Clean all JSONL files under data/processed by stripping leading header
artifacts like 'Source:' and 'Web source:' and similar repeated headers.
"""
import json
import re
from pathlib import Path

proc_dir = Path('data/processed')
if not proc_dir.exists():
    print('No data/processed directory found')
    raise SystemExit(1)

total_files = 0
total_docs = 0
total_fixed = 0
for p in proc_dir.glob('*.jsonl'):
    total_files += 1
    bak = p.with_suffix('.jsonl.bak')
    if not bak.exists():
        p.replace(bak)
        bak.replace(p)
    out_path = p.with_name(p.stem + '.cleaned.jsonl')
    count = 0
    fixed = 0
    with p.open('r', encoding='utf-8') as inf, out_path.open('w', encoding='utf-8') as outf:
        for line in inf:
            line = line.rstrip('\n')
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            txt = obj.get('text') or obj.get('content') or ''
            orig = txt
            txt = re.sub(r'(?im)^[\s\ufeff]*source\s*[:\-]?[^\n]*\n+', '', txt)
            txt = re.sub(r'(?im)^[\s\ufeff]*web[- ]?source\s*[:\-]?[^\n]*\n+', '', txt)
            txt = re.sub(r'(?m)^(?P<h>[^\n]{3,200})\n(?P=h)\n+', r'\g<h>\n', txt)
            txt = re.sub(r'(?m)^[A-Z0-9 \-\'"_]{2,120}\n\n+', '', txt)
            txt = re.sub(r'^[\s\ufeff\n]+', '', txt)
            if txt != orig:
                fixed += 1
                obj['text'] = txt
            outf.write(json.dumps(obj, ensure_ascii=False) + '\n')
            count += 1
    # replace
    p.unlink()
    out_path.rename(p)
    print(f'Cleaned {p}: processed={count} fixed={fixed}')
    total_docs += count
    total_fixed += fixed

print(f'Done. Files={total_files} Documents={total_docs} Fixed={total_fixed}')
