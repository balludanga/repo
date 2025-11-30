#!/usr/bin/env python3
"""Sanitize data/processed/news.jsonl by removing caption/header-like
lines inside the `text` field and write a cleaned file.

Usage: run from repo root: `./.venv/bin/python scripts/clean_processed_jsonl.py`
Creates `data/processed/news.cleaned.jsonl` and preserves the original as a backup.
"""
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
IN_FILE = ROOT / 'data' / 'processed' / 'news.jsonl'
OUT_FILE = ROOT / 'data' / 'processed' / 'news.cleaned.jsonl'

CAP_RE = re.compile(r'(?im)^\s*(source|web[- ]?source|image source|photo credit|credit|caption|picture|photo)\s*[:\-]?\s*', flags=re.IGNORECASE)
FILE_RE = re.compile(r'(?i)^\s*\S+\.(pdf|docx?|pptx?|txt|jpg|jpeg|png|gif)\b')
UPPER_BANNER_RE = re.compile(r'(?i)^(?:[A-Z0-9\t\s\-\,&\|]{4,200})\s*(?:\|\s*DO\s*NOT\s*COPY\b)?$')
SOURCE_BLOCK_RE = re.compile(r'(?im)^\s*(source|web[- ]?source)\s*[:\-]?\s*[^\n]+\n(?:[^\n]+\n)?')

def sanitize_text(t: str) -> str:
    if not t:
        return t
    # normalize newlines
    t = t.replace('\r\n', '\n')
    lines = t.split('\n')
    out = []
    for ln in lines:
        # drop caption-like short lines
        if CAP_RE.match(ln) and len(ln.strip()) <= 400:
            continue
        if FILE_RE.match(ln) and len(ln.strip()) <= 300:
            continue
        # drop obvious uppercase banners that are publisher/branding lines
        if UPPER_BANNER_RE.match(ln) and len(ln.strip()) <= 300:
            continue
        out.append(ln)
    # merge repeated short duplicate title lines
    # e.g., "Title\nTitle\n..." -> keep single
    cleaned = '\n'.join(out)
    cleaned = re.sub(r'(?m)^(?P<h>[^\n]{3,200})\n(?P=h)\n+', r'\g<h>\n', cleaned)
    # strip leading blank lines
    # Remove top-of-document Source: blocks if present
    cleaned = SOURCE_BLOCK_RE.sub('', cleaned, count=1)
    # Remove any leading filename-only line(s)
    cleaned = re.sub(r'^[\s\n]*[^\s\n]{1,240}\.(pdf|docx?|pptx?|txt|jpg|jpeg|png|gif)\b.*\n+', '', cleaned, flags=re.IGNORECASE)
    # Remove leading uppercase banners/admonitions
    cleaned = re.sub(r'(?m)^[A-Z0-9\t\s\-\,&\|]{4,200}\n+', '', cleaned)
    cleaned = re.sub(r'^[\s\n\ufeff]+', '', cleaned)
    return cleaned

def main():
    if not IN_FILE.exists():
        print('Input file not found:', IN_FILE)
        sys.exit(1)

    total = 0
    cleaned = 0
    with IN_FILE.open('r', encoding='utf-8') as inf, OUT_FILE.open('w', encoding='utf-8') as outf:
        for line in inf:
            total += 1
            try:
                obj = json.loads(line)
            except Exception:
                # preserve malformed lines as-is
                outf.write(line)
                continue

            text = obj.get('text') or obj.get('content') or None
            if text:
                newt = sanitize_text(text)
                if newt != text:
                    cleaned += 1
                    obj['text'] = newt
            outf.write(json.dumps(obj, ensure_ascii=False) + '\n')

    print(f'Processed {total} documents, cleaned {cleaned} texts. Output: {OUT_FILE}')

if __name__ == '__main__':
    main()
