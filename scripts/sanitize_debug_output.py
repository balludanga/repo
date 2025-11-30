#!/usr/bin/env python3
import re
import sys
import json
import requests


def last_mile_sanitize(text, sources=None):
    if not text:
        return text
    t = text
    try:
        t = re.sub(r'^\s+', '', t, flags=re.UNICODE)
        for _ in range(6):
            before = t
            t = re.sub(r'(?is)^\s*Source\s*[:\-]?.*?\n+', '', t)
            t = re.sub(r'(?im)^\s*[^\s\n]{1,240}\.(?:pdf|docx?|pptx?|html?|txt|jpg|jpeg|png)\b.*\n+', '', t)
            t = re.sub(r'(?is)^[\s\|\-\t\._]{0,8}.*?(?:\bvajiram\b|\bravi\b|\bdo not copy\b|\bdo not reproduce\b).*?(?:\n(?:[^\n]*\n){0,5})', '', t, count=1)
            t = re.sub(r'^\s+', '', t, flags=re.UNICODE)
            if t == before:
                break
    except Exception:
        pass
    try:
        lines = [ln for ln in t.split('\n')]
        for idx, ln in enumerate(lines[:12]):
            s = ln.strip()
            if not s:
                continue
            if re.search(r'[a-z]', s) and len(s) > 25:
                t = '\n'.join(lines[idx:]).lstrip()
                break
        else:
            for idx, ln in enumerate(lines[:12]):
                if re.search(r'[\.\!\?]', ln):
                    t = '\n'.join(lines[idx:]).lstrip()
                    break
    except Exception:
        pass
    try:
        # final cleanup of common artifacts
        t = re.sub(r'(?is)^[^\n]{0,200}\bsource\b[^\n]*\n+', '', t)
        t = re.sub(r'(?is)^[^\n]{0,200}\.(?:pdf|docx?|pptx?|txt|html?|jpg|jpeg|png)\b[^\n]*\n+', '', t)
    except Exception:
        pass
    # final fallback: first 1-2 sentence fragments
    try:
        m = re.search(r'(.{30,200}?[\.\!\?])\s*(.{0,200}?[\.\!\?])?', t, flags=re.S)
        if m:
            first = (m.group(1) or '').strip()
            second = (m.group(2) or '').strip()
            t = (first + (' ' + second if second else '')).strip()
    except Exception:
        pass
    return t.strip()


if __name__ == '__main__':
    q = 'Explain kinship systems in anthropology and cite sources'
    if len(sys.argv) > 1:
        q = sys.argv[1]
    payload = {"query": q, "top_k": 8}
    r = requests.post('http://127.0.0.1:8000/debug/extractor', json=payload, timeout=30)
    data = r.json()
    before = data.get('programmatic_facts', [])
    after = []
    for it in before:
        f = it.get('fact') if isinstance(it, dict) else str(it)
        s = last_mile_sanitize(f, data.get('sources', []))
        new = dict(it) if isinstance(it, dict) else {'fact': s}
        new['fact'] = s
        after.append(new)

    out = {'query': data.get('query'), 'rewritten': data.get('rewritten'), 'programmatic_facts_before': before, 'programmatic_facts_after': after, 'context_preview_before': data.get('context_parts'), 'sources': data.get('sources')}
    print(json.dumps(out, indent=2, ensure_ascii=False))
