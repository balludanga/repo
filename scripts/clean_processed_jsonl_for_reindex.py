#!/usr/bin/env python3
"""Preview/clean `data/processed/news.jsonl` and `vector-db/index/meta.json`.

Usage:
  python3 scripts/clean_processed_jsonl_for_reindex.py --preview 5
  python3 scripts/clean_processed_jsonl_for_reindex.py --apply --preview 0

The script is conservative: by default it prints a small before/after
preview for the first N items and does not write files. Use `--apply` to
write cleaned outputs. Backups are created automatically when writing.

This uses standalone regex-based cleaners adapted from `backend/app/main.py`.
"""
import argparse
import json
import os
import re
from pathlib import Path
from typing import List, Tuple

ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = ROOT / 'data' / 'processed' / 'news.jsonl'
META_FILE = ROOT / 'vector-db' / 'index' / 'meta.json'


def _strip_leading_artifacts(text: str) -> str:
    if not text:
        return text
    try:
        t = text.replace('\r\n', '\n').replace('\r', '\n')
        t = re.sub(r'^[\s\ufeff\u00A0]+', '', t)
        t = re.sub(r'(?is)^[\s]*(?:source|web[- ]?source|image source|photo credit|credit)\s*[:\-]?[\s\S]{0,300}?\n(?:[^\n]*\n){0,3}', '', t)
        t = re.sub(r'(?im)^[\s]*[^\s\n]{1,240}\.(pdf|docx?|pptx?|txt|html?|jpg|jpeg|png|gif)\b.*\n+', '', t)
        t = re.sub(r'(?is)^.*?\bDO\s*NOT\s*COPY\b.*?\n+', '', t, count=1)
        t = re.sub(r'(?is)^[\s\|\-\t\._]{0,8}.*?(?:\bvajiram\b|\bravi\b|\bdo not copy\b|\bdo not reproduce\b).*?(?:\n(?:[^\n]*\n){0,5})', '', t, count=1)
        t = re.sub(r'(?im)^[\s]*(caption|photo|picture|credit|image)\b[^\n]{0,200}\n+', '', t)
        t = re.sub(r'(?im)^[\s]*(?:[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|tel[:\s]*\+?[0-9\-\s]{6,}|phone[:\s]*\+?[0-9\-\s]{6,}|ph[:\s]*\+?[0-9\-\s]{6,})\s*\n+', '', t)
        t = re.sub(r'(?im)^(?:[\w\s\.,\-\|]{10,200}\b(?:address|students|contact|phone|tel|email|@)[^\n]*\n(?:[^\n]*\n){0,2})', '', t)
        if re.match(r'(?i)^\s*Source\s*[:\-]?', t):
            # Very aggressive pass: drop additional leading lines that look like publisher
            # banners, repeated OCR headers, filename markers or ALL-CAPS headers.
            try:
                lines = text.split('\n')
                k2 = 0
                for ln in lines[:12]:
                    s = ln.strip()
                    if not s:
                        k2 += 1
                        continue
                    # drop if contains known banner tokens anywhere near start
                    if re.search(r'(?i)\b(va?jiram|ravi|do not copy|do not reproduce|share or reproduce)\b', s):
                        k2 += 1
                        continue
                    # drop if line is filename-like or contains many non-alpha characters
                    if re.match(r'(?i)^[^\s]{1,240}\.(pdf|docx?|pptx?|txt|html|jpg|jpeg|png|gif)($|\s)', s) or (len(s) < 200 and sum(1 for c in s if c.isalpha()) < (len(s) * 0.45)):
                        k2 += 1
                        continue
                    # drop lines that are almost all uppercase words / short headings
                    alpha = sum(1 for c in s if c.isalpha())
                    if alpha > 4:
                        upper = sum(1 for c in s if c.isupper())
                        if upper / max(1, alpha) > 0.6 and len(s) < 300:
                            k2 += 1
                            continue
                    break
                if k2 > 0:
                    text = '\n'.join(lines[k2:]).lstrip('\n\r\t ')
            except Exception:
                pass
            t = re.sub(r'(?is)^\s*Source\s*[:\-]?[\s\S]{0,800}?\n(?:[^\n]*\n){0,6}', '', t)
        lines = t.split('\n')
        drop = 0
        for ln in lines[:6]:
            s = ln.strip()
            if not s:
                drop += 1
                continue
            if re.match(r'(?i)^[^\s]{1,240}\.(pdf|docx?|pptx?|txt|html|jpg|jpeg|png)($|\s)', s):
                drop += 1
                continue
            words = re.findall(r"\w+", s)
            if 0 < len(words) <= 10 and sum(1 for c in s if c.isupper()) > max(3, len(s) * 0.5):
                drop += 1
                continue
            break
        if drop > 0:
            t = '\n'.join(lines[drop:]).lstrip('\n\r\t ')
        t = t.lstrip('\n\r\t ')
        return t
    except Exception:
        return text


def _aggressive_strip_prefix(text: str) -> str:
    if not text:
        return text
    try:
        t = text.replace('\r\n', '\n').replace('\r', '\n')
        t = re.sub(r'(?is)^\s*(?:source|web[- ]?source|image source|photo credit|credit)\s*[:\-]?.{0,400}?\n(?:[^\n]*\n){0,6}', '', t)
        t = re.sub(r'(?im)^\s*[^\s\n]{1,240}\.(pdf|docx?|pptx?|txt|html?|jpg|jpeg|png|gif)\b.*\n+', '', t)
        t = re.sub(r'(?is)^[\s\|\-\t\._]{0,8}.*?(?:\bvajiram\b|\bravi\b|\bkartic\.anthro\b|\bdo not copy\b|\bdo not reproduce\b).*?(?:\n(?:[^\n]*\n){0,5})', '', t, count=1)
        t = re.sub(r'(?im)^(?:.*@.*|.*\bphone\b.*|.*\btel\b.*|.*\bstudents\b.*|.*\baddress\b.*)\n+', '', t)
        lines = t.split('\n')
        drop = 0
        for ln in lines[:3]:
            s = ln.strip()
            if not s:
                drop += 1
                continue
            words = re.findall(r"\w+", s)
            if 0 < len(words) <= 12 and sum(1 for c in s if c.isupper()) > (len(s) * 0.6):
                drop += 1
                continue
            break
        if drop > 0:
            t = '\n'.join(lines[drop:]).lstrip('\n\r\t ')
        # drop repeated short headers
        lines = t.split('\n')
        first_non_empty = None
        for ln in lines[:12]:
            if ln.strip():
                first_non_empty = ln.strip()
                break
        if first_non_empty:
            repeat_count = sum(1 for ln in lines[:12] if first_non_empty in ln)
            if repeat_count >= 3:
                k = 0
                for ln in lines:
                    if first_non_empty in ln:
                        k += 1
                        continue
                    break
                if k > 0:
                    t = '\n'.join(lines[k:]).lstrip('\n\r\t ')
        lines = t.split('\n')
        drop_count = 0
        for ln in lines[:12]:
            s = ln.strip()
            if not s:
                drop_count += 1
                continue
            if re.search(r'[a-z]', s):
                break
            if (len(s) < 200 and sum(1 for c in s if c.isupper()) > (len(s) * 0.6)) or re.search(r'\bDO NOT COPY\b|\bDO NOT REPRODUCE\b|\bPAGE\b|\bPAGE \d+\b', s, re.I) or re.search(r'\.(pdf|docx?|pptx?|jpg|jpeg|png)\b', s, re.I) or re.search(r'\bCONTACT\b|\bTEL\b|\bPHONE\b|@', s, re.I):
                drop_count += 1
                continue
            break
        if drop_count >= 1:
            t = '\n'.join(lines[drop_count:]).lstrip('\n\r\t ')
        return t
    except Exception:
        return text


def _normalize_source_title(title: str) -> str:
    if not title:
        return title
    try:
        t = str(title)
        t = re.sub(r'^[\s\ufeff\u00A0]+', '', t)
        t = re.sub(r'(?i)^(?:\s*(?:source|web[- ]?source|image source|photo credit|credit)\s*[:\-]?)+\s*', '', t)
        t = re.sub(r'(?i)^[\s]*(?:[^\s/]{1,240}\.(?:pdf|docx?|pptx?|html|txt|jpg|jpeg|png|gif))\b.*', '', t)
        t = re.sub(r'(?i)\|?\s*DO\s*NOT\s*COPY\b.*', '', t)
        t = re.sub(r'(?i)\bPage\s*\d+\b', '', t)
        t = re.sub(r'(?i)[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}', '', t)
        t = re.sub(r'(?i)(?:tel[:\s]*\+?[0-9\-\s]{6,}|phone[:\s]*\+?[0-9\-\s]{6,}|ph[:\s]*\+?[0-9\-\s]{6,})', '', t)
        t = re.sub(r'\s+', ' ', t).strip()
        if len(t) > 12 and sum(1 for c in t if c.isupper()) > (len(t) * 0.6):
            t = t[:60].strip()
        if not t:
            return str(title).strip()
        return t
    except Exception:
        return title

def _drop_leading_source_title_lines(text: str, titles: List[str]) -> str:
    if not text or not titles:
        return text
    try:
        def norm_hdr(s: str) -> str:
            if not s:
                return ''
            s = re.sub(r'[\uFEFF\u00A0\s]+', ' ', str(s)).strip()
            s = re.sub(r'[^\n\w\s\-\.:,\/&()]', ' ', s)
            return s.lower().strip()
        hdrs = set()
        for v in titles:
            if not v:
                continue
            nv = norm_hdr(v)
            if nv:
                hdrs.add(nv)
        if not hdrs:
            return text
        lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
        drop = 0
        for ln in lines[:6]:
            s = ln.strip()
            if not s:
                drop += 1
                continue
            s_clean = re.sub(r'(?i)^(?:source|web[- ]?source|file|document)\b[:\-\s]*', '', s)
            s_norm = norm_hdr(s_clean)
            if not s_norm:
                break
            match = False
            if s_norm in hdrs:
                match = True
            else:
                for h in hdrs:
                    if s_norm.startswith(h) or h.startswith(s_norm):
                        match = True
                        break
            if not match and re.search(r'(?i)^[^\s]{1,240}\.(pdf|docx?|pptx?|txt|html?|jpg|jpeg|png|gif)$', s):
                match = True
            if match:
                drop += 1
                continue
            break
        if drop > 0:
            new_text = '\n'.join(lines[drop:]).lstrip('\n\r\t ')
            try:
                new_text = _strip_leading_artifacts(new_text)
            except Exception:
                pass
            return new_text
        return text
    except Exception:
        return text


def clean_doc_entry(obj: dict, aggressive: bool = False) -> dict:
    # Expect keys like 'title', 'text', 'content', 'excerpt'
    out = dict(obj)
    title = out.get('title') or out.get('source') or out.get('id') or ''
    excerpt = out.get('excerpt') or ''
    text = out.get('text') or out.get('content') or ''
    # Aggressive pre-strip: drop obvious single-line banners or filename-only first lines
    try:
        if aggressive and text:
            lines = text.replace('\r\n', '\n').replace('\r', '\n').split('\n')
            k = 0
            for ln in lines[:6]:
                s = ln.strip()
                if not s:
                    k += 1
                    continue
                # filename-only lines
                if re.match(r'(?i)^[^\s]{1,240}\.(pdf|docx?|pptx?|txt|html?|jpg|jpeg|png|gif)$', s):
                    k += 1
                    continue
                # known banners / DO NOT COPY markers
                if re.search(r'(?i)\bDO NOT COPY\b|\bDO NOT REPRODUCE\b|\bVAJIRAM\b|\bRAVI\b', s):
                    k += 1
                    continue
                # lines that are mostly non-alpha (OCR headers)
                if len(s) < 200 and sum(1 for c in s if c.isalpha()) < max(1, len(s) * 0.4):
                    k += 1
                    continue
                break
            if k > 0:
                text = '\n'.join(lines[k:]).lstrip('\n\r\t ')
    except Exception:
        pass

    # Normalize title
    try:
        out['title'] = _normalize_source_title(title) if title else title
    except Exception:
        out['title'] = title
    # Clean excerpt
    try:
        ex = excerpt or (text[:400] if text else '')
        # aggressive option tightens prefix stripping
        if aggressive:
            ex = _aggressive_strip_prefix(ex)
            ex = re.sub(r'(?is)^\s*Source\s*[:\-].{0,600}?\n(?:[^\n]*\n){0,6}', '', ex)
            ex = re.sub(r'(?im)^[\s]*[^\s\n]{1,240}\.(pdf|docx?|pptx?|txt|html|jpg|jpeg|png)\b.*\n+', '', ex)
        else:
            ex = _aggressive_strip_prefix(ex)
        ex = _strip_leading_artifacts(ex)
        if len(ex) > 300:
            ex = ex[:300].rsplit(' ', 1)[0] + '...'
        out['excerpt'] = ex
    except Exception:
        out['excerpt'] = excerpt
    # Clean text field (only apply a light pass so we don't remove real content)
    try:
        if text:
            t = _drop_leading_source_title_lines(text, [out.get('title'), title])
            if aggressive:
                # extra aggressive passes
                t = _aggressive_strip_prefix(t)
                t = re.sub(r'(?is)^\s*Source\s*[:\-].{0,800}?\n(?:[^\n]*\n){0,8}', '', t)
                t = re.sub(r'(?im)^[\s]*[^\s\n]{1,240}\.(pdf|docx?|pptx?|txt|html|jpg|jpeg|png)\b.*\n+', '', t)
                t = re.sub(r'(?is)^[\s\|\-\t\._]{0,8}.*?(?:\bVAJIRAM\b|\bRAVI\b|\bDO NOT COPY\b|\bDO NOT REPRODUCE\b).*?(?:\n(?:[^\n]*\n){0,5})', '', t, count=1)
            else:
                t = _aggressive_strip_prefix(t)
            t = _strip_leading_artifacts(t)
            out['text'] = t
    except Exception:
        out['text'] = text
    return out


def preview_clean_news(n: int = 5) -> List[Tuple[int, dict, dict]]:
    res = []
    if not DATA_FILE.exists():
        print('No data file at', DATA_FILE)
        return res
    with DATA_FILE.open('r', encoding='utf-8') as fh:
        for i, line in enumerate(fh):
            if n and i >= n:
                break
            try:
                obj = json.loads(line)
            except Exception:
                continue
            cleaned = clean_doc_entry(obj, preview_aggressive)
            res.append((i, obj, cleaned))
    return res


def preview_clean_meta(n: int = 5) -> List[Tuple[int, dict, dict]]:
    res = []
    if not META_FILE.exists():
        return res
    try:
        meta = json.loads(META_FILE.read_text(encoding='utf-8'))
    except Exception:
        return res
    for i, item in enumerate(meta[:n]):
        try:
            cleaned = clean_doc_entry(item, preview_aggressive)
            res.append((i, item, cleaned))
        except Exception:
            continue
    return res


def apply_cleaning(write_back: bool = False):
    # Backup + write cleaned files when write_back True
    if write_back:
        bak_data = DATA_FILE.with_suffix('.jsonl.bak')
        bak_meta = META_FILE.with_suffix('.json.bak')
        print('Backing up:', DATA_FILE, '->', bak_data)
        DATA_FILE.rename(bak_data)
    
    # Clean and write data
    cleaned_lines = []
    if DATA_FILE.exists() or write_back:
        # if we renamed orig to .bak, read from bak; otherwise from original
        src = DATA_FILE.with_suffix('.jsonl.bak') if write_back else DATA_FILE
        with src.open('r', encoding='utf-8') as fh:
            for line in fh:
                try:
                    obj = json.loads(line)
                except Exception:
                    cleaned_lines.append(line)
                    continue
                cleaned = clean_doc_entry(obj, apply_aggressive)
                if write_back:
                    cleaned_lines.append(json.dumps(cleaned, ensure_ascii=False) + '\n')
    if write_back:
        out_path = DATA_FILE
        out_path.write_text(''.join(cleaned_lines), encoding='utf-8')
        print('Wrote cleaned data to', out_path)

    # Meta
    if META_FILE.exists():
        try:
            meta = json.loads(META_FILE.read_text(encoding='utf-8'))
        except Exception:
            meta = []
        cleaned_meta = []
        for item in meta:
                cleaned_meta.append(clean_doc_entry(item, apply_aggressive))
        if write_back:
            bak = META_FILE.with_suffix('.json.bak')
            META_FILE.rename(bak)
            META_FILE.write_text(json.dumps(cleaned_meta, ensure_ascii=False, indent=2), encoding='utf-8')
            print('Wrote cleaned meta to', META_FILE)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--preview', type=int, default=5, help='Number of items to preview')
    p.add_argument('--apply', action='store_true', help='Apply changes (will backup originals)')
    p.add_argument('--aggressive', action='store_true', help='Use more aggressive cleaning rules')
    args = p.parse_args()

    print('Data file:', DATA_FILE)
    print('Meta file:', META_FILE)
    print('Preview count:', args.preview)
    print('Apply (write):', args.apply)
    print('---\nPreviewing news.jsonl entries...')
    # set module-level flags used by preview/apply functions
    global preview_aggressive, apply_aggressive
    preview_aggressive = args.aggressive
    apply_aggressive = args.aggressive

    prev = preview_clean_news(args.preview)
    for idx, orig, cleaned in prev:
        print('---')
        print('Index:', idx)
        print('Original title:', orig.get('title') or orig.get('source') or orig.get('id'))
        print('Cleaned title :', cleaned.get('title'))
        o_excerpt = (orig.get('excerpt') or (orig.get('text') or '')[:200]).replace('\n', ' ')[:400]
        c_excerpt = (cleaned.get('excerpt') or (cleaned.get('text') or '')[:200]).replace('\n', ' ')[:400]
        print('Original excerpt:', o_excerpt)
        print('Cleaned  excerpt:', c_excerpt)

    print('\n---\nPreviewing meta.json entries...')
    mprev = preview_clean_meta(args.preview)
    for idx, orig, cleaned in mprev:
        print('---')
        print('Meta index:', idx)
        print('Original title:', orig.get('title') or orig.get('source') or orig.get('id'))
        print('Cleaned title :', cleaned.get('title'))
        o_excerpt = (orig.get('excerpt') or (orig.get('text') or ''))[:200].replace('\n', ' ')
        c_excerpt = (cleaned.get('excerpt') or (cleaned.get('text') or ''))[:200].replace('\n', ' ')
        print('Original excerpt:', o_excerpt)
        print('Cleaned  excerpt:', c_excerpt)

    if args.apply:
        print('\nApplying cleaning (backups will be created)...')
        apply_cleaning(write_back=True)
        print('Apply complete. You should now run the reindex script: python3 vector-db/build_index.py')
    else:
        print('\nRun with --apply to write the cleaned files (backups will be created).')
