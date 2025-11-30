#!/usr/bin/env python3
"""
Simple PDF ingestion utility for the UPSC chat project.
Scans the `data/` tree for PDF files, extracts text (via PyPDF2 if
available), and appends entries into `data/processed/news.jsonl` so the
existing lexical retrieval can include them.

Usage:
  python scripts/ingest_pdfs.py

If PyPDF2 is not installed, the script prints a message and exits.
"""
import sys
import json
from pathlib import Path
import argparse

try:
    import PyPDF2
except Exception:
    PyPDF2 = None

OUT_FILE = Path('data/processed/news.jsonl')
SEARCH_ROOT = Path('data')


def extract_pdf_text(path: Path) -> str:
    if PyPDF2 is None:
        raise RuntimeError('PyPDF2 not installed')
    text_parts = []
    with path.open('rb') as fh:
        reader = PyPDF2.PdfReader(fh)
        for page in reader.pages:
            try:
                pg = page.extract_text()
            except Exception:
                pg = None
            if pg:
                text_parts.append(pg)
    return '\n'.join(text_parts).strip()


def load_existing_ids(out_file: Path):
    ids = set()
    if out_file.exists():
        try:
            with out_file.open('r', encoding='utf-8') as fh:
                for line in fh:
                    try:
                        obj = json.loads(line)
                        if 'id' in obj:
                            ids.add(obj['id'])
                    except Exception:
                        continue
        except Exception:
            pass
    return ids


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', default='data', help='Root dir to search for PDFs')
    parser.add_argument('--out', default=str(OUT_FILE), help='Output JSONL file')
    parser.add_argument('--force', action='store_true', help='Rebuild file (overwrite) instead of appending')
    args = parser.parse_args()

    if PyPDF2 is None:
        print('PyPDF2 not installed. Install with: pip install PyPDF2')
        sys.exit(2)

    root = Path(args.root)
    out_file = Path(args.out)
    pdfs = list(root.rglob('*.pdf'))
    if not pdfs:
        print(f'No PDF files found under {root.resolve()}')
        return

    existing = set()
    if not args.force:
        existing = load_existing_ids(out_file)

    # Prepare output directory
    out_file.parent.mkdir(parents=True, exist_ok=True)

    mode = 'a' if not args.force else 'w'
    added = 0
    with out_file.open(mode, encoding='utf-8') as fh:
        for p in sorted(pdfs):
            sid = str(p.resolve())
            if sid in existing and not args.force:
                print(f'Skipping (already indexed): {p}')
                continue
            try:
                txt = extract_pdf_text(p)
            except Exception as e:
                print(f'Failed to extract {p}: {e}')
                continue
            if not txt:
                print(f'No text extracted from {p}; skipping')
                continue
            entry = {
                'id': sid,
                'source': sid,
                'title': p.name,
                'text': txt
            }
            fh.write(json.dumps(entry, ensure_ascii=False) + '\n')
            added += 1
            print(f'Indexed: {p}')

    print(f'Done. Added {added} documents to {out_file}')


if __name__ == '__main__':
    main()
