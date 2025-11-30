"""
Simple RSS ingestion: fetch RSS feeds, download article HTML, extract text, and
append processed JSONL into `data/processed/news.jsonl`.

Usage:
- Edit `FEEDS` with RSS feed URLs or create `ingest/feeds.txt` with one URL per line.
- Run: `python ingest/rss_ingest.py` or call `fetch_and_process()` from other scripts.
"""
from pathlib import Path
from typing import Optional, List, Tuple
import os
import subprocess
import importlib
# Ensure requests is available; try to install it at runtime if missing.
requests = None
try:
    # use importlib to avoid static analyzers reporting unresolved imports
    requests = importlib.import_module("requests")
except Exception:
    try:
        subprocess.check_call([os.sys.executable, "-m", "pip", "install", "requests"])
        requests = importlib.import_module("requests")
    except Exception as e:
        requests = None
        print(f"Warning: could not import or install 'requests': {e} (HTTP fetches will fail).")

# Ensure BeautifulSoup is available; try to install it at runtime if missing.
BeautifulSoup = None
try:
    bs4_mod = importlib.import_module("bs4")
    BeautifulSoup = bs4_mod.BeautifulSoup
except Exception:
    try:
        subprocess.check_call([os.sys.executable, "-m", "pip", "install", "beautifulsoup4"])
        bs4_mod = importlib.import_module("bs4")
        BeautifulSoup = bs4_mod.BeautifulSoup
    except Exception as e:
        BeautifulSoup = None
        print(f"Warning: could not import or install 'bs4' (beautifulsoup4): {e} (HTML parsing will fail).")

import json
from datetime import datetime
import hashlib

# Ensure feedparser is available; try to install it at runtime if missing.
feedparser = None
try:
    # use importlib to avoid static analyzers reporting unresolved imports
    feedparser = importlib.import_module("feedparser")
except Exception:
    try:
        subprocess.check_call([os.sys.executable, "-m", "pip", "install", "feedparser"])
        feedparser = importlib.import_module("feedparser")
    except Exception as e:
        feedparser = None
        print(f"Warning: could not import or install 'feedparser': {e} (feeds will be skipped).")

# Prefer `newspaper` for extraction if available (import via importlib to avoid static analyzer errors)
try:
    news_mod = importlib.import_module("newspaper")
    Article = getattr(news_mod, "Article", None)
    HAVE_NEWSPAPER = Article is not None
except Exception:
    Article = None
    HAVE_NEWSPAPER = False

# Default feeds (replace or add your preferred newspapers' RSS URLs)
FEEDS = [
    # Example feeds — replace with actual feeds you want to ingest
    'https://www.thehindu.com/news/national/feeder/default.rss',
    'https://rss.ndtv.com/rss-categories.aspx?id=104',
    'https://timesofindia.indiatimes.com/rssfeedstopstories.cms'
]

# Allow feeds to be managed via `ingest/feeds.txt` (one URL per line)
FEEDS_FILE = Path('ingest/feeds.txt')

DATA_RAW = Path('data/news/raw')
DATA_PROCESSED = Path('data/processed')
DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
PROCESSED_FILE = DATA_PROCESSED / 'news.jsonl'
def slugify(text: str) -> str:
    # Very small slugify helper
    import re
    import unicodedata
    if not text:
        return ''
    s = str(text)
    # Normalize unicode characters to ascii where possible
    s = unicodedata.normalize('NFKD', s)
    s = s.encode('ascii', 'ignore').decode('ascii')
    # Replace non-alphanumeric runs with a single hyphen, strip edges, lowercase
    s = re.sub(r'[^A-Za-z0-9]+', '-', s).strip('-').lower()
    return s or 'item'


def extract_text_from_html(html: str) -> str:
    # If BeautifulSoup is not available, return empty text to avoid crashes.
    if BeautifulSoup is None:
        return ''
    soup = BeautifulSoup(html, 'html.parser')
    # Try to find an <article> tag
    article = soup.find('article')
    paragraphs = []
    if article:
        elems = article.find_all('p')
    else:
        # Fallback: gather top-level paragraphs
        elems = soup.find_all('p')
    for p in elems:
        text = p.get_text(strip=True)
        if text:
            paragraphs.append(text)
    return '\n\n'.join(paragraphs)


def load_existing_ids() -> set:
    if not PROCESSED_FILE.exists():
        return set()
    ids = set()
    with PROCESSED_FILE.open('r', encoding='utf-8') as f:
        for line in f:
            try:
                obj = json.loads(line)
                ids.add(obj.get('id'))
            except Exception:
                continue
    return ids


def fetch_entry_content(url: str) -> Tuple[str, str]:
    """Return (title, text)"""
    # Try newspaper3k first for higher quality extraction
    if HAVE_NEWSPAPER:
        try:
            art = Article(url)
            art.download()
            art.parse()
            title = art.title or ''
            text = art.text or ''
            if text.strip():
                return title, text
        except Exception:
            pass

    # Fallback to simple requests + BeautifulSoup
    try:
        resp = requests.get(url, timeout=15, headers={'User-Agent': 'upsc-chat-bot/1.0'})
        resp.raise_for_status()
        html = resp.text
        # extract title and text
        soup = BeautifulSoup(html, 'html.parser')
        title = soup.title.string.strip() if soup.title and soup.title.string else ''
        text = extract_text_from_html(html)
        return title, text
    except Exception as e:
        print(f"Failed to fetch {url}: {e}")
        return '', ''


def fetch_and_process(feeds: Optional[List[str]] = None):
    feeds = feeds or FEEDS
    # If feeds file exists, read it to override default FEEDS
    if FEEDS_FILE.exists():
        try:
            with FEEDS_FILE.open('r', encoding='utf-8') as f:
                file_feeds = [line.strip() for line in f if line.strip() and not line.strip().startswith('#')]
                if file_feeds:
                    feeds = file_feeds
        except Exception as e:
            print(f"Failed to read feeds file {FEEDS_FILE}: {e}")

    if feedparser is None:
        print("feedparser not available; skipping ingestion.")
        return

    existing = load_existing_ids()
    new_count = 0

    for feed_url in feeds:
        print(f'Processing feed: {feed_url}')
        try:
            d = feedparser.parse(feed_url)
        except Exception as e:
            print(f'Failed to parse feed {feed_url}: {e}')
            continue

        for entry in getattr(d, 'entries', []):
            link = entry.get('link') or entry.get('id')
            if not link:
                continue
            # id using link hash
            eid = hashlib.sha1(link.encode('utf-8')).hexdigest()
            if eid in existing:
                continue

            title = entry.get('title', '')
            published = entry.get('published') or entry.get('updated') or ''
            fetched_title, text = fetch_entry_content(link)
            if not text:
                # still record minimal metadata even if no extracted text
                print(f'No text extracted for {link}, skipping')
                continue

            slug = slugify(title or fetched_title or link)
            date_str = datetime.utcnow().strftime('%Y-%m-%d')
            raw_dir = DATA_RAW / date_str
            raw_dir.mkdir(parents=True, exist_ok=True)
            raw_file = raw_dir / f"{slug}.html"
            try:
                # Save raw HTML for inspection if requests is available
                if requests is not None:
                    resp = requests.get(link, timeout=15, headers={'User-Agent': 'upsc-chat-bot/1.0'})
                    if resp.status_code == 200:
                        raw_file.write_text(resp.text, encoding='utf-8')
            except Exception:
                pass

            doc = {
                'id': eid,
                'title': title or fetched_title,
                'text': text,
                'source': link,
                'published': published
            }

            try:
                with PROCESSED_FILE.open('a', encoding='utf-8') as out:
                    out.write(json.dumps(doc, ensure_ascii=False) + '\n')
            except Exception as e:
                print(f"Failed to write processed file: {e}")
                continue

            existing.add(eid)
            new_count += 1
            print(f'Added article: {doc["title"]} ({link})')

    print(f'Ingestion complete. {new_count} new articles added.')

    # If new articles were added, trigger index rebuild
    if new_count > 0:
        try:
            print('New articles added — rebuilding vector index...')
            # run build_index.py; use same python interpreter
            subprocess.run([os.sys.executable, 'vector-db/build_index.py'], check=True)
            print('Index rebuild finished.')
        except Exception as e:
            print(f'Index rebuild failed: {e}')
