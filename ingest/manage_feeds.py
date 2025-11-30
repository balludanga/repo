"""
Simple feed management CLI for `ingest/feeds.txt`.
Usage:
  python ingest/manage_feeds.py list
  python ingest/manage_feeds.py add <feed_url>
  python ingest/manage_feeds.py remove <feed_url>
"""
import sys
from pathlib import Path

FEEDS_FILE = Path('ingest/feeds.txt')


def read_feeds():
    if not FEEDS_FILE.exists():
        return []
    with FEEDS_FILE.open('r', encoding='utf-8') as f:
        return [l.strip() for l in f.readlines() if l.strip() and not l.strip().startswith('#')]


def write_feeds(feeds):
    FEEDS_FILE.parent.mkdir(parents=True, exist_ok=True)
    with FEEDS_FILE.open('w', encoding='utf-8') as f:
        for url in feeds:
            f.write(url + '\n')


if __name__ == '__main__':
    if len(sys.argv) < 2:
        print('usage: manage_feeds.py list|add|remove <url>')
        sys.exit(1)

    cmd = sys.argv[1]
    feeds = read_feeds()
    if cmd == 'list':
        for u in feeds:
            print(u)
    elif cmd == 'add' and len(sys.argv) == 3:
        u = sys.argv[2]
        if u in feeds:
            print('Already present')
        else:
            feeds.append(u)
            write_feeds(feeds)
            print('Added')
    elif cmd == 'remove' and len(sys.argv) == 3:
        u = sys.argv[2]
        if u in feeds:
            feeds = [x for x in feeds if x != u]
            write_feeds(feeds)
            print('Removed')
        else:
            print('Not found')
    else:
        print('Invalid command')
