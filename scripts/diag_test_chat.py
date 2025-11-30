#!/usr/bin/env python3
"""
Diagnostic test for the backend `/chat` endpoint.
Prints HTTP status, headers, elapsed time, and the full response body (raw + pretty JSON when possible).
"""
import json
import sys
import time
import requests

URL = "http://127.0.0.1:8000/chat"
PAYLOAD = {"query": "hello from diagnostic script"}

try:
    start = time.time()
    r = requests.post(URL, json=PAYLOAD, timeout=30)
    elapsed = time.time() - start
except Exception as e:
    print("Request error:", str(e))
    sys.exit(2)

print(f"HTTP {r.status_code} in {elapsed:.2f}s")
print('\nHeaders:')
for k, v in r.headers.items():
    print(f"{k}: {v}")

print('\nRaw body:')
print(r.text)

# Try to pretty-print JSON
try:
    data = r.json()
    print('\nParsed JSON response:')
    print(json.dumps(data, indent=2, ensure_ascii=False))
except Exception:
    print('\nResponse is not JSON or could not be parsed')

# Exit code 0 on 2xx, otherwise 1
if 200 <= r.status_code < 300:
    sys.exit(0)
else:
    sys.exit(1)
