import json
import urllib.request

payload = {"query": "hello from test script"}
req = urllib.request.Request(
    "http://127.0.0.1:8000/chat",
    data=json.dumps(payload).encode('utf-8'),
    headers={"Content-Type": "application/json"},
)
resp = urllib.request.urlopen(req, timeout=30)
print(resp.read().decode())
