import json
import urllib.request

payload = {"query": "hello via frontend proxy"}
req = urllib.request.Request(
    "http://127.0.0.1:5176/api/chat",
    data=json.dumps(payload).encode('utf-8'),
    headers={"Content-Type": "application/json"},
)
resp = urllib.request.urlopen(req, timeout=30)
print(resp.read().decode())
