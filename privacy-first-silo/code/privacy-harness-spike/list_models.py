import os, re, requests
key = next(l.split("=",1)[1].strip().strip('"\'') for l in open(os.path.expanduser("~/.hermes/.env")) if l.startswith("ANTHROPIC_API_KEY="))
r = requests.get("https://api.anthropic.com/v1/models?limit=50", headers={"x-api-key": key, "anthropic-version": "2023-06-01"}, timeout=30)
print(r.status_code)
for m in r.json().get("data", []): print(m["id"], "|", m.get("display_name"), "|", m.get("created_at","")[:10])
