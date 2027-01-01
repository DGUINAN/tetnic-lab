#!/usr/bin/env bash
# Asks a running engine what a tetnic will ask it: its name, a question, a streamed answer and a tool call.
#
#   start/check.sh http://127.0.0.1:8131
#
# KEY=... if the engine was started with a key.
set -euo pipefail
url="${1:?address of the engine, for example http://127.0.0.1:8131}"; url="${url%/}"
ask() { curl -sS --fail-with-body --max-time 600 -H 'Content-Type: application/json' ${KEY:+-H "Authorization: Bearer $KEY"} "$@"; }
name="$(ask "$url/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')"
echo "name      $name   <- this is the model name for your tetnic"
post() { ask "$url/v1/chat/completions" -d "$1"; }
body() { NAME="$name" python3 - "$1" <<'P'
import json,os,sys
q={"question":"What is 17 + 25? Answer with the number only.","stream":"Count from 1 to 5.","tool":"What is the weather in Manila? Use the tool."}[sys.argv[1]]
d={"model":os.environ["NAME"],"messages":[{"role":"user","content":q}],"temperature":0,"max_tokens":1500}
if sys.argv[1]=="stream": d["stream"]=True
if sys.argv[1]=="tool": d["tools"]=[{"type":"function","function":{"name":"weather","description":"Weather in a city","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]
print(json.dumps(d))
P
}
post "$(body question)" | python3 -c '
import json,sys
m=json.load(sys.stdin)["choices"][0]["message"]["content"] or ""
print("question ", "ok" if "42" in m else "NOT AS EXPECTED", repr(m[-60:]))'
post "$(body stream)" | python3 -c '
import json,sys
n=0;t="";end=False
for l in sys.stdin:
    if not l.startswith("data:"): continue
    d=l[5:].strip()
    if d=="[DONE]": end=True; continue
    for c in json.loads(d).get("choices",[]):
        n+=1; t+=c.get("delta",{}).get("content") or ""
print("streaming", "ok" if end and "5" in t else "NOT AS EXPECTED", n, "pieces")'
post "$(body tool)" | python3 -c '
import json,sys
m=json.load(sys.stdin)["choices"][0]["message"]; c=(m.get("tool_calls") or [{}])[0].get("function",{})
ok=c.get("name")=="weather" and "manila" in str(c.get("arguments","")).lower()
print("tool call", "ok" if ok else "NOT AS EXPECTED", c)'
