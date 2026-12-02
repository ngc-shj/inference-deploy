# greedy generations of the corpus prompts from the server on 8191: prompt and output token ids per prompt
import json, sys, urllib.request
def post(path, body):
    req = urllib.request.Request("http://127.0.0.1:8191" + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req, timeout=900))
out = []
for p in json.load(open(sys.argv[1])):
    t = post("/apply-template", {"messages": [{"role": "user", "content": p}]})["prompt"]
    ptok = post("/tokenize", {"content": t, "add_special": True})["tokens"]
    r = post("/completion", {"prompt": t, "n_predict": 768, "temperature": 0, "return_tokens": True, "cache_prompt": False})
    out.append({"p": ptok, "o": r["tokens"]})
json.dump(out, open(sys.argv[2], "w"))
print("prompts", len(out), "output tokens", sum(len(x["o"]) for x in out))
