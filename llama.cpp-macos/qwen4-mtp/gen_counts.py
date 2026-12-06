# greedy outputs of a set of prompts (Japanese, English, code), tokenized by the server: token frequency data
import json, sys, urllib.request, collections
base = sys.argv[1]; out = sys.argv[2]
topics_ja = ["日本の歴史における江戸時代の文化", "量子コンピュータの仕組み", "健康的な食生活のコツ", "東京の観光名所", "機械学習の基礎",
             "地球温暖化の影響と対策", "日本の伝統工芸", "プログラミング初心者へのアドバイス", "宇宙開発の最新動向", "日本経済の課題",
             "読書の効用", "茶道の作法", "自然災害への備え", "日本語の敬語の使い方", "人工知能と倫理", "コーヒーの淹れ方",
             "日本の祭り", "スマートフォンの歴史", "睡眠の質を高める方法", "クラシック音楽の楽しみ方"]
topics_en = ["the history of the Roman Empire", "how vaccines work", "tips for learning a new language", "the economics of renewable energy",
             "the rules of chess", "how the internet works", "the causes of World War I", "photosynthesis", "the basics of investing",
             "the life cycle of stars"]
code = ["a Python function that parses a CSV file and computes column statistics", "a C++ implementation of a thread-safe queue",
        "a JavaScript debounce function with tests", "a Rust program that reads a file and counts word frequencies",
        "a SQL schema for a library management system with example queries", "a Go HTTP server with JSON endpoints",
        "a Python class implementing an LRU cache", "a bash script that backs up a directory with rotation"]
prompts = [f"{t}について、日本語で詳しく説明してください。" for t in topics_ja] + \
          [f"Write a detailed explanation of {t}." for t in topics_en] + [f"Write {c}. Code only." for c in code]
cnt = collections.Counter()
for p in prompts:
    body = {"model": "x", "messages": [{"role": "user", "content": p}], "max_tokens": 600, "temperature": 0, "top_k": 1,
            "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    txt = json.loads(urllib.request.urlopen(req, timeout=1800).read())["choices"][0]["message"]["content"]
    req = urllib.request.Request(base + "/tokenize", json.dumps({"content": txt}).encode(), {"Content-Type": "application/json"})
    toks = json.loads(urllib.request.urlopen(req).read())["tokens"]
    cnt.update(toks)
    print(len(toks), p[:30], file=sys.stderr)
json.dump(dict(cnt), open(out, "w"))
