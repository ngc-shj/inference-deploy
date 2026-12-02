# draft vocabularies from the corpora: every token of the corpus outputs and prompts, the special tokens, then wikitext by
# frequency up to N; coverage of the held-out outputs (and with their prompts).
# usage: vocab_build.py wikitext.ids  -> draft_vocab_{32,40,48}k.json in the current directory
import json, collections, os, sys
here = os.path.dirname(os.path.abspath(__file__)) + "/"
C = json.load(open(here + "corpus.json")) + json.load(open(here + "corpus2.json"))
H = json.load(open(here + "heldout.json"))
cw = collections.Counter(json.load(open(sys.argv[1])))
co = collections.Counter(t for x in C for t in x["o"]); cp = set(t for x in C for t in x["p"])
print("corpus output tokens", sum(co.values()), "distinct", len(co))
base = set(co) | cp | set(range(200000, 200058))
print("base rows", len(base))
for N in (32768, 40960, 49152):
    S = set(base)
    for t, _ in cw.most_common():
        if len(S) >= N: break
        S.add(t)
    row = []
    for k, v in H.items():
        o, p = v["o"], set(v["p"])
        row.append("%s %.1f/%.1f" % (k, 100*sum(t in S for t in o)/len(o), 100*sum(t in S or t in p for t in o)/len(o)))
    print("N %5d (%d): %s" % (N, len(S), "  ".join(row)))
    json.dump(sorted(S), open("draft_vocab_%dk.json" % (N // 1024), "w"))
