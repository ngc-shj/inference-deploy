# the draft vocabulary of the Qwen4-35B-A3B MTP head (LLAMA_DRAFT_VOCAB): the token ids below 65536, every token with
# kana, the CJK tokens below 120000, and the tokens seen in model outputs (gen_counts.py) and a text corpus, padded to
# a multiple of 64 rows.
#   python3 build_vocab.py <model.gguf> <counts.json> <corpus_ids.json> > draft-vocab.txt
# corpus_ids.json: the ids of a text, e.g. `llama-tokenize -m <model> -f wiki.test.raw --ids --log-disable --no-bos`
import json, re, struct, sys

def gguf_tokens(fn):
    def rd(f, fmt): return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
    def rs(f): return f.read(rd(f, 'Q'))
    def skip(f, t):
        sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        if t in sz: f.read(sz[t])
        elif t == 8: rs(f)
        elif t == 9:
            et = rd(f, 'I')
            for _ in range(rd(f, 'Q')): skip(f, et)
    with open(fn, 'rb') as f:
        assert f.read(4) == b'GGUF'
        rd(f, 'I'); rd(f, 'Q'); nkv = rd(f, 'Q')
        for _ in range(nkv):
            k = rs(f).decode(); t = rd(f, 'I')
            if k == 'tokenizer.ggml.tokens':
                rd(f, 'I')
                return [rs(f).decode('utf-8', 'replace') for _ in range(rd(f, 'Q'))]
            skip(f, t)

# byte-level BPE pieces to text
bs = list(range(ord('!'), ord('~') + 1)) + list(range(ord('¡'), ord('¬') + 1)) + list(range(ord('®'), ord('ÿ') + 1))
cs = bs[:]; n = 0
for b in range(256):
    if b not in bs: bs.append(b); cs.append(256 + n); n += 1
dec = {chr(c): b for b, c in zip(bs, cs)}
def text(t):
    try: return bytes(dec[c] for c in t).decode('utf-8')
    except Exception: return None

toks = gguf_tokens(sys.argv[1])
n_vocab = len(toks)
txt = [text(t) for t in toks]
kana = {i for i, t in enumerate(txt) if t and re.search('[぀-ヿ]', t)}
cjk  = {i for i, t in enumerate(txt) if t and re.search('[぀-ヿ㐀-䶿一-鿿＀-￯　-〿]', t)}
seen = {int(k) for k in json.load(open(sys.argv[2]))} | set(json.load(open(sys.argv[3])))

ids = set(range(65536)) | kana | {i for i in cjk if i < 120000} | seen
pad = [i for i in range(n_vocab) if i not in ids][:(-len(ids)) % 64]
for i in sorted(ids | set(pad)):
    print(i)
