# Reduced-vocabulary DSpark draft

The DSpark draft reads the target's whole lm head (201024 rows, 492 MB Q8_0) and its Markov projection (200058 rows,
102 MB BF16, once per block token) every step. A draft only proposes tokens; the verify decides them, so the output does
not change when the draft drafts from fewer rows. `dspark-sub40k.gguf` is the draft with:

- `markov_w2.weight` / `.bias` cut to 40960 rows,
- `output.weight`: those rows of the target lm head (bytes copied, nothing requantized),
- `d2t`: draft row -> target token id (the DFlash loader and `build_logits` already handle it).

The rows are every token of greedy outputs of the corpus prompts (`corpus_prompts*.json`, 92 prompts, none of the
evaluation prompts), the special tokens (ids >= 200000), then wikitext-2 train tokens by frequency.

## Rebuild

Inputs, from [unsloth/Inkling-2-Mini-GGUF](https://huggingface.co/unsloth/Inkling-2-Mini-GGUF) (`Mainline_Support/`):

| file | sha256 |
|---|---|
| `Inkling-2-Mini-UD-Q4_K_XL.gguf` | `e64276656f072e9b2197a61723667cbdb71da66a716ffd966e572c21088f3cd3` |
| `dspark-Inkling-2-Mini-Q8_0.gguf` | `3da00cf7c31bbe5662b3c0d373ecf782d74d32ef43990acc158ce60c2add72e0` |

`draft_vocab_40k.json` is committed, so the draft is one command (Python with `pip install gguf numpy`; tested with
gguf 0.19.0, numpy 2.2.6):

```
python3 draft_subset.py dspark-Inkling-2-Mini-Q8_0.gguf Inkling-2-Mini-UD-Q4_K_XL.gguf draft_vocab_40k.json dspark-sub40k.gguf
sha256sum dspark-sub40k.gguf   # 41ddcdaf0b6009021a4a8f5ec973ef0ed6715798d38aa7aafc4f938835c06c06
```

The vocabulary itself rebuilds from the committed corpus outputs (`corpus.json`, `corpus2.json`; `heldout.json` is only
for the coverage print) and the wikitext-2 train split tokenized by the target (tokenization needs no GPU):

```
llama-tokenize -m Inkling-2-Mini-UD-Q4_K_XL.gguf -f wikitext-2-raw/wiki.train.raw --ids --log-disable --no-bos | tail -1 > wt.ids
mkdir out && cd out && python3 ../vocab_build.py ../wt.ids   # out/draft_vocab_40k.json == ../draft_vocab_40k.json
```

Both steps were rerun from a clean venv and reproduce the committed ids and the sha256 above byte for byte.
`corpus_gen.py` generated the corpus outputs (greedy, server on 8191 with the full draft); greedy outputs depend on the
build and the GPU, so a regenerated corpus can differ in a few tokens and then gives a slightly different vocabulary.

## Use

Point `model-draft` at the new file; nothing else changes. Tested on
[ngc-shj/llama.cpp `arch/inkling2`](https://github.com/ngc-shj/llama.cpp/tree/arch/inkling2) (73c515938), where the
greedy outputs match the full draft token for token. Other builds need DSpark with the `d2t` path.
