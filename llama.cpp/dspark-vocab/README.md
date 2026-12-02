# Reduced-vocabulary DSpark draft

The DSpark draft reads the target's whole lm head (201024 rows, 492 MB Q8_0) and its Markov projection (200058 rows,
102 MB BF16, once per block token) every step. A draft only proposes tokens; the verify decides them, so the output does
not change when the draft drafts from fewer rows. `dspark-sub40k.gguf` is the draft with:

- `markov_w2.weight` / `.bias` cut to 40960 rows,
- `output.weight`: those rows of the target lm head (bytes copied, nothing requantized),
- `d2t`: draft row -> target token id (the DFlash loader and `build_logits` already handle it).

The rows are every token of greedy outputs of the corpus prompts (`corpus_prompts*.json`, 92 prompts, none of the
evaluation prompts), the special tokens (ids >= 200000), then wikitext-2 train tokens by frequency.

```
python3 corpus_gen.py corpus_prompts.json corpus.json      # server on 8191 with the production draft
python3 corpus_gen.py corpus_prompts2.json corpus2.json
python3 vocab_build.py                                       # -> ids per size; draft_vocab_40k.json is the one used
python3 draft_subset.py dspark-Inkling-2-Mini-Q8_0.gguf Inkling-2-Mini-UD-Q4_K_XL.gguf draft_vocab_40k.json dspark-sub40k.gguf
```

The scripts carry the paths of the ul9c work tree; `gguf-py` from the llama.cpp tree and numpy are needed.
