# Qwen4-35B-A3B MTP draft vocabulary

`draft-vocab.txt` keeps 98,560 of the 248,320 token ids for the MTP draft head of Qwen4-35B-A3B
(`LLAMA_DRAFT_VOCAB=<file>`, in the `metal/arch/qwen4exp` branch of the llama.cpp fork, not in Homebrew's build). A
draft only has to rank the likely tokens and the verify keeps the output exact, so the head reads 40% of its rows:
the draft graph goes from 1.96 to 1.73 ms with the acceptance unchanged (English code 0.819, Japanese prose 0.512,
z1mn, UD-Q6_K_XL, `--spec-type draft-mtp --spec-draft-n-max 2 -bs`). A subset of the lowest ids alone loses the
Japanese tokens (acceptance 0.512 -> 0.26 at 64k).

Rebuild it for another tokenizer or text mix:

```bash
python3 gen_counts.py http://localhost:8080 counts.json          # token counts of greedy outputs (ja, en, code)
llama-tokenize -m model.gguf -f wiki.test.raw --ids --log-disable --no-bos | tail -1 > corpus_ids.json
python3 build_vocab.py model.gguf counts.json corpus_ids.json > draft-vocab.txt
```
