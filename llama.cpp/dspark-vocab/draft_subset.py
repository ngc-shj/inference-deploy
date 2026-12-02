# a reduced-vocabulary DSpark draft: the draft as it is, with markov_w2 (and its bias) cut to the rows of a token set,
# the rows of the target lm head for that set as the draft output, and d2t (draft row -> target token id); bytes are
# copied, nothing is requantized. usage: draft_subset.py draft.gguf target.gguf ids.json out.gguf
import sys, json, numpy as np
sys.path.insert(0, "/home/shoji_noguchi/src/llama-layers/gguf-py")
import gguf

draft, target, ids_path, out = sys.argv[1:5]
S = np.array(sorted(set(json.load(open(ids_path)))), dtype=np.int64)
rd, rt = gguf.GGUFReader(draft), gguf.GGUFReader(target)
arch = rd.fields[gguf.Keys.General.ARCHITECTURE].contents()
w = gguf.GGUFWriter(out, arch=arch)
for field in rd.fields.values():
    if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
        continue
    vt = field.types[0]; st = field.types[-1] if vt == gguf.GGUFValueType.ARRAY else None
    w.add_key_value(field.name, field.contents(), vt, sub_type=st)

def rows(t, sel):
    d = t.data
    return np.ascontiguousarray(d.reshape(d.shape[0], -1)[sel] if d.ndim > 1 else d[sel])

tensors = []
n_vocab_draft = None
for t in rd.tensors:
    if t.name in ("markov_w2.weight", "markov_w2.bias"):
        n_vocab_draft = t.data.shape[0]
        assert S.max() < n_vocab_draft, "token id past the draft vocabulary"
        tensors.append((t.name, rows(t, S), t.tensor_type))
    else:
        tensors.append((t.name, t.data, t.tensor_type))
to = next(t for t in rt.tensors if t.name == "output.weight")
tensors.append(("output.weight", rows(to, S), to.tensor_type))
tensors.append(("d2t", S, gguf.GGMLQuantizationType.I64))
for name, data, tt in tensors:
    w.add_tensor_info(name, data.shape, data.dtype, data.nbytes, tt)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_ti_data_to_file()
for name, data, tt in tensors:
    w.write_tensor_data(data)
w.close()
print("draft vocabulary %d rows of %d; output %.1f MB, markov_w2 %.1f MB" % (len(S), n_vocab_draft,
      tensors[-2][1].nbytes/1e6, next(d for n, d, _ in tensors if n == "markov_w2.weight").nbytes/1e6))
