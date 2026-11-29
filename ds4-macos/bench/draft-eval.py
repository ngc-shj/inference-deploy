#!/usr/bin/env python3
"""Offline evaluation of draft sources over a recorded greedy token trace.

    draft-eval.py TRACE [TRACE...] [--fixed MS] [--slope MS] [--single MS]

A trace is a text file of whitespace-separated token ids: the prompt, a line
with a single '|', then the generated ids. Generation is replayed the way the
executor runs it: at each step the pending token is known, a source drafts a
tree from the text before it, the tree is accepted as deep as it agrees with the
recorded continuation, and that many tokens are committed.

Each source is priced with a block cost T(N) = fixed + slope * N for N nodes and
compared against single steps at --single ms. A source is only worth running if
tokens committed per block over T(N) beats 1 / single.
"""
import argparse
import collections
import sys


def read_trace(path):
    prompt, gen, seen_bar = [], [], False
    for tok in open(path).read().split():
        if tok == "|":
            seen_bar = True
            continue
        (gen if seen_bar else prompt).append(int(tok))
    return prompt, gen


# A tree is a list of (token, parent); node 0 is the pending token, parent -1.

def ngram_tree(ctx, pending, max_nodes, max_depth, max_chains, min_match=1):
    """The executor's source: every earlier place the last few tokens occurred,
    longest suffix first, most recent first, merged into one tree."""
    tree = [(pending, -1)]
    depth = [0]
    chains = 0
    strength = 0
    n = len(ctx)
    for want in range(4, min_match - 1, -1):
        if len(tree) >= max_nodes or chains >= max_chains:
            break
        if want - 1 > n:
            continue
        found = 0
        for j in range(n - 1, want - 2, -1):
            if len(tree) >= max_nodes or found >= 8 or chains >= max_chains:
                break
            if ctx[j] != pending:
                continue
            if any(ctx[j - t] != ctx[n - t] for t in range(1, want)):
                continue
            if j + 1 >= n:
                continue
            found += 1
            chains += 1
            strength = strength or want
            at = 0
            for f in range(j + 1, n):
                if depth[at] + 1 >= max_depth:
                    break
                child = next((c for c in range(1, len(tree))
                              if tree[c][1] == at and tree[c][0] == ctx[f]), None)
                if child is None:
                    if len(tree) >= max_nodes:
                        break
                    tree.append((ctx[f], at))
                    depth.append(depth[at] + 1)
                    child = len(tree) - 1
                at = child
    return tree, strength


class SuffixIndex:
    """Continuations of every suffix of length 1..L seen so far, with counts:
    the most frequent continuation of the longest matching suffix drafts."""

    def __init__(self, max_len=6):
        self.max_len = max_len
        self.next = collections.defaultdict(collections.Counter)

    def add(self, ctx, upto):
        # ctx[:upto] is known; record what followed each suffix ending at upto-1.
        if upto < 1 or upto >= len(ctx):
            return
        for L in range(1, self.max_len + 1):
            if upto - L < 0:
                break
            self.next[tuple(ctx[upto - L:upto])][ctx[upto]] += 1

    def chain(self, ctx, pending, k, min_count=1):
        """A linear chain: repeatedly the most frequent continuation of the
        longest suffix that has one."""
        seq = list(ctx) + [pending]
        out = [(pending, -1)]
        strength = 0
        while len(out) < k:
            best = None
            for L in range(self.max_len, 0, -1):
                key = tuple(seq[-L:])
                if key in self.next:
                    tok, cnt = self.next[key].most_common(1)[0]
                    if cnt >= min_count:
                        best = tok
                        strength = strength or L
                    break
            if best is None:
                break
            out.append((best, len(out) - 1))
            seq.append(best)
        return out, strength


def accept(tree, truth):
    """How many nodes of the tree the recorded continuation walks: node 0
    always, then a child whose token is the next recorded token."""
    cur, d = 0, 1
    while d < len(truth) + 1:
        nxt = next((c for c in range(1, len(tree))
                    if tree[c][1] == cur and tree[c][0] == truth[d - 1]), None)
        if nxt is None:
            break
        cur, d = nxt, d + 1
    return d


def run(prompt, gen, source, args):
    full = prompt + gen
    idx = SuffixIndex() if source.startswith("trie") else None
    if idx:
        for i in range(1, len(prompt)):
            idx.add(full, i)
    p = 0                       # gen[p] is the pending token
    blocks = singles = committed = nodes = 0
    wall = 0.0
    hist = collections.Counter()
    while p < len(gen):
        ctx = full[:len(prompt) + p]
        pending = gen[p]
        kind, k = source.split(":")
        k = int(k)
        if kind == "tree":
            tree, strength = ngram_tree(ctx, pending, 8, k, 8)
        elif kind == "chain":
            tree, strength = ngram_tree(ctx, pending, k, k, 1)
        elif kind == "chain2":           # the chain only if the suffix match is 2+ long
            tree, strength = ngram_tree(ctx, pending, k, k, 1, min_match=2)
        elif kind == "trie":
            tree, strength = idx.chain(ctx, pending, k)
        elif kind == "trie2":            # continuation seen at least twice
            tree, strength = idx.chain(ctx, pending, k, min_count=2)
        else:
            raise SystemExit("unknown source " + source)
        truth = gen[p + 1:p + len(tree)]
        if len(tree) == 1:
            got = 1
            singles += 1
            wall += args.single
        else:
            got = accept(tree, truth)
            blocks += 1
            nodes += len(tree)
            wall += args.fixed + args.slope * len(tree)
            hist[got] += 1
        got = min(got, len(gen) - p)
        committed += got
        if idx:
            for i in range(len(prompt) + p, len(prompt) + p + got):
                idx.add(full, i)
        p += got
    return {
        "blocks": blocks, "singles": singles, "committed": committed,
        "nodes_per_block": nodes / blocks if blocks else 0.0,
        "commit_per_block": (committed - singles) / blocks if blocks else 0.0,
        "ms_per_token": wall / committed if committed else 0.0,
        "hist": hist,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--fixed", type=float, required=True, help="block cost at 0 nodes, ms")
    ap.add_argument("--slope", type=float, required=True, help="block cost a node, ms")
    ap.add_argument("--single", type=float, required=True, help="single step, ms")
    ap.add_argument("--sources", default="tree:8,chain:8,chain:16,chain:32,chain2:8,"
                                         "trie:8,trie:16,trie:32,trie2:8")
    args = ap.parse_args()
    for src in args.sources.split(","):
        tot = collections.Counter()
        hist = collections.Counter()
        for path in args.traces:
            prompt, gen = read_trace(path)
            r = run(prompt, gen, src, args)
            for key in ("blocks", "singles", "committed"):
                tot[key] += r[key]
            tot["nodes"] += r["nodes_per_block"] * r["blocks"]
            tot["wall"] += r["ms_per_token"] * r["committed"]
            hist.update(r["hist"])
        b = tot["blocks"]
        spec_committed = sum(d * c for d, c in hist.items())
        ms = tot["wall"] / tot["committed"] if tot["committed"] else 0.0
        print(f"{src:10s} blocks {b:5d} singles {tot['singles']:5d} "
              f"nodes/block {tot['nodes'] / b if b else 0:5.2f} "
              f"commit/block {spec_committed / b if b else 0:5.2f} "
              f"ms/token {ms:6.1f} ({1000 / ms if ms else 0:5.1f} tok/s) "
              f"depth hist {dict(sorted(hist.items()))}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
