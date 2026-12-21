"""Combine frozen top-100 lists, sharing a single Qwen score per query-product pair."""

import json
import sys
from pathlib import Path
from colab.assistant.rerank import score

OUT = Path("results/dense")
LEXICAL = ("bm25", "expanded")
DENSE = ("denseon", "bge", "qwenemb")


def read(name):
    rows = json.loads((OUT / f"{name}.json").read_text())
    assert len(rows) == 240 and all(len(set(r)) == len(r) <= 100 for r in rows.values())
    return rows


def rrf(left, right):
    scores = {}
    for ids in (left, right):
        for i, k in enumerate(ids, 1):
            scores[k] = scores.get(k, 0) + 1 / (60 + i)
    return sorted(scores, key=scores.get, reverse=True)[:100]


def pools():
    runs = {k: read(k) for k in LEXICAL + DENSE}
    for l in LEXICAL:
        for d in DENSE:
            runs[l + "+" + d] = {q: rrf(runs[l][q], runs[d][q]) for q in runs[l]}
    return runs


def cached(path):
    out = {}
    if path.exists():
        for row in map(json.loads, path.read_text().splitlines()):
            q = str(row["id"])
            out.setdefault(q, {}).update(row["scores"])
    return out


def complete(model=None):
    runs = pools()
    old = cached(OUT / "qwen.jsonl")
    path = OUT / "extra.jsonl"
    for q, s in cached(path).items():
        old.setdefault(q, {}).update(s)
    missing = {}
    for q in runs["bm25"]:
        needed = dict.fromkeys(p for run in runs.values() for p in run[q][:20])
        missing[q] = [p for p in needed if p not in old.get(q, {})]
    print(sum(map(len, missing.values())), "additional pairs", flush=True)
    file = OUT / "pending.json"
    file.write_text(json.dumps(missing))
    if any(missing.values()):
        score(file, path, model, append=True)


if __name__ == "__main__":
    from colab.assistant.rerank import MODEL

    complete(sys.argv[1] if len(sys.argv) > 1 else MODEL)
