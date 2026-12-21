"""Generate frozen proposals or force a fresh call to a local llama-server."""

import json
import os
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

from colab import sira

CACHE = Path("results/poc/proposals.jsonl")


def complete(kind, text):
    payload = dict(
        model="local",
        temperature=0,
        max_tokens=24,
        cache_prompt=False,
        messages=[
            dict(role="system", content=sira.PROMPTS[kind] + sira.RULE),
            dict(role="user", content=text),
        ],
    )
    req = urllib.request.Request(
        "http://127.0.0.1:8089/v1/chat/completions",
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        result = json.load(r)
    raw = result["choices"][0]["message"]["content"].strip()
    if not raw:
        raise ValueError(f"No visible output within token budget: {result}")
    return raw, result["usage"]["completion_tokens"]


def live_query(df, limit):
    def generate(q):
        raw, tokens = complete("query", q[:300])
        return sira.candidates(raw, q, df, limit, True), tokens

    return generate


def proposals(ds, docs, queries, prepare):
    revision = os.environ["SIRA_REV"]
    cache = sira.read_cache(CACHE)
    items = {}
    for kind, ident, text in sira.inputs(ds):
        if kind == "doc" and os.environ.get("SIRA_DOCS") != "1":
            continue
        key = sira.key("local", revision, kind, text)
        items.setdefault(key, (kind, text, []))[2].append(ident)

    def infer(key):
        kind, text, _ = items[key]
        start = perf_counter()
        raw, tokens = complete(kind, text)
        return dict(key=key, kind=kind, raw=raw, tokens=tokens, seconds=perf_counter() - start)

    if prepare:
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        for kind, workers in [("doc", 4), ("query", 1)]:
            todo = [k for k in items if k not in cache and items[k][0] == kind]
            print(kind, len(todo), "pending", flush=True)
            with ThreadPoolExecutor(workers) as pool, CACHE.open("a") as out:
                for i, row in enumerate(pool.map(infer, todo), 1):
                    print(json.dumps(row), file=out, flush=True)
                    cache[row["key"]] = row
                    if i % 500 == 0:
                        print(i, "completed", flush=True)
    for k, (kind, _, ids) in items.items():
        phrases = [s.strip() for s in cache[k]["raw"].splitlines()[0].split(",") if s.strip()]
        for ident in ids:
            (docs if kind == "doc" else queries)[ident] = phrases
