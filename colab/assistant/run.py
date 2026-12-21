"""Frozen, query-only expansion using the original corpus and the existing scoring code."""

import hashlib
import json
import os
import sys
from pathlib import Path

from colab import reproduce as rep

ROOT = Path(__file__).parent
OUT = Path("results/assistant")


def run(name, engine):
    OUT.mkdir(exist_ok=True, parents=True)
    docs, queries, _, labels, ds = rep.dataset(name)
    proposed = {}
    for line in (ROOT / f"{name}.tsv").read_text().splitlines():
        ident, digest, text = line.split("\t")
        key = int(ident) if ds is not None else ident
        assert hashlib.sha256(queries[key].encode()).hexdigest()[:16] == digest
        assert key not in proposed and text.strip()
        proposed[key] = text.split()
    assert proposed.keys() == labels.keys()
    if engine != "bm25x":
        from colab.poc.run import production

        assert name == "esci" and engine in ("s3", "opensearch")
        os.environ["SIRA_REPORT_DIR"] = str(OUT)
        production(
            ds, dict.fromkeys(docs, []), {queries[k]: v for k, v in proposed.items()}, engine, query_only=True
        )
        return
    n = 2 if name == "esci" else 1
    ix = rep.index(docs, n)
    terms = {}
    for q in labels:
        kept, _ = ix.filter_query_expansion(queries[q], proposed[q], int(0.05 * len(docs)))
        terms[q] = " ".join(t for p in kept for t in ix.tokenize(p))
    result = {
        "baseline": rep.score(ix, docs, queries, labels),
        "query": rep.score(ix, docs, queries, labels, list(terms.values())),
    }
    print(
        name,
        len(docs),
        len(labels),
        sum(map(bool, terms.values())),
        result["baseline"]["mean"],
        result["query"]["mean"],
    )
    (OUT / f"{name}.json").write_text(json.dumps(result))
    (OUT / f"{name}-terms.json").write_text(json.dumps(terms))


if __name__ == "__main__":
    run(*sys.argv[1:])
