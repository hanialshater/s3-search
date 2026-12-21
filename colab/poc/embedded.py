"""Decode the assistant-authored notebook data without a generation service."""

import json
import re
from pathlib import Path

from referee import loader


def load(path):
    bundle = json.loads(Path(path).read_text())
    ds = loader.load_dataset("esci-sample")
    chosen = ds.fit.drop_duplicates("query_id").sort_values("query_id").sample(frac=1, random_state=481)
    chosen = chosen.iloc[24:264]
    if chosen.query_id.tolist() != bundle["ids"]:
        raise ValueError("Unexpected ESCI sample or query order")
    ds.fit = ds.fit[ds.fit.query_id.isin(chosen.query_id)]
    ds.test_queries = ds.test_queries.iloc[:0]
    queries = dict(zip(chosen["query"], bundle["queries"], strict=True))
    if len(queries) != 240:
        raise ValueError("Expected 240 distinct queries")
    rules = {key: (i, alias) for i, (key, alias) in enumerate(bundle["rules"])}
    overrides = bundle["products"]
    docs = {}
    for pid, title in ds.catalogue[["product_id", "product_title"]].fillna("").itertuples(index=False):
        words = re.findall("[a-z]+", title.lower())
        keys = set(words) | {a + " " + b for a, b in zip(words, words[1:])}
        matched = sorted(rules[k] for k in keys if k in rules)
        docs[pid] = overrides.get(pid, list(dict.fromkeys(alias for _, alias in matched)))
    if not overrides.keys() <= docs.keys() or len(docs) != 48639:
        raise ValueError("Unexpected ESCI products")
    return ds, docs, queries


def audit(path, out):
    """Export the raw phrase proposals and the actual production-engine terms."""
    from colab import sira

    ds, docs, queries = load(path)
    overrides = json.loads(Path(path).read_text())["products"]
    cache = {
        sira.key("poc", "1", kind, text): {"raw": ", ".join((queries if kind == "query" else docs)[ident])}
        for kind, ident, text in sira.inputs(ds)
    }
    aliases, extra, _ = sira.ground(ds, cache, "poc", "1", 0.10)
    products = ds.catalogue[["product_id"]].copy()
    products["source"] = [
        "individual" if p in overrides else "rule" if docs[p] else "none" for p in products.product_id
    ]
    products["proposed"] = [" | ".join(docs[p]) for p in products.product_id]
    products["indexed"] = aliases
    products.to_csv(out / "products.csv", index=False)
    rows = ds.fit.drop_duplicates("query_id")[["query_id", "query"]].copy()
    rows["proposed"] = [" | ".join(queries[q]) for q in rows["query"]]
    rows["original_index"] = rows["query"].map(extra[0])
    rows["enriched_index"] = rows["query"].map(extra[1])
    rows.to_csv(out / "queries.csv", index=False)
    print("Nonempty product proposals and filtered aliases", sum(map(bool, docs.values())), sum(map(bool, aliases)))
    print("Nonempty query proposals and filtered terms by index", sum(map(bool, queries.values())),
          [sum(map(bool, terms.values())) for terms in extra])


if __name__ == "__main__":
    import sys

    audit(sys.argv[1], Path(sys.argv[2]))
