"""Frozen or locally generated expansions on the full ESCI sample."""

import copy
import json
import os
import re
import sys
import tempfile
from pathlib import Path

from colab import matched, sira
from colab.sira_bench import paired, request
from referee import loader, metrics

ROOT = Path(__file__).parent
DEPTH = 100
ARMS = ("baseline", "query", "document", "both")


def data():
    if path := os.getenv("SIRA_EMBEDDED"):
        from colab.poc.embedded import load

        return load(path)
    ds = loader.load_dataset("esci-sample")
    chosen = ds.fit.drop_duplicates("query_id").sort_values("query_id").sample(frac=1, random_state=481)
    chosen = chosen.iloc[24:144]
    ds.fit = ds.fit[ds.fit.query_id.isin(chosen.query_id)]
    ds.test_queries = ds.test_queries.iloc[:0]
    queries = {}
    for i, line in enumerate((ROOT / "queries.txt").read_text().splitlines()):
        num, *phrases = line.split("|")
        assert int(num) == i
        queries[chosen.iloc[i]["query"]] = list(filter(bool, phrases))
    assert len(queries) == 120
    rules = dict(line.split("|") for line in (ROOT / "titles.txt").read_text().splitlines())
    docs = {}
    for pid, title in ds.catalogue[["product_id", "product_title"]].fillna("").itertuples(index=False):
        words = re.findall("[a-z]+", title.lower())
        keys = set(words) | {a + " " + b for a, b in zip(words, words[1:])}
        docs[pid] = list(dict.fromkeys(rules[k] for k in rules if k in keys))
    return ds, docs, queries


def compare(ds, runs, path):
    labels = loader.fit_judgments(ds)
    report = {}
    for arm in runs:
        assert runs[arm].keys() == labels.keys()
        scores = metrics.score_run(runs[arm], labels, recall_ks=(10, 100))
        report[arm] = scores
        change = paired(report["baseline"]["per_query"], scores["per_query"])
        scores["paired"] = change
        print(path, arm, scores["mean"], change, flush=True)
    out = Path(os.getenv("SIRA_REPORT_DIR", "results/poc"))
    out.mkdir(parents=True, exist_ok=True)
    (out / path).write_text(json.dumps(report))


def production(ds, docs, queries, engine, *, query_only=False):
    fb = matched.fb
    fb.K = DEPTH
    cache = {
        sira.key("poc", "1", kind, text): {"raw": ", ".join((queries if kind == "query" else docs)[ident])}
        for kind, ident, text in sira.inputs(ds)
    }
    frequencies = []
    aliases, extra, _ = sira.ground(ds, cache, "poc", "1", 0.10, frequencies=frequencies)
    if query_only:
        out = Path(os.environ["SIRA_REPORT_DIR"])
        (out / f"{engine}-terms.json").write_text(json.dumps({int(r.query_id): extra[0][r.query] for r in ds.fit.itertuples()}))
    print("changed", sum(map(bool, aliases)), [sum(map(bool, x.values())) for x in extra], flush=True)
    runs = {}
    fit = list(ds.fit.drop_duplicates("query_id").itertuples())
    for doc in ((False,) if query_only else (False, True)):
        index = copy.copy(ds)
        if doc:
            index.catalogue = ds.catalogue.assign(search_aliases=aliases)
            index.mapping = copy.deepcopy(ds.mapping)
            index.mapping["properties"][sira.FIELD] = {"type": "text", "analyzer": "s3_english"}
        with tempfile.TemporaryDirectory() as work:
            fb.WORK = Path(work)
            fb.LOG = str(fb.WORK / "server.log")
            fb.SERVE_DIR = fb.WORK / "serve"
            server = sorted(os.sched_getaffinity(0))[1:]
            if engine == "s3":
                proc, url, base, _ = fb.engine_target(index, server, os.getenv("SIRA_DEVICE", "cpu"))
            else:
                fb.OS_HOME = Path(os.environ["OS_HOME"]).resolve()
                proc, url, base = matched.os_target(index, server, "cross")
            try:
                for expand in (False, True):
                    arm = ARMS[2 * doc + expand]
                    runs[arm] = {}
                    for row in fit:
                        q = row.query
                        body = request(base, q, doc, extra[doc][q] if expand else "", 0.3, 0.1)
                        data = json.loads(fb._post(url, json.dumps(body).encode())[0])
                        assert not data.get("timed_out") and not data.get("_shards", {}).get("failed")
                        hits = [str(h["_id"]) for h in fb.hits_of(data)]
                        assert len(hits) == len(set(hits)) <= DEPTH
                        runs[arm][int(row.query_id)] = hits
                    if query_only:
                        suffix = "candidates" if expand else "baseline-candidates"
                        (out / f"{engine}-{suffix}.json").write_text(json.dumps(runs[arm]))
                    print(engine, arm, "done", flush=True)
                from colab.poc.latency import measure

                rounds = int(os.getenv("SIRA_ROUNDS", "0"))
                if rounds:
                    generate = None
                    if os.getenv("SIRA_REV"):
                        from colab.poc.live import live_query

                        generate = live_query(frequencies[doc], 0.10 * len(ds.catalogue))
                    measure(engine, url, base, fit, doc, extra[doc], rounds, generate)
            finally:
                fb.stop(proc)
    compare(ds, runs, engine + ".json")


def reference(ds, docs, queries, order):
    from bm25x import BM25, NGramIndex

    texts = ds.catalogue[sira.FIELDS].fillna("").agg(" ".join, axis=1).tolist()
    ids = list(ds.catalogue.product_id)
    fit = ds.fit.drop_duplicates("query_id")
    qs = list(fit["query"])
    threshold = int(0.05 * len(ids))
    filt = NGramIndex(max_n=order, tokenizer="unicode_stem")
    # Bound temporary per-thread maps when indexing longer phrases.
    for i in range(0, len(texts), 4096):
        filt.add(texts[i : i + 4096])
    items = []
    for i, pid in enumerate(ids):
        if docs[pid]:
            kept, _, _ = filt.filter_candidates(docs[pid], "", [], threshold, order, require_in_vocab=False)
            if kept:
                items.append((i, kept))
    del filt
    ix = BM25(max_n=order, cuda=False)
    print("Indexing", order, flush=True)
    ix.add(texts)
    runs = {}
    for doc in (False, True):
        if doc:
            ix.enrich_batch(items)
        terms = []
        for q in qs:
            kept, _ = ix.filter_query_expansion(q, queries[q], threshold)
            terms.append(" ".join(t for p in kept for t in ix.tokenize(p)))
        print("BM25X", order, len(items), sum(map(bool, terms)), flush=True)
        for expand in (False, True):
            arm = ARMS[2 * doc + expand]
            results = ix.search_with_expansion(qs, terms if expand else [""] * len(qs), DEPTH, 0.5)
            runs[arm] = {int(qid): [str(ids[i]) for i, _ in hits] for qid, hits in zip(fit.query_id, results)}
    compare(ds, runs, f"bm25x-{order}.json")


if __name__ == "__main__":
    target = sys.argv[1]
    inputs = data()
    if os.getenv("SIRA_REV"):
        from colab.poc.live import proposals

        proposals(*inputs, prepare=target == "prepare")
    if target == "prepare":
        assert os.getenv("SIRA_REV")
    elif target in ("s3", "opensearch"):
        production(*inputs, target)
    else:
        reference(*inputs, int(target))
