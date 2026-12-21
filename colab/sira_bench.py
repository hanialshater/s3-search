"""One catalogue, two independent indexes per engine and a 2x2 expansion experiment."""

import copy
import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

from colab import fair_bench as fb, matched, matched_report, sira
from referee import loader


def request(base, text, doc, extra, weight, field_weight):
    body = base(text)
    original = body["query"]
    if doc:
        mm = original["multi_match"]
        mm["fields"] = [*mm["fields"], f"{sira.FIELD}^{field_weight}"]
    if extra:
        expansion = {"multi_match": {**original["multi_match"], "query": extra, "boost": weight}}
        body["query"] = {"bool": {"should": [original, expansion], "minimum_should_match": 1}}
    return body


def paired(a, b):
    # Positive means treatment won. Resample query IDs, keeping the pair together.
    if a.keys() != b.keys():
        raise ValueError("unpaired runs")
    values = np.array(
        [
            b[q]["ndcg@10"] - a[q]["ndcg@10"]
            for q in a
            if a[q]["ndcg@10"] is not None and b[q]["ndcg@10"] is not None
        ]
    )
    if not len(values):
        raise ValueError("no evaluable queries")
    low, high = matched_report.interval(
        {"quality": {"per_query": b}}, {"quality": {"per_query": a}}, "ndcg@10"
    )
    return dict(
        delta=float(values.mean()),
        low=low,
        high=high,
        wins=int((values > 0).sum()),
        losses=int((values < 0).sum()),
        pairs=len(values),
    )


def measure(ds, url, body, client, repeats, sla):
    bodies = [json.dumps(body(t)).encode() for t in ds.test_queries["query"]]
    for b in bodies[:100]:
        fb._post(url, b)
    scores, digest = matched.quality(
        ds, url, body, ds.fit.query_id.nunique(), recall_ks=sorted({10, min(100, fb.K), fb.K})
    )
    runs, capacity = [], None
    for rate in fb.RATES:
        for rep in range(repeats):
            r = fb.load(url, bodies, rate, fb.DURATION, client)
            for i, count, *_ in r["samples"]:
                data = json.loads((fb.WORK / f"{int(rate)}-{i}.json").read_bytes())
                if count > fb.K or data.get("timed_out") or data.get("_shards", {}).get("failed"):
                    raise RuntimeError("partial response")
            for k in ("records", "samples"):
                r.pop(k, None)
            r["pass"] = matched.passed(r, sla) and r["sent"] == int(rate * fb.DURATION)
            runs.append(r)
            if not r["pass"]:
                break
        if not r["pass"]:
            break
        capacity = rate
    return dict(quality=scores, digest=digest, runs=runs, passing_qps=capacity)


def bench(ds, aliases, queries, cfg, out):
    cpus = sorted(os.sched_getaffinity(0))
    cut = min(4, max(1, len(cpus) // 3))
    client, server = cpus[:cut], cpus[cut:]
    if not server or fb.K < 10 or fb.RATES != sorted(set(fb.RATES)) or min(fb.RATES) <= 0:
        raise ValueError("need two CPUs, depth >=10 and increasing positive rates")
    fb.ACCEPT_ENCODING = "identity"
    fb.OS_HOME = Path(cfg.get("os_home", fb.OS_HOME)).resolve()
    if fb.CLIENT == "native":
        fb.build_loadgen()
    results, rows = {}, []
    for engine in ("s3", "opensearch"):
        for doc in (False, True):
            index = copy.copy(ds)
            if doc:
                index.catalogue = ds.catalogue.assign(**{sira.FIELD: aliases})
                index.mapping = copy.deepcopy(ds.mapping)
                index.mapping["properties"][sira.FIELD] = {"type": "text", "analyzer": "s3_english"}
            with tempfile.TemporaryDirectory() as work:
                fb.WORK = Path(work)
                fb.SAMPLES = work
                fb.SERVE_DIR = fb.WORK / "serve"
                fb.LOG = str(out / f"{engine}-{int(doc)}.log")
                start = time.perf_counter()
                if engine == "s3":
                    proc, url, base, _ = fb.engine_target(index, server, cfg["device"])
                else:
                    proc, url, base = matched.os_target(index, server, "cross")
                setup = time.perf_counter() - start
                try:
                    for expand in (False, True):
                        arm = ("document", "both")[expand] if doc else ("baseline", "query")[expand]
                        name = f"{engine}-{arm}"
                        extras = queries[doc] if expand else {}

                        def body(q):
                            return request(
                                base, q, doc, extras.get(q, ""), cfg["weight"], cfg["field_weight"]
                            )

                        result = measure(ds, url, body, client, cfg["repeats"], cfg["sla"])
                        results[name] = result["quality"]["per_query"]
                        delta = paired(results[engine + "-baseline"], results[name])
                        cross = (
                            paired(results["opensearch-" + arm], results["s3-" + arm])
                            if engine == "opensearch"
                            else None
                        )
                        result.update(
                            engine=engine,
                            arm=arm,
                            delta_vs_baseline=delta,
                            s3_minus_os=cross,
                            setup_s=setup,
                            client=client,
                            server=server,
                            depth=fb.K,
                        )
                        (out / (name + ".json")).write_text(json.dumps(result, indent=1))
                        first = [r for r in result["runs"] if r["target_qps"] == fb.RATES[0]]
                        row = dict(
                            engine=engine,
                            arm=arm,
                            **result["quality"]["mean"],
                            **delta,
                            passing_qps=result["passing_qps"],
                            offered=fb.RATES[0],
                            achieved=np.median([r["achieved_qps"] for r in first]),
                            **{
                                p: np.median([r["latency_ms"][p] or np.nan for r in first])
                                for p in ("p50", "p99")
                            },
                            first_pass=all(r["pass"] for r in first),
                        )
                        print(name, row, flush=True)
                        rows.append(row)
                        pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
                finally:
                    fb.stop(proc)


def main():
    out = Path(sys.argv[2]).resolve()
    cfg = json.loads((out / "config.json").read_text())
    ds = sira.dataset(cfg["n"], cfg["subset"], cfg["trace"])
    cache = out / "cache.jsonl"
    model, rev = cfg["model"], cfg["revision"]
    if cfg["batch"] < 1 or not 0 < cfg["tau"] <= 1:
        raise ValueError("invalid batch size or document frequency limit")
    if sys.argv[1] == "generate":
        sira.generate(ds, cache, model, rev, cfg["batch"], cfg["device"], cfg["singles"])
        return
    if sys.argv[1] != "run" or min(cfg["repeats"], fb.DURATION, cfg["weight"], cfg["field_weight"]) <= 0:
        raise ValueError("expected run with positive settings")
    aliases, queries, used = sira.ground(ds, sira.read_cache(cache), model, rev, cfg["tau"])
    fit = ds.fit["query"].unique()
    single = [r["seconds"] * 1000 for r in used if r["kind"] == "query" and r["batch"] == 1]
    info = dict(
        products=len(ds.catalogue),
        fit=len(fit),
        trace=len(ds.test_queries),
        revision=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        flags=sys.argv[3:],
        cache_sha256=hashlib.sha256(cache.read_bytes()).hexdigest(),
        expanded_products=sum(map(bool, aliases)),
        expanded_fit=[sum(bool(q[t]) for t in fit) for q in queries],
        expanded_trace=[sum(bool(q[t]) for t in ds.test_queries["query"]) for q in queries],
        single_query_ms=single,
        generation_s={
            kind: sum(r["seconds"] for r in used if r["kind"] == kind) for kind in ("query", "doc")
        },
    )
    print(info, flush=True)
    (out / "generation.json").write_text(json.dumps(info, indent=1))
    (out / "queries.json").write_text(json.dumps(queries, indent=1))
    pd.DataFrame({"id": ds.catalogue.product_id, "aliases": aliases}).to_csv(out / "aliases.csv", index=False)
    bench(ds, aliases, queries, cfg, out)


if __name__ == "__main__":
    main()
