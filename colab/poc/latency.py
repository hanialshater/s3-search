"""Serial latency of warm search, including request construction and response parsing."""

import json
import random
from pathlib import Path
from time import perf_counter_ns

import numpy as np

from colab import matched
from colab.sira_bench import request


def measure(engine, url, base, fit, doc, extra, rounds, generate=None):
    rng = random.Random(481)
    rows = []
    for trial in range(rounds):
        jobs = [(r, mode) for r in fit for mode in ("original", "cached")]
        if generate and trial == 0:
            jobs.extend((r, "live") for r in fit)
        rng.shuffle(jobs)
        for row, mode in jobs:
            q = row.query
            start = perf_counter_ns()
            tokens = None
            if mode == "live":
                terms, tokens = generate(q)
            else:
                terms = extra[q] if mode == "cached" else ""
            ready = perf_counter_ns()
            body = request(base, q, doc, terms, 0.3, 0.1)
            data = json.loads(matched.fb._post(url, json.dumps(body).encode())[0])
            end = perf_counter_ns()
            if data.get("timed_out") or data.get("_shards", {}).get("failed") or "hits" not in data:
                raise RuntimeError(data)
            rows.append(
                dict(
                    query_id=int(row.query_id),
                    mode=mode,
                    trial=trial,
                    expansion_ms=(ready - start) / 1e6,
                    search_ms=(end - ready) / 1e6,
                    total_ms=(end - start) / 1e6,
                    tokens=tokens,
                    terms=terms,
                )
            )
    out = Path("results/poc")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{engine}-doc{int(doc)}-latency.json").write_text(json.dumps(rows))
    for mode in sorted({r["mode"] for r in rows}):
        times = [r["total_ms"] for r in rows if r["mode"] == mode]
        print(engine, doc, mode, len(times), np.percentile(times, [50, 95, 99]), flush=True)
