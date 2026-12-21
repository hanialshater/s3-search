"""Measure title-only BM25 on the same ESCI sample using S3's serving engine."""

import json
import os
import random
import tempfile
import time
from pathlib import Path
from colab import matched
from colab.assistant.decider import ROOT, prepare
from colab.assistant.rerank import load
from referee import loader


def main():
    fb = matched.fb
    fb.K = 100
    assert fb.opt("engine-request", "") == "referee/requests/title-only.json"
    assert json.loads(fb.opt("engine-bm25", "{}")) == {
        "k1": 1.2,
        "b": {"product_title": 0.75},
    }
    runs, queries, _, _ = load(prepare())
    order = sorted(runs)
    random.Random(42).shuffle(order)
    with tempfile.TemporaryDirectory() as work:
        fb.WORK = Path(work)
        fb.LOG = str(fb.WORK / "server.log")
        fb.SERVE_DIR = fb.WORK / "serve"
        proc, url, base, _ = fb.engine_target(
            loader.load_dataset("esci-sample"),
            sorted(os.sched_getaffinity(0))[1:],
            "cpu",
        )
        try:
            with (ROOT / "title.jsonl").open("w") as out:
                for i, k in enumerate(order[:5] + order):
                    start = time.perf_counter()
                    data = json.loads(
                        fb._post(url, json.dumps(base(queries[k])).encode())[0]
                    )
                    ids = [str(h["_id"]) for h in fb.hits_of(data)]
                    elapsed = time.perf_counter() - start
                    assert not data.get("timed_out") and not data.get(
                        "_shards", {}
                    ).get("failed")
                    assert len(ids) == len(set(ids)) <= 100
                    if i >= 5:
                        print(
                            json.dumps(dict(id=k, seconds=elapsed, ids=ids)), file=out
                        )
        finally:
            fb.stop(proc)


if __name__ == "__main__":
    main()
