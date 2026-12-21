from copy import deepcopy

import pytest

from colab.matched import passed
from colab.matched_report import compare, regression


def sample():
    return {
        "target": "gpu",
        "dataset": "sample",
        "products": 30,
        "depth": 10,
        "trace": "x",
        "client": [0],
        "server": [1],
        "seconds": 30,
        "repeats": 3,
        "sla": 100,
        "load_client": "aiohttp",
        "digest": "ids",
        "complete": True,
        "capacity": 50,
        "quality": {"per_query": {i: {"ndcg@10": 0.4, "exact_recall@10": 0.7} for i in range(10)}},
        "runs": [{"target_qps": 50, "pass": True, "latency_ms": {"p99": 80}} for _ in range(3)],
    }


def test_latency_gate():
    r = {
        "ok": 200,
        "sent": 200,
        "client_limited": False,
        "latency_ms": {"p99": 100},
        "errors": 0,
        "timeouts": 0,
        "achieved_qps": 50,
        "target_qps": 50,
    }
    assert passed(r, 100)
    for k, v in [("ok", 199), ("errors", 1), ("client_limited", True), ("timeouts", 1), ("achieved_qps", 48)]:
        assert not passed({**r, k: v}, 100)
    assert not passed(r, 99)


def test_compare():
    a = sample()
    b = deepcopy(a)
    assert compare(a, b)["tested_rate_ratio"] == 1
    for v in b["quality"]["per_query"].values():
        v["exact_recall@10"] -= 0.02
    assert "tested_rate_ratio" not in compare(a, b)
    with pytest.raises(ValueError):
        compare(a, {**b, "depth": 100})


def test_ab():
    a, b = sample(), sample()
    assert regression(a, b) == "passed at tested load"
    assert regression(a, {**b, "digest": "bad"}) == "ranked IDs changed"
    assert regression(a, {**b, "capacity": 25}) == "lower passing rate"
    for r in b["runs"]:
        r["latency_ms"]["p99"] = 85
    assert regression(a, b) == "p99 regression"


def test_colab_options_do_not_collide_with_profiler():
    import subprocess
    import sys

    subprocess.run(
        [
            sys.executable,
            "-c",
            "from colab import matched",
            "gpu",
            "--retrieval=title",
            "--client=native",
            "--depths=2000",
            "--hostpath=1",
        ],
        check=True,
    )


def test_reject_different_compression_and_interrupted_measurements():
    a, b = sample(), sample()
    with pytest.raises(ValueError):
        compare(a, {**b, "encoding": "identity"})
    assert "tested_rate_ratio" not in compare(a, {**b, "complete": False})
