"""Conservative comparisons. Never divide rates from unmatched or partial runs."""

import json
from pathlib import Path
from statistics import median

import numpy as np


def compatible(a, b):
    keys = (
        "depth",
        "dataset",
        "products",
        "trace",
        "client",
        "server",
        "seconds",
        "repeats",
        "sla",
        "load_client",
    )
    return (
        a.get("profile", "tuned") == b.get("profile", "tuned")
        and a.get("encoding") == b.get("encoding")
        and a.get("warm", "1") == b.get("warm", "1")
        and all(a[k] == b[k] for k in keys)
        and a["quality"]["per_query"].keys() == b["quality"]["per_query"].keys()
    )


def interval(a, b, key):
    # Paired bootstrap over the same queries. Missing recall is excluded on both sides.
    left, right = [r["quality"]["per_query"] for r in (a, b)]
    diffs = np.array(
        [left[q][key] - right[q][key] for q in left if left[q][key] is not None and right[q][key] is not None]
    )
    if len(diffs) < 2:
        return [-1.0, 1.0]
    rng = np.random.default_rng(42)
    means = np.concatenate([rng.choice(diffs, (100, len(diffs))).mean(axis=1) for _ in range(20)])
    return np.quantile(means, [0.025, 0.975]).tolist()


def compare(a, b, margin=0.01):
    if not compatible(a, b):
        raise ValueError("incompatible workloads")
    keys = ["ndcg@10", f"exact_recall@{a['depth']}"]
    ci = {k: interval(a, b, k) for k in keys}
    equivalent = all(-margin <= lo <= hi <= margin for lo, hi in ci.values())
    result = {"pair": [a["target"], b["target"]], "delta_ci": ci, "equivalent": equivalent}
    if equivalent and a.get("complete") and b.get("complete") and a["capacity"] and b["capacity"]:
        result["tested_rate_ratio"] = a["capacity"] / b["capacity"]
    return result


def regression(before, after):
    if not compatible(before, after) or before["target"] != after["target"]:
        raise ValueError("incompatible A/B")
    rate = before["capacity"]

    def p99(r):
        return median(x["latency_ms"]["p99"] for x in r["runs"] if x["target_qps"] == rate and x["pass"])

    if before.get("rates") != after.get("rates"):
        return "different rate grid"
    if before["digest"] != after["digest"]:
        return "ranked IDs changed"
    if not rate or before["repeats"] < 3 or not before.get("complete") or not after.get("complete"):
        return "insufficient evidence"
    if (after["capacity"] or 0) < rate:
        return "lower passing rate"
    if [x["target_qps"] for x in before["runs"] if x["target_qps"] <= rate] != [
        x["target_qps"] for x in after["runs"] if x["target_qps"] <= rate
    ]:
        return "different rate grid"
    return "p99 regression" if p99(after) > 1.05 * p99(before) else "passed at tested load"


def table(folder, prices=None):
    rows = []
    for path in sorted(Path(folder).glob("*-*.json")):
        r = json.loads(path.read_text())
        rate = r["capacity"]
        p = [x["latency_ms"]["p99"] for x in r["runs"] if x["target_qps"] == rate]
        price = (prices or {}).get(r["target"])
        rows.append(
            {
                "target": r["target"],
                "depth": r["depth"],
                "ndcg": r["quality"]["mean"]["ndcg@10"],
                "recall": r["quality"]["mean"][f"exact_recall@{r['depth']}"],
                "passing_qps": rate,
                "worst_p99_ms": max(p, default=None),
                "usd_per_million": price * 1e6 / (3600 * rate) if price and rate else None,
            }
        )
    return rows
