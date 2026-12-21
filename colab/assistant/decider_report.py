"""Paired quality for identical candidate sets and separately timed CPU stages."""

import json
import numpy as np
import pandas as pd
from colab.assistant.decider import ROOT
from colab.assistant.dense_report import interval
from colab.assistant.rerank import load
from referee.metrics import score_query


def records(name, runs):
    rows = list(map(json.loads, (ROOT / (name + ".jsonl")).read_text().splitlines()))
    by_id = {r["id"]: r for r in rows}
    assert len(rows) == len(by_id) == 240 and by_id.keys() == runs.keys()
    return by_id


def main():
    runs, _, _, labels = load(ROOT / "hybrid.json")
    stages = {s: records(s, runs) for s in ("retrieval", "qwen", "flash")}
    rows = []
    for k, raw in sorted(runs.items()):
        for s, stage in stages.items():
            rank = raw
            if s != "retrieval":
                scores = stage[k]["scores"]
                assert (
                    set(scores) == set(raw[:20])
                    and np.isfinite(list(scores.values())).all()
                )
                rank = sorted(raw[:20], key=scores.get, reverse=True) + raw[20:]
            rows.append(
                dict(
                    id=k,
                    system=s,
                    ms=stage[k]["seconds"] * 1000,
                    **score_query(rank, labels[k], recall_ks=(10, 100)),
                )
            )
    df = pd.DataFrame(rows)
    assert not df.isna().any().any()
    assert df.groupby("id")["exact_recall@100"].nunique().max() == 1
    df.to_csv(ROOT / "per-query.csv", index=False)
    summary = df.groupby("system")[
        ["ndcg@10", "exact_recall@10", "exact_recall@100"]
    ].mean()
    for p in (50, 95, 99):
        summary[f"stage_p{p}_ms"] = df.groupby("system").ms.quantile(p / 100)
    summary.to_csv(ROOT / "summary.csv", float_format="%.7f")
    print(summary.to_string())
    pairs = []
    for metric in ("ndcg@10", "exact_recall@10"):
        m = df.pivot(index="id", columns="system", values=metric)
        for a, b in [("flash", "retrieval"), ("flash", "qwen"), ("qwen", "retrieval")]:
            diff = m[a] - m[b]
            lo, hi = interval(diff)
            pairs.append(
                dict(
                    metric=metric,
                    system=a,
                    reference=b,
                    delta=diff.mean(),
                    low=lo,
                    high=hi,
                    wins=(diff > 1e-10).sum(),
                    losses=(diff < -1e-10).sum(),
                )
            )
    pd.DataFrame(pairs).to_csv(ROOT / "paired.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
