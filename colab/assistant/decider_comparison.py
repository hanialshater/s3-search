"""Combine frozen Qwen scores with direct replays. Only the hybrid has Flash scores."""

import pandas as pd
from colab.assistant.decider import ROOT
from colab.assistant.decider_report import records
from colab.assistant.fusion import OUT, cached, pools
from colab.assistant.rerank import load
from referee.metrics import score_query


def main():
    runs, _, _, labels = load(ROOT / "hybrid.json")
    title = records("title", runs)
    old = cached(OUT / "qwen.jsonl")
    for q, scores in cached(OUT / "extra.jsonl").items():
        old.setdefault(q, {}).update(scores)
    first = pools()
    first["title_bm25"] = {str(k): row["ids"] for k, row in title.items()}
    hybrid = "expanded+denseon"
    replay = {s: records(s, runs) for s in ("qwen", "flash")}
    rows = []
    for name, run in first.items():
        for k, raw in runs.items():
            p = run[str(k)]
            stages = {"first": p}
            if name == hybrid:
                assert p == raw
            if name != "title_bm25":
                for stage in (replay if name == hybrid else ["qwen"]):
                    scores = (
                        replay[stage][k]["scores"] if name == hybrid else old[str(k)]
                    )
                    stages[stage] = (
                        sorted(p[:20], key=scores.__getitem__, reverse=True) + p[20:]
                    )
            for stage, rank in stages.items():
                rows.append(
                    dict(
                        name=name,
                        stage=stage,
                        **score_query(rank, labels[k], recall_ks=(10, 100))
                    )
                )
    g = pd.DataFrame(rows).groupby(["name", "stage"])
    assert g.size().eq(240).all()
    result = g.mean().assign(queries=g.size())
    result.to_csv(ROOT / "comparison.csv", float_format="%.7f")
    print(result.to_string())
    print(
        "Title BM25 ms",
        pd.Series([t["seconds"] * 1000 for t in title.values()]).quantile(
            [0.50, 0.95, 0.99]
        ),
    )


if __name__ == "__main__":
    main()
