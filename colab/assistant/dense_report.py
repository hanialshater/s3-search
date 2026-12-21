"""Paired quality and unique relevant products at a fixed retrieval depth."""

import json
import numpy as np
import pandas as pd

from colab.assistant.fusion import OUT, LEXICAL, DENSE, pools, cached
from colab.assistant.rerank import load
from referee.metrics import score_query


def complement(left, right, fused, exact):
    a, b, c = map(set, (left, right, fused))
    assert len(c) == 100 and c <= a | b and exact
    return dict(
        lex_size=len(a),
        overlap=len(a & b),
        union_size=len(a | b),
        exact=len(exact),
        lex_recall=len(a & exact) / len(exact),
        dense_recall=len(b & exact) / len(exact),
        union_recall=len((a | b) & exact) / len(exact),
        fused_recall=len(c & exact) / len(exact),
        only_dense=len((b - a) & exact),
        only_lex=len((a - b) & exact),
        promoted=len((c - a) & exact),
        displaced=len((a - c) & exact),
        potential=len((b - a) & exact) / len(exact),
        net=(len(c & exact) - len(a & exact)) / len(exact),
    )


def interval(x):
    means = np.random.default_rng(42).choice(np.asarray(x), (10000, len(x))).mean(axis=1)
    return np.quantile(means, [0.025, 0.975])


def main():
    _, queries, _, labels = load(OUT / "expanded.json")
    runs = pools()
    scores = cached(OUT / "qwen.jsonl")
    for q, s in cached(OUT / "extra.jsonl").items():
        assert not scores.get(q, {}).keys() & s.keys()
        scores.setdefault(q, {}).update(s)
    quality = []
    additions = []
    for k in sorted(labels):
        q = str(k)
        label = labels[k]
        exact = {p for p, v in label.items() if v == "E"}
        for l in LEXICAL:
            for d in DENSE:
                stats = complement(runs[l][q], runs[d][q], runs[l + "+" + d][q], exact)
                additions.append(dict(id=k, lex=l, dense=d, **stats))
        for name, run in runs.items():
            raw = run[q]
            top = sorted(raw[:20], key=scores[q].__getitem__, reverse=True)
            for stage, rank in [("first", raw), ("qwen", top + raw[20:])]:
                quality.append(
                    dict(
                        id=k,
                        query=queries[k],
                        system=name,
                        stage=stage,
                        judged10=sum(p in label for p in rank[:10]),
                        **score_query(rank, label, recall_ks=(10, 100)),
                    )
                )
    df = pd.DataFrame(quality)
    assert len(df) == 240 * 2 * len(runs) and not df.isna().any().any()
    assert df.groupby(["system", "id"])["exact_recall@100"].nunique().max() == 1
    df.to_csv(OUT / "per-query.csv", index=False)
    means = df.groupby(["system", "stage"]).mean(numeric_only=True).drop(columns="id")
    means.to_csv(OUT / "quality.csv", float_format="%.7f")
    print(means.round(5))
    pivot = df.pivot(index="id", columns=["system", "stage"], values="ndcg@10")
    changes = []
    for name in runs:
        for stage, ref, refstage in [
            ("qwen", name, "first"),
            ("first", "expanded", "first"),
            ("first", "expanded", "qwen"),
            ("qwen", "expanded", "qwen"),
        ]:
            diff = pivot[name, stage] - pivot[ref, refstage]
            lo, hi = interval(diff)
            changes.append(
                dict(
                    system=name,
                    stage=stage,
                    reference=ref,
                    refstage=refstage,
                    change=diff.mean(),
                    low=lo,
                    high=hi,
                    wins=(diff > 1e-10).sum(),
                    losses=(diff < -1e-10).sum(),
                )
            )
    pd.DataFrame(changes).to_csv(OUT / "paired.csv", index=False, float_format="%.7f")
    data = pd.DataFrame(additions)
    data.to_csv(OUT / "overlap-by-query.csv", index=False)
    summary = []
    for (l, d), g in data.groupby(["lex", "dense"]):
        lo, hi = interval(g.net)
        summary.append(
            dict(
                lex=l,
                dense=d,
                lex_recall=g.lex_recall.mean(),
                dense_recall=g.dense_recall.mean(),
                union_recall=g.union_recall.mean(),
                net=g.net.mean(),
                low=lo,
                high=hi,
                fused_recall=g.fused_recall.mean(),
                union_size=g.union_size.mean(),
                overlap=g.overlap.mean(),
                dense_only=g.only_dense.sum(),
                lex_only=g.only_lex.sum(),
                queries_with_new=(g.only_dense > 0).sum(),
                promoted=g.promoted.sum(),
                displaced=g.displaced.sum(),
                net_full_lists=g.loc[g.lex_size == 100, "net"].mean(),
                wins=(g.net > 0).sum(),
                losses=(g.net < 0).sum(),
            )
        )
    pd.DataFrame(summary).to_csv(OUT / "complement.csv", index=False, float_format="%.7f")
    costs = []
    for name in DENSE:
        c = json.loads((OUT / f"{name}-cost.json").read_text())
        x = np.array(c["ms"])
        costs.append(
            dict(
                name=name,
                MiB=c["bytes"] / 2**20,
                seconds=c["build_seconds"],
                encode_p50=np.median(x[:, 0]),
                scan_p50=np.median(x[:, 1]),
                p50=np.median(x[:, 2]),
                p99=np.percentile(x[:, 2], 99),
                serial_qps=1000 / x[:, 2].mean(),
            )
        )
    pd.DataFrame(costs).to_csv(OUT / "cost.csv", index=False, float_format="%.4f")


if __name__ == "__main__":
    main()
