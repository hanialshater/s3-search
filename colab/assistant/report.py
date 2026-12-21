"""Generate paired statistics and an audit file from the five runs."""

import json
import numpy as np
import pandas as pd
from colab.assistant.run import ROOT, OUT, rep


def main():
    rows, details = [], []
    for name in ("scifact", "fiqa", "esci"):
        _, qs, _, labels, _ = rep.dataset(name)
        ids = sorted(labels, key=int)
        raw = {
            k: v for k, _, v in (line.split("\t") for line in (ROOT / f"{name}.tsv").read_text().splitlines())
        }
        draws = np.random.default_rng(42).integers(len(ids), size=(10000, len(ids)))
        for engine in (["bm25x", "s3", "opensearch"] if name == "esci" else ["bm25x"]):
            stem = name if engine == "bm25x" else engine
            runs = json.loads((OUT / f"{stem}.json").read_text())
            terms = json.loads((OUT / f"{stem}-terms.json").read_text())
            frame = pd.DataFrame(
                [
                    dict(
                        dataset=name,
                        engine=engine,
                        id=q,
                        text=qs[q],
                        proposals=raw[str(q)],
                        kept=terms[str(q)],
                    )
                    for q in ids
                ]
            )
            for metric in ("ndcg@10", "exact_recall@10", "exact_recall@100"):
                a, b = [
                    np.array([runs[arm]["per_query"][str(q)][metric] for q in ids], float)
                    for arm in ("baseline", "query")
                ]
                assert np.isfinite(a + b).all()
                delta = b - a
                lo, hi = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
                rows.append(
                    dict(
                        dataset=name,
                        engine=engine,
                        metric=metric,
                        n=len(ids),
                        expanded=sum(map(bool, terms.values())),
                        base=a.mean(),
                        expanded_score=b.mean(),
                        delta=delta.mean(),
                        low=lo,
                        high=hi,
                        wins=sum(delta > 1e-10),
                        losses=sum(delta < -1e-10),
                    )
                )
                frame["base_" + metric] = a
                frame["expanded_" + metric] = b
                frame["delta_" + metric] = delta
            details.append(frame)
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False, float_format="%.7f")
    pd.concat(details).to_csv(OUT / "queries.csv", index=False, float_format="%.7f")


if __name__ == "__main__":
    main()
