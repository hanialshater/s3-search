"""Common replay table, paired query bootstrap, quality/latency frontier and load SLA."""

from .common import *
from colab.assistant.dense_report import interval


def main():
    ds, t, q, l, g = dataset()
    keys = g["replay"]
    base = read("hybrid")
    rows = []
    for file in sorted(ROOT.glob("*.jsonl")):
        tag = file.stem
        if tag.startswith("load_") or tag == "scale":
            continue
        data = read(tag)
        if not set(keys) <= data.keys():
            print("Incomplete", tag, len(data))
            continue
        d = {k: data[k] for k in keys}
        rerank = tag.startswith(("q0", "q4", "q8", "flash", "large"))
        if rerank:
            depth = int(tag.split("_")[2])
            for k in keys:
                a, b = d[k]["p"], base[k]["p"]
                assert set(a[:depth]) == set(b[:depth]) and a[depth:] == b[depth:]
        row = summary(tag, d, l)

        def score(r, k):
            return metrics.score_query(r[k]["p"], l[k], recall_ks=(10, 100))["ndcg@10"]

        diff = np.array([score(d, k) - score(base, k) for k in keys])
        low, high = interval(diff)
        row.update(
            delta=diff.mean(),
            low=low,
            high=high,
            stage=(
                "rerank"
                if rerank
                else ("end-to-end" if tag.startswith("live_") else "retrieval")
            ),
        )
        total = [d[k]["ms"] + (base[k]["ms"] if rerank else 0) for k in keys]
        row.update(
            serial_est_p50=np.median(total), serial_est_p99=np.percentile(total, 99)
        )
        rows.append(row)
    df = pd.DataFrame(rows).sort_values("serial_est_p99")
    df["frontier"] = df["ndcg@10"] > df["ndcg@10"].cummax().shift(fill_value=-1.0)
    df.to_csv(ROOT / "quality.csv", index=False)
    print(
        df[
            [
                "system",
                "n",
                "ndcg@10",
                "exact_recall@10",
                "exact_recall@100",
                "p50_ms",
                "p99_ms",
                "delta",
                "low",
                "high",
            ]
        ]
        .round(4)
        .to_string(index=False)
    )
    sla = float(os.getenv("SLA", "50"))
    price = float(os.getenv("HOURLY", "0"))
    loads = []
    for name in ["s3", "os"]:
        for r in read("load_" + name).values():
            r.update(
                system=name,
                passes=r["qps"] >= 0.9 * r["id"]
                and not r["errors"]
                and r["p99"] <= sla,
            )
            if price:
                r["cost_per_million"] = price * 1e6 / (3600 * r["qps"])
            loads.append(r)
    if loads:
        pd.DataFrame(loads).to_csv(ROOT / "load.csv", index=False)
    if read("scale"):
        pd.DataFrame(read("scale").values()).to_csv(ROOT / "scale.csv", index=False)


if __name__ == "__main__":
    main()
