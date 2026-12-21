"""One query at a time through the resident hybrid and top-20 model."""

from .common import *
from .rank import scorer
from .retrieve import Hybrid


@torch.inference_mode()
def run(name):
    ds, terms, q, labels, groups = dataset()
    kind = "pair" if name.startswith("q") else "list"
    control = read(f"{name}_{kind}_20_481")
    keys = groups["replay"]
    assert set(keys) <= control.keys()
    tag = "live_" + name
    remaining = [k for k in keys if k not in read(tag)]
    if not remaining:
        return
    titles = dict(zip(ds.catalogue.product_id, ds.catalogue.product_title.fillna("")))
    retrieve = Hybrid(ds, terms)
    score = scorer(name)
    for i, k in enumerate(remaining[:2] + remaining):

        def search():
            p, _ = retrieve.search(k, q[k], "hybrid")
            ids = p[:20]
            if kind == "list":
                random.Random(481 + int(k)).shuffle(ids)
            s = dict(zip(ids, score(q[k], [titles[x] for x in ids], kind), strict=True))
            return sorted(p[:20], key=s.get, reverse=True) + p[20:]

        result, ms = timed(search)
        if i >= min(len(remaining), 2):
            append(tag, id=k, p=result, ms=ms, same=result == control[k]["p"])
            if i % 20 == 0:
                print(name, i, round(ms, 2), flush=True)
    rows = read(tag)
    print(
        summary(tag, rows, labels),
        "exact replay matches",
        sum(x["same"] for x in rows.values()),
    )


if __name__ == "__main__":
    run(sys.argv[1])
