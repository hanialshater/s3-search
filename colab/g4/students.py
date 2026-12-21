"""Fit on extra ESCI fit queries only. Fixed candidate set for student comparisons."""

from .common import *
import lightgbm as lgb
from torch import nn
import re, copy


def main():
    torch.manual_seed(481)
    ds, _, q, lab, groups = dataset()
    train, val, test = [groups[n] for n in ("train", "val", "test")]
    keys = train + val + test
    dense, lex, hy = [read(n) for n in ("dense", "expanded", "hybrid")]
    assert not set(keys) & set(groups["replay"])
    teacher = {}
    for name in ["large", "flash"]:
        teacher = read(name + "_list_20_481")
        if set(train) <= teacher.keys():
            break
    else:
        raise ValueError("Run Flash or 27B listwise top 20 first")
    print("Distilling", name)
    loc = {p: i for i, p in enumerate(ds.catalogue.product_id)}
    titles = ds.catalogue.product_title.fillna("").tolist()
    v = torch.load(ROOT / "vectors.pt", map_location="cpu", weights_only=True)
    u = torch.load(ROOT / "query.pt", map_location="cpu", weights_only=True)

    def words(t):
        return set(re.findall(r"\w+", t.lower()))

    def features(k, ids):
        query = words(q[k])
        f = []
        for r in [lex[k], dense[k]]:
            ranks = {p: i + 1 for i, p in enumerate(r["p"])}
            scores = dict(zip(r["p"], r["s"]))
            mx = max(r["s"], default=0)
            mn = min(r["s"], default=0)
            f.extend(
                [
                    [1 / (1 + ranks.get(p, 1000)) for p in ids],
                    [(scores.get(p, mn) - mn) / (mx - mn + 1e-8) for p in ids],
                    [float(p in ranks) for p in ids],
                ]
            )
        ix = [loc[p] for p in ids]
        f.append([len(query & words(titles[i])) / max(len(query), 1) for i in ix])
        f.append((v[ix] @ u[k]).tolist())
        return np.array(f, dtype="f").T

    def gain(k, p):
        return {"E": 1.0, "S": 0.1, "C": 0.01}.get(lab[k].get(p), 0.0)

    unions = {k: list(dict.fromkeys(lex[k]["p"] + dense[k]["p"])) for k in keys}
    x = {k: features(k, unions[k]) for k in keys}

    def tree(a, y, g):
        return lgb.LGBMRanker(
            objective="lambdarank",
            n_estimators=60,
            num_leaves=9,
            n_jobs=2,
            verbosity=-1,
            random_state=42,
        ).fit(a, y, group=g)

    fusion = tree(
        np.concatenate([x[k] for k in train]),
        [
            {"E": 3, "S": 2, "C": 1}.get(lab[k].get(p), 0)
            for k in train
            for p in unions[k]
        ],
        [len(unions[k]) for k in train],
    )

    def predict(t, z):
        return t.booster_.predict(z, num_threads=1)

    report = []

    def record(tag, fn):
        fn(test[0])
        r = {}
        for k in test:
            p, ms = timed(lambda: fn(k))
            r[k] = dict(p=p, ms=ms)
        row = summary(tag, r, lab)
        report.append(row)
        print(row)

    record(
        "learned_union",
        lambda k: [
            unions[k][j]
            for j in np.argsort(-predict(fusion, x[k]), kind="stable")[:100]
        ],
    )
    report.append(summary("rrf_heldout", {k: hy[k] for k in test}, lab))
    if set(test) <= teacher.keys():
        report.append(summary(name + "_heldout", {k: teacher[k] for k in test}, lab))
    ids = {k: hy[k]["p"][:20] for k in keys}
    a = torch.tensor(np.stack([features(k, ids[k]) for k in keys]), device=DEV)

    def unit(t):
        return t / t.sum(1, keepdim=True).clamp_min(1e-8)

    y = torch.tensor([[gain(k, p) for p in ids[k]] for k in train], device=DEV)
    z = torch.tensor([[teacher[k]["s"][p] for p in ids[k]] for k in train], device=DEV)
    target = unit(0.5 * unit(y) + 0.5 * z.softmax(1))
    model = tree(
        a[:TRAIN].cpu().numpy().reshape(-1, 8),
        np.rint(target.cpu().numpy().ravel() * 15).astype(int),
        [20] * TRAIN,
    )

    def rerank(k, values):
        return [ids[k][i] for i in np.argsort(-values, kind="stable")] + hy[k]["p"][20:]

    ix = {k: i for i, k in enumerate(keys)}
    record("LambdaMART", lambda k: rerank(k, predict(model, a[ix[k]].cpu().numpy())))
    fusion.booster_.save_model(str(ROOT / "fusion.txt"))
    model.booster_.save_model(str(ROOT / "student.txt"))
    # A fixed random projection compresses query/document interactions.
    projection = torch.randn(v.size(1), 32) / np.sqrt(v.size(1))
    vec = torch.stack([(v[[loc[p] for p in ids[k]]] * u[k]) @ projection for k in keys])
    b = torch.cat([a, vec.to(DEV) * 50], -1)
    for arch in ["mlp", "listwise"]:
        layers = [nn.Linear(40, 64), nn.GELU()]
        if arch == "listwise":
            layers.append(
                nn.TransformerEncoderLayer(64, 4, 128, batch_first=True, dropout=0.1)
            )
        net = nn.Sequential(*layers, nn.Linear(64, 1)).to(DEV)
        opt = torch.optim.AdamW(net.parameters(), lr=0.002)
        best = -1
        for epoch in range(6 if MODE == "quick" else 25):
            net.train()
            for j in torch.randperm(TRAIN, device=DEV).split(32):
                loss = -(target[j] * net(b[j]).squeeze(-1).log_softmax(1)).sum(1).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
            net.eval()
            with torch.no_grad():
                s = net(b[TRAIN : TRAIN + VAL]).squeeze(-1).cpu().numpy()
            nd = np.mean(
                [
                    metrics.score_query(rerank(k, t), lab[k])["ndcg@10"]
                    for k, t in zip(val, s)
                ]
            )
            if nd > best:
                state = copy.deepcopy(net.state_dict())
                best = nd
        net.load_state_dict(state)
        torch.save(dict(weights=state, projection=projection), ROOT / (arch + ".pt"))
        with torch.no_grad():
            record(
                arch,
                lambda k: rerank(k, net(b[ix[k] : ix[k] + 1]).flatten().cpu().numpy()),
            )
    pd.DataFrame(report).to_csv(ROOT / "heldout.csv", index=False)


if __name__ == "__main__":
    main()
