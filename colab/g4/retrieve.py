"""One catalogue, S3 search and exact torch fusion. S3 returns host hits."""

from .common import *
import copy, contextlib
from engine.api import build_index
from colab.sira_bench import request
from colab.assistant.dense import MODELS


def fuse(a, b, sa, sb, weight=None):
    # Input ids are catalogue offsets. Stable ordering breaks ties by first occurrence.
    ids = torch.cat((a, b))

    def value(s):
        if weight is None:
            return 1 / (61 + torch.arange(len(s), device=s.device, dtype=torch.float64))
        return (s - s.min()) / (s.max() - s.min() + 1e-8) if len(s) else s

    x, y = value(sa), value(sb)
    if weight is not None:
        x, y = x * weight, y * (1 - weight)
    eq = a[:, None] == b[None, :]
    left = x + (eq * y).sum(1)
    right = y.masked_fill(eq.any(0), -torch.inf)
    scores = torch.cat((left, right))
    order = scores.argsort(descending=True, stable=True)[:100]
    return ids[order], scores[order]


def index(ds, plain=False):
    m = copy.deepcopy(ds.mapping)
    if not plain:
        m["_meta"]["engine"]["bm25"] = json.loads(
            Path("referee/requests/bm25f-tuned.bm25.json").read_text()
        )
    return build_index(ds.catalogue, m, device=DEV)


class Hybrid:
    def __init__(self, ds, terms):
        from transformers import AutoModel, AutoTokenizer, __version__

        self.ids = ds.catalogue.product_id.tolist()
        self.loc = {p: i for i, p in enumerate(self.ids)}
        self.terms = terms
        self.ix, build_ms = timed(lambda: index(ds))
        self.template = json.loads(
            Path("referee/requests/bm25f-tuned.json").read_text()
        )["query"]["multi_match"]
        path, rev, self.qpre, dpre = MODELS["denseon"]
        path = os.getenv("DENSEON", path)
        self.tok = AutoTokenizer.from_pretrained(path, revision=rev)
        self.net = (
            AutoModel.from_pretrained(
                path,
                revision=rev,
                torch_dtype=torch.bfloat16,
                **({"reference_compile": False} if __version__.startswith("4.") else {})
            )
            .eval()
            .to(DEV)
        )
        file = ROOT / "vectors.pt"
        if not file.exists():
            titles = ds.catalogue.product_title.fillna("").tolist()
            t = time.perf_counter()
            vectors = torch.cat(
                [
                    self.encode([dpre + x for x in titles[i : i + 128]], 64).cpu()
                    for i in range(0, len(titles), 128)
                ]
            )
            torch.save(vectors, file.with_suffix(".tmp"))
            file.with_suffix(".tmp").replace(file)
            print("Dense build seconds", time.perf_counter() - t)
        self.v = torch.load(file, map_location=DEV, weights_only=True).float()
        assert len(self.v) == len(self.ids)
        self.half = self.v.half()
        self.stream = torch.cuda.Stream() if DEV == "cuda" else None
        print("S3 build ms", build_ms, "FP32 vector MiB", self.v.numel() * 4 / 2**20)

    @torch.inference_mode()
    def encode(self, strings, n):
        t = self.tok(
            strings, truncation=True, max_length=n, padding=True, return_tensors="pt"
        ).to(DEV)
        return torch.nn.functional.normalize(
            self.net(**t).last_hidden_state[:, 0].float(), dim=-1
        )

    def lex(self, k, q, expanded, allowed=None):
        body = request(
            lambda z: dict(
                size=100, query=dict(multi_match=dict(self.template, query=z))
            ),
            q,
            False,
            self.terms.get(k, "") if expanded else "",
            0.3,
            0.1,
        )
        if allowed is not None:
            body["query"] = {
                "bool": {
                    "must": [body["query"]],
                    "filter": [{"terms": {"product_id": allowed}}],
                }
            }
        h = self.ix.search(body)["hits"]["hits"]
        return [x["_id"] for x in h], [float(x["_score"]) for x in h]

    @torch.inference_mode()
    def search(self, k, q, kind, allowed=None):
        if allowed is not None:
            allowed = list(dict.fromkeys(x for x in allowed if x in self.loc))
            if not allowed:
                return [], []
        exp = kind != "raw"
        if kind in ("raw", "expanded"):
            return self.lex(k, q, exp, allowed)
        v = self.half if kind == "half" else self.v
        if self.stream:
            self.stream.wait_stream(torch.cuda.current_stream())
        with (
            torch.cuda.stream(self.stream) if self.stream else contextlib.nullcontext()
        ):
            query = self.encode([self.qpre + q], 128)[0].to(v.dtype)
            scores = v @ query
            if allowed is not None:
                mask = torch.zeros_like(scores, dtype=torch.bool)
                mask[[self.loc[x] for x in allowed]] = True
                scores.masked_fill_(~mask, -torch.inf)
            depth = 100 if allowed is None else min(100, len(allowed))
            b = scores.argsort(descending=True, stable=True)[:depth]
            sb = scores[b].float()
        if kind != "dense":
            p, s = self.lex(k, q, kind != "raw_rrf", allowed)
        if self.stream:
            torch.cuda.current_stream().wait_stream(self.stream)
        if kind == "dense":
            ids, z = b, sb
        else:
            a = torch.tensor([self.loc[x] for x in p], device=DEV, dtype=torch.long)
            ids, z = fuse(
                a,
                b,
                torch.tensor(s, device=DEV),
                sb,
                0.5 if kind == "weighted" else None,
            )
        length = len(b) if allowed is not None else 100
        return [self.ids[i] for i in ids[:length].tolist()], z[:length].tolist()


def main():
    ds, terms, q, labels, groups = dataset()
    replay = groups["replay"]
    allkeys = sum(groups.values(), [])

    def run(name, fn, keys):
        done = read(name)
        todo = [k for k in keys if k not in done]
        for k in todo[:3]:
            fn(k)
        for i, k in enumerate(todo):
            (p, s), ms = timed(lambda: fn(k))
            assert len(set(p)) == len(p) <= 100
            append(name, id=k, p=p, s=s, ms=ms)
            if i % 100 == 0:
                print(name, i, len(todo), flush=True)
        d = read(name)
        print(summary(name, {k: d[k] for k in replay}, labels))

    if len(read("title")) < N:
        plain = index(ds, True)

        def title(k):
            h = plain.search(
                dict(size=100, query=dict(match=dict(product_title=q[k])))
            )["hits"]["hits"]
            return [x["_id"] for x in h], [float(x["_score"]) for x in h]

        run("title", title, replay)
        del plain
    hybrid = Hybrid(ds, terms)
    check = replay[0]
    allowed = hybrid.ids[100:120]
    assert set(hybrid.search(check, q[check], "hybrid", allowed)[0]) == set(allowed)
    if not (ROOT / "query.pt").exists():
        queries = torch.cat(
            [
                hybrid.encode(
                    [hybrid.qpre + q[k] for k in allkeys[i : i + 64]], 128
                ).cpu()
                for i in range(0, len(allkeys), 64)
            ]
        )
        torch.save(dict(zip(allkeys, queries.unbind())), ROOT / "query.pt")
    for name in ["raw", "expanded", "dense", "raw_rrf", "hybrid", "half", "weighted"]:
        run(
            name,
            lambda k: hybrid.search(k, q[k], name),
            allkeys if name in ["expanded", "dense", "hybrid"] else replay,
        )
    if DEV == "cuda":
        print("Peak allocated GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    main()
