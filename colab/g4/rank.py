"""One resident reranker per process, with checkpointed per-query results."""

from .common import *
from colab.assistant.rerank import PREFIX, SUFFIX, MODEL, REV
from huggingface_hub import snapshot_download

MODELS = {
    "q06": (MODEL, REV),
    "q4": ("Qwen/Qwen3-Reranker-4B", "22e683669bc0f0bd69640a1354a6d0aebcfeede5"),
    "q8": ("Qwen/Qwen3-Reranker-8B", "77d193c791ed757ca307ee72715aa132723da912"),
    "flash": (
        "perplexity-ai/pplx-decider-flash-v1.3",
        "3df8d577c17facbdc995536bfb65785f1582a1e6",
    ),
    "large": (
        "perplexity-ai/pplx-decider-v1.3",
        "1e8da83870a39a7213293b152d895c69ca8182e1",
    ),
}
INSTR = "Which product best matches this shopping query? Prefer an exact match for product type and all requested attributes over substitutes, accessories or unrelated items."


def scorer(name):
    from transformers import AutoTokenizer

    path, rev = MODELS[name]
    qt = AutoTokenizer.from_pretrained(os.getenv("Q06", MODEL), revision=REV)
    if name.startswith("q"):
        from transformers import AutoModelForCausalLM

        tok = qt if name == "q06" else AutoTokenizer.from_pretrained(path, revision=rev)
        net = (
            AutoModelForCausalLM.from_pretrained(
                os.getenv(name.upper(), path), revision=rev, torch_dtype=torch.bfloat16
            )
            .eval()
            .to(DEV)
        )
        head = (
            net.lm_head.weight[tok.convert_tokens_to_ids(["no", "yes"])]
            .detach()
            .float()
        )
        suffix = tok.encode(SUFFIX, add_special_tokens=False)

        def score(q, docs, mode):
            prefix = tok.encode(PREFIX + q + "\n<Document>:", add_special_tokens=False)
            rows = [
                torch.tensor(prefix + x[:48] + suffix)
                for x in tok(
                    [" " + s for s in docs], add_special_tokens=False
                ).input_ids
            ]
            scores = []
            for i in range(0, len(rows), 20):
                batch = rows[i : i + 20]
                ids = torch.nn.utils.rnn.pad_sequence(batch, batch_first=True).to(DEV)
                h = net.model(input_ids=ids, use_cache=False).last_hidden_state
                v = (
                    h[
                        torch.arange(len(batch), device=DEV),
                        [len(r) - 1 for r in batch],
                    ].float()
                    @ head.T
                )
                scores.extend((v[:, 1] - v[:, 0]).tolist())
            return scores

    else:
        folder = snapshot_download(
            path, revision=rev, ignore_patterns=["locate-span/*"]
        )
        sys.path.insert(0, str(Path(folder) / "source/src"))
        from pplx_decider import Decider

        net = Decider.from_pretrained(Path(folder), device=DEV, fast=False)

        def score(q, docs, mode):
            docs = [
                qt.decode(x[:48], skip_special_tokens=True).strip()
                for x in qt([" " + s for s in docs], add_special_tokens=False).input_ids
            ]
            if mode == "list":
                question = dict(
                    type="choice",
                    criteria={str(i): t for i, t in enumerate(docs)},
                    instructions=INSTR,
                )
                return net.logits([dict(state=q, questions={"rank": question})])[0][
                    "rank"
                ]
            question = (
                dict(
                    type="noul",
                    instructions="Is this product an exact match for the shopping query?",
                )
                if mode == "binary"
                else dict(
                    type="choice",
                    criteria={
                        "Exact": None,
                        "Substitute": None,
                        "Complement": None,
                        "Irrelevant": None,
                    },
                    instructions="Classify the product relative to the shopping query.",
                )
            )
            z = torch.tensor(
                [
                    r["rank"]
                    for r in net.logits(
                        [
                            dict(
                                state=dict(query=q, title=t),
                                questions={"rank": question},
                            )
                            for t in docs
                        ]
                    )
                ]
            )
            return (
                z[:, 1] - z[:, 0]
                if mode == "binary"
                else (z / net.temperature).softmax(1)
                @ torch.tensor([1.0, 0.1, 0.01, 0.0])
            ).tolist()

    return score


@torch.inference_mode()
def run(name):
    ds, _, q, lab, groups = dataset()
    runs = read("hybrid")
    titles = dict(zip(ds.catalogue.product_id, ds.catalogue.product_title.fillna("")))
    isq = name.startswith("q")
    jobs = [("pair" if isq else "list", 20, 481)]
    if MODE == "full":
        jobs.extend((jobs[0][0], d, 481) for d in [10, 50, 100])
        if not isq:
            jobs.extend(
                [
                    ("list", 20, 482),
                    ("list", 20, 483),
                    ("binary", 20, 481),
                    ("four", 20, 481),
                ]
            )
    score = None
    for mode, depth, seed in jobs:
        tag = f"{name}_{mode}_{depth}_{seed}"
        keys = groups["replay"][:]
        if (mode, depth, seed) == ("list", 20, 481) and name in ("flash", "large"):
            keys += groups["train"] + groups["val"] + groups["test"]
        seen = read(tag)
        todo = [k for k in keys if k not in seen]
        if not todo:
            continue
        if score is None:
            score = scorer(name)
        for i, k in enumerate(todo[:1] + todo):
            p = runs[k]["p"]
            ids = p[:depth]
            if mode == "list":
                random.Random(seed + int(k)).shuffle(ids)

            def rank():
                v = score(q[k], [titles[x] for x in ids], mode)
                assert len(v) == len(ids) and np.isfinite(v).all()
                s = dict(zip(ids, v))
                return sorted(p[:depth], key=s.get, reverse=True) + p[depth:], s

            (ranked, s), ms = timed(rank)
            if i:
                append(tag, id=k, p=ranked, s=s, ms=ms)
            if i % 20 == 0:
                print(tag, i, len(todo), round(ms, 2), flush=True)
        d = read(tag)
        print(summary(tag, {k: d[k] for k in groups["replay"]}, lab))
    if DEV == "cuda":
        print("Peak GiB", torch.cuda.max_memory_allocated() / 2**30)


if __name__ == "__main__":
    run(sys.argv[1])
