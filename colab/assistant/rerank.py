"""Rescore S3's expanded top 20 with Qwen3-Reranker-0.6B."""

import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from referee import metrics, loader

MODEL = "Qwen/Qwen3-Reranker-0.6B"
REV = "e61197ed45024b0ed8a2d74b80b4d909f1255473"
PREFIX = (
    '<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
    "<Instruct>: Given a shopping query, retrieve products matching the requested product type and attributes.\n<Query>: "
)
SUFFIX = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"


def load(path):
    runs = {int(k): v for k, v in json.loads(Path(path).read_text()).items()}
    ds = loader.load_dataset("esci-sample")
    ds.fit = ds.fit[ds.fit.query_id.isin(runs)]
    names = dict(zip(ds.fit.query_id, ds.fit["query"]))
    titles = dict(zip(ds.catalogue.product_id, ds.catalogue.product_title.fillna("")))
    labels = loader.fit_judgments(ds)
    assert len(runs) == 240 and labels.keys() == runs.keys()
    return runs, names, titles, labels


def score(path, output, model, *, append=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

    runs, names, titles, _ = load(path)
    tok = AutoTokenizer.from_pretrained(model, revision=REV)
    device = torch.device(os.environ.get("QWEN_DEVICE", "cpu"))
    dtype = torch.float16 if device.type == "cuda" and not torch.cuda.is_bf16_supported() else torch.bfloat16
    net = AutoModelForCausalLM.from_pretrained(model, revision=REV, torch_dtype=dtype).to(device).eval()
    ids = tok.convert_tokens_to_ids(["no", "yes"])
    head = net.lm_head.weight[ids].float()
    suffix = tok.encode(SUFFIX, add_special_tokens=False)

    def evaluate(q, docs, verify=False):
        prefix = tok.encode(PREFIX + q + "\n<Document>:", add_special_tokens=False)
        seqs = [x[:48] + suffix for x in tok([" " + d for d in docs], add_special_tokens=False).input_ids]
        past = net.model(
            torch.tensor([prefix], device=device), use_cache=True
        ).past_key_values.to_legacy_cache()
        n = len(seqs)
        cache = DynamicCache.from_legacy_cache(
            tuple((k.expand(n, -1, -1, -1), v.expand(n, -1, -1, -1)) for k, v in past)
        )
        # Right padding comes after the scored position and is invisible to causal attention.
        x = torch.nn.utils.rnn.pad_sequence([torch.tensor(s) for s in seqs], batch_first=True)
        hidden = net.model(x.to(device), past_key_values=cache, use_cache=True).last_hidden_state
        h = hidden[torch.arange(n), [len(s) - 1 for s in seqs]]
        logits = h.float() @ head.T
        margins = logits[:, 1] - logits[:, 0]
        if verify:
            for i in [0, n - 1]:
                ref = (
                    net(torch.tensor([prefix + seqs[i]], device=device), use_cache=False, logits_to_keep=1)
                    .logits[0, 0, ids]
                    .float()
                )
                print("full vs cached", float(ref[1] - ref[0]), float(margins[i]), flush=True)
                assert abs(float(ref[1] - ref[0] - margins[i])) < 1
        return margins.tolist()

    order = sorted(runs)
    random.Random(42).shuffle(order)
    jobs = [
        (k, runs[k][j : j + 20])
        for k in order
        for j in range(0, len(runs[k]) if append else min(20, len(runs[k])), 20)
    ]
    with torch.inference_mode(), open(output, "a" if append else "w") as f:
        for i, (k, p) in enumerate(jobs):
            if i == 0:
                evaluate(names[k], [titles[d] for d in p], True)
            start = time.perf_counter()
            scores = evaluate(names[k], [titles[d] for d in p])
            elapsed = time.perf_counter() - start
            print(json.dumps(dict(id=k, seconds=elapsed, scores=dict(zip(p, scores)))), file=f, flush=True)
            if i < 4 or i % 10 == 9:
                print(i + 1, round(elapsed, 3), flush=True)


def report(path, output):
    import pandas as pd

    runs, names, titles, labels = load(path)
    rows = [json.loads(line) for line in Path(output).read_text().splitlines()]
    assert len(rows) == len(runs) and {r["id"] for r in rows} == runs.keys()
    stats = []
    for row in rows:
        k = row["id"]
        scores = row["scores"]
        assert list(scores) == runs[k][:20]
        for depth in (0, 10, 20):
            prefix = runs[k][:depth]
            new = sorted(prefix, key=scores.get, reverse=True) + runs[k][depth:]
            m = metrics.score_query(new, labels[k], recall_ks=(10, 100))
            stats.append(dict(id=k, depth=depth, **m))
    df = pd.DataFrame(stats)
    print(df.groupby("depth").mean().drop(columns="id"))
    print("seconds", np.percentile([r["seconds"] for r in rows], [50, 95, 99]))
    vals = df.pivot(index="id", columns="depth", values="ndcg@10")
    for d in [10, 20]:
        delta = (vals[d] - vals[0]).to_numpy()
        ci = np.quantile(
            np.random.default_rng(42).choice(delta, (10000, len(delta))).mean(axis=1), [0.025, 0.975]
        )
        print(d, len(delta), delta.mean(), ci, sum(delta > 1e-10), sum(delta < -1e-10))
    return df


if __name__ == "__main__":
    path, output = sys.argv[1:3]
    score(path, output, sys.argv[3] if len(sys.argv) > 3 else MODEL)
    report(path, output).to_csv(Path(output).with_suffix(".csv"), index=False)
