"""Warm, serial S3 HTTP search + exhaustive DenseOn + RRF on the same query IDs."""

import json
import os
import random
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer
from colab import matched
from colab.assistant.decider import ROOT, prepare
from colab.assistant.dense import MODELS, OUT
from colab.assistant.fusion import rrf
from colab.assistant.rerank import load
from colab.sira_bench import request
from referee import loader


@torch.inference_mode()
def measure(folder):
    runs, queries, titles, _ = load(prepare())
    ids = list(titles)
    terms = json.loads(Path("results/assistant/s3-terms.json").read_text())
    matrix = torch.load(OUT / "denseon.pt", map_location="cpu", weights_only=True)
    _, rev, prefix, _ = MODELS["denseon"]
    tok = AutoTokenizer.from_pretrained(folder, revision=rev, padding_side="right")
    net = AutoModel.from_pretrained(
        folder, revision=rev, torch_dtype=torch.bfloat16, reference_compile=False
    ).eval()
    fb = matched.fb
    fb.K = 100
    ds = loader.load_dataset("esci-sample")
    with tempfile.TemporaryDirectory() as work:
        fb.WORK = Path(work)
        fb.LOG = str(fb.WORK / "server.log")
        fb.SERVE_DIR = fb.WORK / "serve"
        proc, url, base, _ = fb.engine_target(
            ds, sorted(os.sched_getaffinity(0))[1:], "cpu"
        )
        try:
            order = sorted(runs)
            random.Random(42).shuffle(order)
            with (ROOT / "retrieval.jsonl").open("w") as out:
                for i, k in enumerate(order[:5] + order):
                    start = time.perf_counter()
                    q = queries[k]
                    body = request(base, q, False, terms[str(k)], 0.3, 0.1)
                    data = json.loads(fb._post(url, json.dumps(body).encode())[0])
                    lexical = [str(h["_id"]) for h in fb.hits_of(data)]
                    x = tok(
                        prefix + q, truncation=True, max_length=128, return_tensors="pt"
                    )
                    v = torch.nn.functional.normalize(
                        net(**x).last_hidden_state[:, 0].float(), dim=-1
                    )[0]
                    dense = [
                        ids[j]
                        for j in np.argsort(-(matrix @ v).numpy(), kind="stable")[:100]
                    ]
                    hits = rrf(lexical, dense)
                    elapsed = time.perf_counter() - start
                    assert hits == runs[k], k
                    if i >= 5:
                        print(
                            json.dumps(dict(id=k, seconds=elapsed)),
                            file=out,
                            flush=True,
                        )
        finally:
            fb.stop(proc)


if __name__ == "__main__":
    measure(sys.argv[1])
