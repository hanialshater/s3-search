"""Exact CPU retrieval using title embeddings on the ESCI development set."""

import json
import sys
import time
from pathlib import Path
import numpy as np
from colab.assistant.rerank import load

OUT = Path("results/dense")
MODELS = {
    "bge": (
        "BAAI/bge-small-en-v1.5",
        "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a",
        "Represent this sentence for searching relevant passages: ",
        "",
    ),
    "denseon": ("lightonai/DenseOn", "cb9947ebccb33862d24e3c7ca2edb25e51acd887", "query: ", "document: "),
    "qwenemb": (
        "Qwen/Qwen3-Embedding-0.6B",
        "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3",
        "Instruct: Given a shopping query, retrieve products matching the requested product type and attributes.\nQuery:",
        "",
    ),
}


def encode(name, folder=None):
    import torch
    from transformers import AutoModel, AutoTokenizer

    model, revision, qprefix, dprefix = MODELS[name]
    if folder:
        model = Path(folder) / name
        assert (model / "rev").read_text() == revision
    runs, queries, titles, _ = load(OUT / "expanded.json")
    assert len(titles) == 48639
    tok = AutoTokenizer.from_pretrained(model, revision=revision, padding_side="right")
    options = {"reference_compile": False} if name == "denseon" else {}
    net = AutoModel.from_pretrained(model, revision=revision, torch_dtype=torch.bfloat16, **options).eval()

    @torch.inference_mode()
    def embed(batch):
        x = tok.pad({"input_ids": batch}, padding=True, return_tensors="pt")
        hidden = net(**x, **({"use_cache": False} if name == "qwenemb" else {})).last_hidden_state
        pooled = (
            hidden[torch.arange(len(batch)), x.attention_mask.sum(1) - 1]
            if name == "qwenemb"
            else hidden[:, 0]
        )
        return torch.nn.functional.normalize(pooled.float(), dim=-1)

    ids = list(titles)
    texts = list(dict.fromkeys(titles.values()))
    start = time.perf_counter()
    tokens = tok([dprefix + s for s in texts], truncation=True, max_length=64).input_ids
    order = sorted(range(len(texts)), key=lambda i: len(tokens[i]))
    vec = torch.empty(len(texts), net.config.hidden_size)
    print(name, len(order), sum(map(len, tokens)), flush=True)
    for i in range(0, len(order), 64):
        block = order[i : i + 64]
        vec[block] = embed([tokens[k] for k in block])
        if i % 2048 == 0:
            print(name, i, round(time.perf_counter() - start, 2), flush=True)
    ix = {s: i for i, s in enumerate(texts)}
    matrix = vec[[ix[titles[k]] for k in ids]].contiguous()
    assert torch.isfinite(matrix).all()
    seconds = time.perf_counter() - start
    torch.save(matrix, OUT / f"{name}.pt")
    print("built", seconds, flush=True)
    times = []
    ranks = {}
    for q in list(runs)[:5] + list(runs):
        t = time.perf_counter()
        v = embed([tok.encode(qprefix + queries[q], truncation=True, max_length=128)])[0]
        encoded = time.perf_counter()
        # Stable tie break by catalogue order, including ties at rank 100.
        scores = (matrix @ v).numpy()
        ranks[q] = [ids[j] for j in np.argsort(-scores, kind="stable")[:100]]
        end = time.perf_counter()
        times.append([1000 * (encoded - t), 1000 * (end - encoded), 1000 * (end - t)])
    (OUT / f"{name}.json").write_text(json.dumps(ranks))
    (OUT / f"{name}-cost.json").write_text(
        json.dumps(dict(build_seconds=seconds, bytes=matrix.numel() * 4, ms=times[5:]))
    )


if __name__ == "__main__":
    encode(*sys.argv[1:])
