"""Replay listwise Decider Flash on the same ESCI top 20 as Qwen."""

import json
import random
import time
from pathlib import Path
from argparse import ArgumentParser

from colab.assistant.fusion import pools
from colab.assistant.rerank import load, score

ROOT = Path("results/decider")
REV = "3df8d577c17facbdc995536bfb65785f1582a1e6"


def prepare():
    ROOT.mkdir(exist_ok=True, parents=True)
    file = ROOT / "hybrid.json"
    file.write_text(json.dumps(pools()["expanded+denseon"]))
    return file


def model(folder):
    import torch
    from safetensors import safe_open
    from safetensors.torch import load_file
    from transformers import AutoTokenizer
    from transformers.models.qwen3_5.modeling_qwen3_5 import (
        Qwen3_5TextConfig,
        Qwen3_5TextModel,
        Qwen3_5TextRotaryEmbedding,
    )
    from pplx_decider.model import enable_noncausal_full_attention
    from pplx_decider.protocol import Encoder

    def read(name):
        return json.loads((folder / name).read_text())

    tok = AutoTokenizer.from_pretrained(folder)
    cfg = read("decision_config.json")
    assert [tok.encode(c, add_special_tokens=False) for c in cfg["codes"]] == [
        [v] for v in cfg["token_ids"]
    ]

    class TextProcessor:
        tokenizer = tok

        def apply_chat_template(self, messages, **kwargs):
            chat = [
                dict(
                    role=m["role"],
                    content=(
                        m["content"]
                        if isinstance(m["content"], str)
                        else m["content"][0]["text"]
                    ),
                )
                for m in messages
            ]
            return tok.apply_chat_template(chat, **kwargs)

        def __call__(self, text, images, **kwargs):
            assert images is None
            return tok(text, **kwargs)

    encoder = Encoder(TextProcessor(), cfg["codes"])
    config = Qwen3_5TextConfig(**read("config.json")["text_config"])
    config._attn_implementation = "sdpa"
    with torch.device("meta"):
        net = Qwen3_5TextModel(config)
    weights = {}
    for file in sorted(folder.glob("model-*-of-*.safetensors")):
        with safe_open(file, framework="pt", device="cpu") as f:
            for key in f.keys():
                if key.startswith("language_model."):
                    weights[key.removeprefix("language_model.")] = f.get_tensor(key)
    net.load_state_dict(weights, strict=True, assign=True)
    net.rotary_emb = Qwen3_5TextRotaryEmbedding(config=config)
    net.eval().requires_grad_(False)
    enable_noncausal_full_attention(net)
    head = load_file(folder / "readout.safetensors")["weight"].float()

    @torch.inference_mode()
    def predict(query, options):
        req = dict(
            state=query,
            questions={
                "rank": dict(
                    type="choice",
                    criteria={str(i): t for i, t in enumerate(options)},
                    instructions="Which product best matches this shopping query? Prefer an exact match for product type and all requested attributes over substitutes, accessories or unrelated items.",
                )
            },
        )
        (chunk,) = encoder.plan(req, None)
        ids = chunk.input_ids[None, :]
        hidden = net(input_ids=ids, use_cache=False).last_hidden_state
        logits = head[: len(options)] @ hidden[0, chunk.markers[0]].float()
        assert torch.isfinite(logits).all()
        return logits.tolist(), ids.size(1)

    return predict


def run(folder, tokenizer):
    from tokenizers import Tokenizer

    runs, queries, titles, _ = load(prepare())
    # Mirror Qwen's leading space and first 48 title tokens.
    qtok = Tokenizer.from_file(str(Path(tokenizer) / "tokenizer.json"))
    predict = model(Path(folder), smoke)
    order = sorted(runs)
    random.Random(42).shuffle(order)

    def evaluate(k):
        ids = runs[k][:20]
        random.Random(481 + k).shuffle(ids)
        start = time.perf_counter()
        options = [
            qtok.decode(
                qtok.encode(" " + titles[p], add_special_tokens=False).ids[:48]
            ).strip()
            for p in ids
        ]
        logits, tokens = predict(queries[k], options)
        return dict(
            id=k,
            seconds=time.perf_counter() - start,
            tokens=tokens,
            scores=dict(zip(ids, logits)),
        )

    warm = evaluate(order[0])
    print("warmup", warm["tokens"], warm["seconds"], flush=True)
    path = ROOT / "flash.jsonl"
    done = (
        {json.loads(row)["id"] for row in path.read_text().splitlines()}
        if path.exists()
        else set()
    )
    with path.open("a") as out:
        for i, k in enumerate(order):
            if k not in done:
                row = evaluate(k)
                print(json.dumps(row), file=out, flush=True)
                print(i + 1, row["tokens"], round(row["seconds"], 3), flush=True)


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("task", choices=["qwen", "flash"])
    parser.add_argument("qwen", help="Qwen reranker directory")
    parser.add_argument("--flash", default="../flash")
    args = parser.parse_args()
    if args.task == "qwen":
        score(prepare(), ROOT / "qwen.jsonl", args.qwen)
    else:
        run(args.flash, args.qwen)
