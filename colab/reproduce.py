"""BEIR and ESCI replay with separate selection, generation and evaluation."""

import csv
import json
import os
import random
import sys
from pathlib import Path

from bm25x import BM25, NGramIndex
from referee import metrics, loader

ROOT = Path(os.environ.get("SIRA_DATA", "data"))
OUT = Path(os.environ.get("SIRA_OUT", "results/reproduce"))
OUT.mkdir(parents=True, exist_ok=True)
MINI = os.getenv("SIRA_MINI") == "1"


def beir(name):
    folder = ROOT / name

    def records(filename):
        with (folder / filename).open() as f:
            yield from map(json.loads, f)

    docs = {x["_id"]: (x["title"] + ". " if x["title"] else "") + x["text"] for x in records("corpus.jsonl")}
    queries = {x["_id"]: x["text"] for x in records("queries.jsonl")}

    def split(key):
        labels = {}
        with (folder / "qrels" / (key + ".tsv")).open() as f:
            rows = csv.reader(f, delimiter="\t")
            next(rows)
            for q, d, score in rows:
                assert int(score) in (0, 1) and d in docs
                if int(score):
                    labels.setdefault(q, {})[d] = "E"
        return labels

    selection = split("train" if name == "scifact" else "dev")
    test = split("test")
    assert not selection.keys() & test.keys()
    return docs, queries, selection, test


def dataset(name):
    ds = None
    if name == "esci":
        ds = loader.load_dataset("esci-sample")
        chosen = (
            ds.fit.drop_duplicates("query_id")
            .sort_values("query_id")
            .sample(frac=1, random_state=481)
            .iloc[24:264]
        )
        ds.fit = ds.fit[ds.fit.query_id.isin(chosen.query_id)]
        ds.test_queries = ds.test_queries.iloc[:0]
        queries = dict(zip(chosen.query_id, chosen["query"]))
        labels = loader.fit_judgments(ds)
        selection = {}
        docs = dict(
            zip(ds.catalogue.product_id, ds.catalogue[loader.TEXT_FIELDS].fillna("").agg(" ".join, axis=1))
        )
        assert len(docs) == 48639 and len(queries) == 240
    else:
        docs, queries, selection, labels = beir(name)
    if MINI:
        rng = random.Random(481)
        labels = {q: labels[q] for q in rng.sample(sorted(labels), 8)}
        keep = {d for j in labels.values() for d in j}
        keep.update(rng.sample(sorted(docs.keys() - keep), max(0, 64 - len(keep))))
        docs = {d: t for d, t in docs.items() if d in keep}
        if ds is not None:
            ds.fit = ds.fit[ds.fit.query_id.isin(labels)]
            ds.catalogue = ds.catalogue[ds.catalogue.product_id.isin(docs)].reset_index(drop=True)
        selection = {}
    return docs, queries, selection, labels, ds


def index(docs, n):
    ix = BM25(max_n=n, tokenizer="unicode_stem", method="lucene", k1=1.5, b=0.75, cuda=False)
    ix.add(list(docs.values()))
    return ix


def score(ix, docs, queries, labels, terms=None):
    ids = list(docs)
    qs = [queries[q] for q in labels]
    rows = ix.search_with_expansion(qs, terms if terms is not None else [""] * len(qs), 100, 0.5)
    ranked = {q: [ids[i] for i, _ in row] for q, row in zip(labels, rows, strict=True)}
    return metrics.score_run(ranked, labels, recall_ks=(10, 100))


def baseline(name):
    docs, queries, selection, labels, _ = dataset(name)
    dev = {}
    for n in ([1, 2] if selection else []):
        ix = index(docs, n)
        if selection:
            dev[n] = score(ix, docs, queries, selection)["mean"]["exact_recall@10"]
        del ix
    best = max(dev, key=dev.get) if dev else 2
    result = dict(
        documents=len(docs),
        queries=len(labels),
        selection_recall10=dev,
        max_n=best,
        baseline=score(index(docs, best), docs, queries, labels),
    )
    print(name, len(docs), len(labels), dev, best, result["baseline"]["mean"], flush=True)
    (OUT / f"{name}-base.json").write_text(json.dumps(result))


def work(name):
    docs, queries, _, labels, _ = dataset(name)
    return [("doc", str(k), v) for k, v in docs.items()] + [("query", str(k), queries[k]) for k in labels]


def small(names):
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    if not MINI:
        raise ValueError("small requires SIRA_MINI=1")
    model = os.environ["SIRA_SMALL"]
    tok = AutoTokenizer.from_pretrained(model, padding_side="left")
    llm = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).eval()
    for name in names:
        jobs = sorted(work(name), key=lambda j: len(j[2]))
        print(name, len(jobs), flush=True)
        with (OUT / f"{name}.jsonl").open("w") as f, torch.inference_mode():
            for i in range(0, len(jobs), 12):
                batch = jobs[i : i + 12]
                prompts = []
                for kind, ident, text in batch:
                    task = "shopping" if name == "esci" else "science" if name == "scifact" else "finance"
                    q = "query" if kind == "query" else "document"
                    prompt = f"Suggest three new {task} search synonyms or short phrases for this {q}. Only output comma-separated keywords. Do not copy the input.\n{text[:500]}"
                    prompts.append(
                        tok.apply_chat_template(
                            [dict(role="user", content=prompt)], tokenize=False, add_generation_prompt=True
                        )
                    )
                x = tok(prompts, padding=True, return_tensors="pt", add_special_tokens=False)
                y = llm.generate(**x, max_new_tokens=24, do_sample=False, pad_token_id=tok.pad_token_id)
                for (kind, ident, _), raw in zip(
                    batch, tok.batch_decode(y[:, x.input_ids.size(1) :], skip_special_tokens=True)
                ):
                    terms = [
                        t.strip()
                        for t in raw.strip().replace("\n", ",").split(",")
                        if 0 < len(t.split()) <= 4
                    ][:3]
                    print(json.dumps(dict(kind=kind, id=ident, terms=terms, raw=raw)), file=f)
                f.flush()
                print(i + len(batch), flush=True)


def evaluate(name, engine):
    docs, queries, _, labels, ds = dataset(name)
    raw = {"query": {}, "doc": {}}
    with (OUT / f"{name}.jsonl").open() as f:
        for line in f:
            rec = json.loads(line)
            raw[rec["kind"]][rec["id"]] = rec["terms"]
    if set(raw["doc"]) != set(map(str, docs)) or set(raw["query"]) != set(map(str, labels)):
        raise ValueError("Incomplete or mismatched proposals")
    if engine in ("s3", "opensearch"):
        from colab.poc.run import production

        if name != "esci":
            raise ValueError(name)
        production(ds, raw["doc"], {queries[q]: raw["query"][str(q)] for q in labels}, engine)
        return
    n = 2 if MINI else json.loads((OUT / f"{name}-base.json").read_text())["max_n"]
    thresh = int(0.05 * len(docs))
    filt = NGramIndex(max_n=n, tokenizer="unicode_stem")
    texts = list(docs.values())
    for i in range(0, len(texts), 4096):
        filt.add(texts[i : i + 4096])
    items = []
    for i, d in enumerate(docs):
        kept, _, _ = filt.filter_candidates(raw["doc"][str(d)], "", [], thresh, n, require_in_vocab=False)
        if kept:
            items.append((i, kept))
    del filt
    ix = index(docs, n)
    report = dict(documents=len(docs), queries=len(labels), enriched=len(items), max_n=n)
    for enriched in (False, True):
        if enriched:
            ix.enrich_batch(items)
        terms = []
        for q in labels:
            kept, _ = ix.filter_query_expansion(queries[q], raw["query"][str(q)], thresh)
            terms.append(" ".join(t for p in kept for t in ix.tokenize(p)))
        a, b = ("document", "both") if enriched else ("baseline", "query")
        report[a] = score(ix, docs, queries, labels)
        report[b] = score(ix, docs, queries, labels, terms)
        report[b]["changed"] = sum(map(bool, terms))
        print(name, len(items), report[b]["changed"], a, report[a]["mean"], b, report[b]["mean"], flush=True)
    if not MINI:
        assert (
            report["baseline"]["mean"]
            == json.loads((OUT / f"{name}-base.json").read_text())["baseline"]["mean"]
        )
    (OUT / f"{name}-evaluation.json").write_text(json.dumps(report))


def query_check(name):
    """Use mini query terms against the entire unexpanded index, to avoid easy pools."""
    assert not MINI
    docs, queries, _, labels, _ = dataset(name)
    raw = {}
    with (OUT / f"{name}.jsonl").open() as f:
        for record in map(json.loads, f):
            if record["kind"] == "query":
                raw[record["id"]] = record["terms"]
    labels = {q: j for q, j in labels.items() if str(q) in raw}
    assert len(labels) == len(raw) == 8
    n = json.loads((OUT.parent / "reproduce" / f"{name}-base.json").read_text())["max_n"]
    ix = index(docs, n)
    terms = []
    for q in labels:
        kept, _ = ix.filter_query_expansion(queries[q], raw[str(q)], int(0.05 * len(docs)))
        terms.append(" ".join(t for p in kept for t in ix.tokenize(p)))
    report = dict(
        documents=len(docs),
        queries=len(labels),
        max_n=n,
        changed=sum(map(bool, terms)),
        baseline=score(ix, docs, queries, labels),
        query=score(ix, docs, queries, labels, terms),
    )
    (OUT / f"{name}-full-index.json").write_text(json.dumps(report))


MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
REV = "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"


def generate(names):
    """Local GPU only. Each completed line is a checkpoint for a single ID."""
    import hashlib
    from sira.llm import parse_phrases
    from vllm import LLM, SamplingParams

    llm = None
    directory = Path(os.environ["SIRA_REF"]) / "scripts/configs/enrich/prompts"
    batch = int(os.getenv("SIRA_BATCH", "64"))
    if batch < 1:
        raise ValueError("Invalid batch")
    for name in names:
        n = json.loads((OUT / f"{name}-base.json").read_text())["max_n"]
        variant = "v06"
        if os.getenv("SIRA_PROMPTS") == "task":
            variant = {"scifact": "claim_v02", "fiqa": "finance_v01", "esci": "v06"}[name]
        templates = {k: (directory / f"{k}_{variant}.txt").read_text() for k in ("doc", "query")}
        path = OUT / f"{name}.jsonl"
        done = {}
        if path.exists():
            with path.open("rb+") as f:
                while line := f.readline():
                    if not line.endswith(b"\n"):
                        f.truncate(f.tell() - len(line))
                        break
                    row = json.loads(line)
                    done[row["kind"], row["id"]] = row["key"]
        jobs = work(name)
        with path.open("a") as out:
            for kind, limit in (("doc", 2048), ("query", 1024)):
                todo = []
                for k, ident, text in jobs:
                    if k != kind:
                        continue
                    if name == "esci":
                        role = "product listing" if k == "doc" else "shopping query"
                        text = f"{role} (preserve product type and explicit constraints, never invent attributes): {text}"
                    prompt = templates[k].format(
                        doc_text=text[:4000] if k == "doc" else text, max_n=n if k == "doc" else 4
                    )
                    key = hashlib.sha256(
                        json.dumps([REV, name, k, ident, prompt, limit, 0.4, 42]).encode()
                    ).hexdigest()
                    if (k, ident) in done:
                        if done[k, ident] != key:
                            raise ValueError("Checkpoint changed. Use a fresh output directory.")
                        continue
                    todo.append((ident, key, prompt))
                print(name, kind, len(todo), "pending", flush=True)
                if todo and llm is None:
                    llm = LLM(
                        model=MODEL,
                        revision=REV,
                        max_model_len=8192,
                        gpu_memory_utilization=0.88,
                        max_num_seqs=batch,
                        limit_mm_per_prompt={"image": 0, "video": 0},
                    )
                for start in range(0, len(todo), batch):
                    part = todo[start : start + batch]
                    messages = [[dict(role="user", content=p)] for _, _, p in part]
                    outputs = llm.chat(
                        messages,
                        sampling_params=SamplingParams(max_tokens=limit, temperature=0.4, seed=42),
                        chat_template_kwargs={"enable_thinking": False},
                        use_tqdm=False,
                    )
                    for (ident, key, _), result in zip(part, outputs, strict=True):
                        answer = result.outputs[0]
                        raw = answer.text
                        if not raw.strip() or answer.finish_reason == "length":
                            raise ValueError(f"Empty or truncated result for {name} {kind} {ident}")
                        terms = parse_phrases(raw)
                        if not terms and not any(
                            empty in "".join(raw.split()) for empty in ('"keywords":[]', "[]")
                        ):
                            raise ValueError(f"Unparseable model response for {name} {kind} {ident}")
                        print(
                            json.dumps(
                                dict(
                                    kind=kind,
                                    id=ident,
                                    key=key,
                                    terms=terms,
                                    raw=raw,
                                    input_tokens=len(result.prompt_token_ids),
                                    output_tokens=len(answer.token_ids),
                                )
                            ),
                            file=out,
                        )
                    out.flush()
                    if start % (10 * batch) == 0:
                        print(name, kind, start + len(part), flush=True)


if __name__ == "__main__":
    action, *names = sys.argv[1:]
    if action == "small":
        small(names)
    elif action == "generate":
        generate(names)
    else:
        for name in names:
            if action == "baseline":
                baseline(name)
            elif action == "check":
                query_check(name)
            elif action in ("s3", "opensearch", "bm25x"):
                evaluate(name, action)
            else:
                raise ValueError(action)
