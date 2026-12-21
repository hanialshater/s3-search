import os, json, random, time, sys
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from referee import loader, metrics

ROOT = Path(os.environ.get("G4_OUT", "results/g4"))
ROOT.mkdir(parents=True, exist_ok=True)
MODE = os.getenv("G4_MODE", "quick")
DEV = os.getenv("G4_DEVICE", "cuda")
N, TRAIN, VAL, TEST = {
    "quick": (12, 32, 8, 12),
    "standard": (240, 200, 50, 100),
    "full": (240, 1100, 200, 400),
}[MODE]


def dataset():
    ds = loader.load_dataset("esci-sample")
    terms = json.loads(Path("colab/g4/terms.json").read_text())
    q = {str(k): v for k, v in zip(ds.fit.query_id, ds.fit["query"])}
    labels = {str(k): v for k, v in loader.fit_judgments(ds).items()}
    assert len(terms) == 240 and len(ds.catalogue) == 48639
    keys = sorted(terms, key=int)
    random.Random(42).shuffle(keys)
    extra = sorted(set(q) - set(terms), key=int)
    random.Random(820).shuffle(extra)
    groups = dict(
        replay=keys[:N],
        train=extra[:TRAIN],
        val=extra[TRAIN : TRAIN + VAL],
        test=extra[TRAIN + VAL : TRAIN + VAL + TEST],
    )
    assert len(groups["test"]) == TEST
    return ds, terms, q, labels, groups


def read(name):
    p = ROOT / (name + ".jsonl")
    if not p.exists():
        return {}
    # Repair just a truncated final record after a runtime disconnect.
    with p.open("rb+") as f:
        out = {}
        while True:
            pos = f.tell()
            line = f.readline()
            if not line:
                break
            if not line.endswith(b"\n"):
                f.truncate(pos)
                break
            row = json.loads(line)
            out[row["id"]] = row
        return out


def append(name, **row):
    with (ROOT / (name + ".jsonl")).open("a") as f:
        print(json.dumps(row, allow_nan=False), file=f)


def sync():
    if DEV == "cuda":
        torch.cuda.synchronize()


def timed(fn):
    sync()
    t = time.perf_counter()
    v = fn()
    sync()
    return v, 1000 * (time.perf_counter() - t)


def summary(name, rows, labels):
    keys = list(rows)
    a = pd.DataFrame(
        [
            metrics.score_query(rows[k]["p"], labels[k], recall_ks=(10, 100))
            for k in keys
        ]
    )
    t = np.array([rows[k]["ms"] for k in keys])
    return dict(
        system=name,
        n=len(keys),
        **a.mean().to_dict(),
        p50_ms=np.median(t),
        p99_ms=np.percentile(t, 99),
        serial_qps=1000 / t.mean()
    )
