"""Development comparison. Launch one target per process, from the repository root."""

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from colab import fair_bench as fb
from referee import loader, metrics

FIELDS = ["product_title", "product_brand", "product_color", "product_bullet_point", "product_description"]


def weighted(catalogue):
    for pid, title, *rest in catalogue[["product_id", *FIELDS]].fillna("").itertuples(index=False, name=None):
        yield pid, " ".join([title] * 8 + rest)


def os_target(ds, cpus, name):
    port = fb.free_port()
    base = f"http://127.0.0.1:{port}"
    os.environ.update(S3_SEARCH_OPENSEARCH_URL=base, S3_SEARCH_OS_ANALYZER="english")
    from referee import opensearch as adapter

    adapter.URL = base
    if os.getuid() == 0:
        proc = fb.start_opensearch(cpus, port)
    else:
        cmd = [
            "taskset",
            "-c",
            ",".join(map(str, cpus)),
            str(fb.OS_HOME / "bin/opensearch"),
            "-Ediscovery.type=single-node",
            "-Eplugins.security.disabled=true",
            f"-Ehttp.port={port}",
            f"-Epath.data={fb.WORK}/osdata",
            f"-Enode.processors={len(cpus)}",
        ]
        with open(fb.LOG, "w") as log:
            proc = subprocess.Popen(
                cmd,
                start_new_session=True,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "OPENSEARCH_JAVA_OPTS": "-Xms1g -Xmx1g"},
            )
    try:
        fb.wait_until(lambda: adapter.server_version() == "2.19.1", "OpenSearch", 300, proc=proc, log=fb.LOG)
        ix = "matched-" + os.urandom(6).hex()
        if name == "weighted":
            settings = {
                "number_of_shards": 1,
                "number_of_replicas": 0,
                "refresh_interval": "-1",
                "similarity": {"default": {"type": "BM25", "k1": 0.036, "b": 0.75}},
            }
            adapter._call(
                "PUT",
                "/" + ix,
                {
                    "settings": settings,
                    "mappings": {"properties": {"all_text": {"type": "text", "analyzer": "english"}}},
                },
            )
            lines = []

            def flush():
                r = adapter._call("POST", f"/{ix}/_bulk", "\n".join(lines) + "\n", ndjson=True)
                if r["errors"]:
                    raise RuntimeError("bulk indexing failed")
                lines.clear()

            for pid, text in weighted(ds.catalogue):
                lines.extend([json.dumps({"index": {"_id": pid}}), json.dumps({"all_text": text})])
                if len(lines) == 2000:
                    flush()
            if lines:
                flush()
            adapter._call("POST", f"/{ix}/_refresh")

            def query(q):
                return {"match": {"all_text": q}}
        else:
            adapter.build_index(ds.catalogue, ds.mapping, name=ix)
            template = json.loads(Path("referee/requests/opensearch-cross-fields-tuned.json").read_text())

            def query(q):
                if fb.opt("retrieval", "tuned") == "title":
                    return {"match": {"product_title": q}}
                return {"multi_match": {**template["query"]["multi_match"], "query": q}}

        fb.http_json("POST", f"{base}/{ix}/_forcemerge?max_num_segments=1", timeout=3600)
        if adapter._call("GET", f"/{ix}/_count")["count"] != len(ds.catalogue):
            raise RuntimeError("catalogue mismatch")
        return (
            proc,
            f"{base}/{ix}/_search",
            lambda q: {"query": query(q), "size": fb.K, "track_total_hits": False, "_source": False},
        )
    except BaseException:
        fb.stop(proc)
        raise


def passed(r, sla):
    return (
        r["sent"] > 0
        and r["ok"] == r["sent"]
        and not r["errors"]
        and not r["timeouts"]
        and not r["client_limited"]
        and r["latency_ms"]["p99"] is not None
        and r["latency_ms"]["p99"] <= sla
        and r["achieved_qps"] >= 0.99 * r["target_qps"]
    )


def quality(ds, url, body, n, recall_ks=None):
    # Only training judgments. Search the real HTTP endpoint at the measured depth.
    fit = ds.fit.drop_duplicates("query_id").sort_values("query_id").sample(frac=1, random_state=481)
    labels = loader.fit_judgments(ds)
    runs = {}
    signature = hashlib.sha256()
    for row in fit.iloc[:n].itertuples():
        raw = fb._post(url, json.dumps(body(row.query)).encode())[0]
        if not fb.full_coverage(raw):
            raise ValueError("incomplete coverage")
        data = json.loads(raw)
        if (
            data.get("timed_out")
            or data.get("_shards", {}).get("failed")
            or data.get("root", {}).get("errors")
        ):
            raise ValueError("incomplete result")
        ids = [
            str(h["fields"]["product_id"] if fb.RESPONSE["kind"] == "vespa" else h["_id"])
            for h in fb.hits_of(data)
        ]
        if len(set(ids)) != len(ids) or len(ids) > fb.K:
            raise ValueError("invalid result size or duplicates")
        hits = fb.hits_of(data)
        signature.update(
            json.dumps(
                [(pid, h.get("_score", h.get("relevance"))) for pid, h in zip(ids, hits)], allow_nan=False
            ).encode()
        )
        runs[int(row.query_id)] = ids
    scores = metrics.score_run(runs, {q: labels[q] for q in runs}, recall_ks=recall_ks or (fb.K,))
    return scores, signature.hexdigest()


def run():
    name = sys.argv[1]
    fb.ACCEPT_ENCODING = "identity"  # the Rust sampler expects JSON, and S3 does not gzip
    if fb.RATES != sorted(set(fb.RATES)):
        raise ValueError("use strictly increasing offered loads")
    if fb.CLIENT == "native":
        fb.build_loadgen()  # compile before setting the first request deadline
    title = fb.opt("retrieval", "tuned") == "title"
    if title and name in ("cpu", "gpu"):
        sys.argv.extend(
            ["--engine-request=referee/requests/title-only.json", '--engine-bm25={"k1":1.2,"b":0.75}']
        )
    elif title and name != "cross":
        raise ValueError("title control requires cpu, gpu or cross")
    dataset = fb.opt("dataset", "esci-sample")
    depths = list(map(int, fb.opt("depths", "2000").split(",")))
    repeats = int(fb.opt("repeats", "3"))
    n = int(fb.opt("quality", "500"))
    sla = float(fb.opt("sla", "100"))
    cpus = sorted(os.sched_getaffinity(0))
    cut = min(4, max(1, len(cpus) // 3))
    client, server = cpus[:cut], cpus[cut:]
    if not server or min(depths) < 10 or min(fb.RATES) <= 0 or min(n, repeats, fb.DURATION) <= 0:
        raise ValueError("invalid benchmark resources or parameters")
    ds = loader.load_dataset(dataset)
    texts = list(ds.test_queries["query"])
    fb.OS_HOME = Path(fb.opt("os-home", str(fb.OS_HOME))).resolve()
    fb.LOG = str(fb.WORK / "server.log")
    fb.SERVE_DIR = fb.WORK / "serve"
    fb.SAMPLES = str(fb.WORK)
    fb.K = depths[0]
    if name in ("cross", "weighted"):
        proc, url, body = os_target(ds, server, name)
    elif name in ("cpu", "gpu"):
        proc, url, body, _ = fb.engine_target(ds, server, "cpu" if name == "cpu" else "cuda")
    elif name == "vespa":
        proc, url, body, _ = fb.vespa_target(ds, server)
    elif name == "lucene":
        from colab.lucene import target

        proc, url, body = target(ds, server, weighted)
    else:
        raise ValueError(name)
    try:
        rev = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
        for depth in depths:
            fb.K = depth
            bodies = [json.dumps(body(t)).encode() for t in texts]
            for j in range(fb.GPUS) if name == "gpu" and fb.GPUS > 1 else [None]:
                fb._wait_routed(url, bodies[0], j)
                for b in bodies[:100]:
                    fb._post(url, b, j)
            scores, digest = quality(ds, url, body, n)
            result = {
                "target": name,
                "profile": "title" if title else "tuned",
                "complete": False,
                "rates": fb.RATES,
                "digest_format": "ranked ids and scores",
                "client_build": fb._LOADGEN.get("binary_sha256"),
                "warm": fb.opt("warm", "1"),
                "revision": rev,
                "source_tree": subprocess.check_output(
                    ["git", "rev-parse", "HEAD^{tree}"], text=True
                ).strip(),
                "load_client": fb.CLIENT,
                "encoding": fb.ACCEPT_ENCODING,
                "dataset": dataset,
                "products": len(ds.catalogue),
                "depth": depth,
                "client": client,
                "server": server,
                "seconds": fb.DURATION,
                "repeats": repeats,
                "sla": sla,
                "quality": scores,
                "digest": digest,
                "flags": sys.argv[1:],
                "runs": [],
                "capacity": None,
                "trace": hashlib.sha256(json.dumps(texts).encode()).hexdigest(),
            }
            path = Path(fb.opt("out", "results/matched")) / f"{name}-{depth}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            print(name, depth, scores["mean"], flush=True)
            path.write_text(json.dumps(result))
            if fb.opt("warm", "1") == "1":
                fb.load(url, bodies, fb.RATES[0], min(15, fb.DURATION), client)
            for rate in fb.RATES:
                for rep in range(repeats):
                    r = fb.load(url, bodies, rate, fb.DURATION, client)
                    r["sample_count"] = len(r["samples"])
                    # A successful HTTP status alone does not establish a valid result.
                    for i, count, *_ in r["samples"]:
                        response = json.loads((fb.WORK / f"{int(rate)}-{i}.json").read_bytes())
                        if (
                            count > depth
                            or response.get("timed_out")
                            or response.get("_shards", {}).get("failed")
                            or response.get("root", {}).get("errors")
                        ):
                            raise RuntimeError("partial or invalid sampled response")
                    for key in ("samples", "records"):
                        r.pop(key, None)
                    r["pass"] = passed(r, sla) and r["sent"] == int(rate * fb.DURATION)
                    result["runs"].append(r)
                    print(name, depth, rate, rep, r["latency_ms"], r["pass"], flush=True)
                    path.write_text(json.dumps(result))
                    if not r["pass"]:
                        break
                if not r["pass"]:
                    break
                result["capacity"] = rate
                path.write_text(json.dumps(result))
            result["complete"] = True
            path.write_text(json.dumps(result))
    finally:
        fb.stop(proc)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as work:
        fb.WORK = Path(work)
        run()
