"""Warm HTTP results plus open-loop latency including queueing at scheduled arrivals."""

from .common import *
from colab import matched
import tempfile, concurrent.futures as cf


def main(name):
    fb = matched.fb
    ds, terms, q, labels, groups = dataset()
    keys = groups["replay"]
    fb.K = 100
    cpus = sorted(os.sched_getaffinity(0))[1:] or [0]
    with tempfile.TemporaryDirectory() as work:
        fb.WORK = Path(work)
        fb.LOG = str(fb.WORK / "server.log")
        fb.SERVE_DIR = fb.WORK / "serve"
        if name == "os":
            fb.OS_HOME = Path(os.getenv("OS_HOME", str(fb.OS_HOME))).resolve()
            proc, url, base = matched.os_target(ds, cpus, "cross")
        else:
            proc, url, base, _ = fb.engine_target(ds, cpus, DEV)
        try:

            def call(k):
                body = json.dumps(base(q[k])).encode()
                data = json.loads(fb._post(url, body)[0])
                assert not data.get("timed_out") and not data.get("_shards", {}).get(
                    "failed"
                )
                return [h["_id"] for h in fb.hits_of(data)]

            for k in keys[:8]:
                call(k)
            tag = name + "_http"
            for k in keys:
                t = time.perf_counter()
                p = call(k)
                append(tag, id=k, p=p, ms=1000 * (time.perf_counter() - t))
            print(summary(tag, read(tag), labels))

            def arrival(i, due):
                try:
                    call(keys[i % len(keys)])
                    return 1000 * (time.perf_counter() - due)
                except Exception:
                    return np.nan

            duration = {"quick": 2, "standard": 10, "full": 30}[MODE]
            for rate in (
                [25, 100]
                if MODE == "quick"
                else [25, 50, 100, 200, 400, 800, 1600, 3200, 6400]
            ):
                jobs = []
                with cf.ThreadPoolExecutor(32) as pool:
                    start = time.perf_counter() + 0.05
                    for i in range(rate * duration):
                        due = start + i / rate
                        if due > time.perf_counter():
                            time.sleep(max(0, due - time.perf_counter()))
                        jobs.append(pool.submit(arrival, i, due))
                elapsed = time.perf_counter() - start
                ms = np.array([j.result() for j in jobs])
                good = np.isfinite(ms)
                qps = good.sum() / elapsed
                assert good.any()
                record = dict(
                    id=rate,
                    qps=float(qps),
                    p50=float(np.nanmedian(ms)),
                    p99=float(np.nanpercentile(ms, 99)),
                    errors=int((~good).sum()),
                    duration=elapsed,
                )
                print(record, flush=True)
                append("load_" + name, **record)
                if qps < 0.9 * rate or good.mean() < 0.99 or record["p99"] > 1000:
                    break
        finally:
            fb.stop(proc)


if __name__ == "__main__":
    main(sys.argv[1])
