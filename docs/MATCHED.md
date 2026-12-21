# What does S3 serve at equal quality?

[Open the Colab notebook](https://colab.research.google.com/github/hanialshater/s3-search/blob/3989ef9e8c95343078955b6a6bb3b5b9e4bdd31b/colab/S3-Matched.ipynb) · [Local measurements](matched-results.json)

## Scope

The 6,000 QPS A100 experiment establishes a useful target for S3. OpenSearch's earlier
50 QPS observation had 2,507 ms p99. Dividing those rates cannot establish a speedup
under a 100 ms SLA. The comparison here starts with the same HTTP scheduler and a common
latency limit. The benchmark does not change the referee or claim a score of record.

Choose a new A100 Colab runtime with high RAM. Smoke mode checks the sample first.
Full mode selects 1,215,854 products, 2,000 fit queries for quality, and test query texts for load.
It runs three 30-second trials per load after warmup. Expect significant runtime and Colab usage.
Start at depth 2,000. Select all four depths only when the time budget allows.
Full mode enables four GPU processes under MPS on a compatible A100 with at least 12 CPUs.
The notebook reports Triton eligibility. Confirm the kernel paths before comparing with an earlier GPU run.
Vespa is optional because the existing runner requires privileged mounts. Selecting Vespa
uses the Python client for every arm to check coverage. Run this selection on a fresh VM.

## Rules

* Keep the offered loads in increasing order. Requests follow a fixed schedule, including queueing from
  the due time. Latency ends on receipt of the body. Responses contain IDs and scores with engine-specific
  metadata. Both the server and client CPU sets stay fixed. S3 CPU uses the repository BM25F implementation.
* Require p99 at or below the selected limit, all requests accounted for, no errors or timeouts,
  at least 99% of the offered rate achieved, and no client saturation flag. Stop on the first failure.
  A blank rate means no passing observation. A highest passing point is a grid observation, not an interpolated ceiling.
  Refine the grid and extend holds to minutes before sizing production. Never extrapolate from a client-limited failure.
* Use the same fit query IDs, with a fixed seed, to score the actual HTTP service. Measure paired differences
  in nDCG@10 and Exact Recall@depth using 2,000 bootstrap resamples. Both 95% intervals must fit inside
  ±0.01 absolute. This is a chosen engineering tolerance. The sample is useful for development and
  contains only judged products. Independent confirmation requires held-out scoring through the referee.
* Use the title control to isolate simpler retrieval. Both engines use k1 1.2 and b 0.75. Analyzers and
  tie ordering may differ. The tuned profile compares the existing BM25F and cross_fields recipes, plus
  the prototype's weighted text strategy with eight copies of title and one of each other field.
  Direct Lucene and weighted OpenSearch both use English analysis, k1 0.036 and b 0.75.
  OpenSearch 2.19.1 uses one shard, zero replicas, no source fetch or exact hit count, and a force merge.
  Direct Lucene uses its bundled 9.12.1 jars, a standalone Java HTTP server, and one merged segment.
  These are specific configurations. The exercise does not exhaust possible tuning.
* Enter an all-in hourly price per host to calculate modelled USD per million at the passing rate.
  The formula is hourly price times 1,000,000 divided by 3,600 and by QPS. The result excludes unused
  capacity, replicas and write traffic. The CPU host price is a hypothetical separate rental on Colab.

## Local development run, 21 December 2026

**Transport caveat.** The exploratory aiohttp runs allowed gzip negotiation. OpenSearch can compress
JSON, while S3 sends plain responses. Treat these timing rows as diagnostics only. A later native
smoke test exposed this difference when decoding a gzip sample. The current notebook requests
identity encoding across clients and servers. The corrected title experiment is separate.

Intel Xeon Platinum 8573C, nine logical CPUs available, three for the driver and six for the server.
ESCI sample manifest verified. 48,639 products, 500 fit queries and 500 test texts, depth 2,000.
The exploratory pass used aiohttp, four seconds per trial, two trials required, and loads 25, 50, 100, 200 QPS.
The point estimates below are exploratory. Some setup, compilation and test processes shared the VM.
None of these numbers is a measurement of GPU performance.

| Tuned configuration | nDCG@10 | Exact recall@2000 | Highest passing QPS | First failed QPS | Failed p99 (ms) |
|---|---:|---:|---:|---:|---:|
| S3 CPU | 0.52853 | 0.89942 | 50 | 100 | 233.4 |
| OpenSearch cross_fields | 0.50162 | 0.90067 | — | 25 | 1209.3 |
| OpenSearch weighted | 0.50658 | 0.89547 | — | 25 | 219.7 |
| Lucene weighted | 0.50658 | 0.89547 | 100 | 200 | 153.1 |

S3's nDCG advantage exceeded the margin against both OpenSearch variants. Weighted Lucene and
weighted OpenSearch matched on both metrics per query, although their ranked IDs differed.
The prediction of a gap below 0.02 against cross_fields was wrong. The measured difference was 0.02690.
The title-only control passed quality equivalence. With aiohttp S3 CPU passed 50 and OpenSearch
missed the first point at 25. Neither of these comparisons supports a numerical S3 speedup.

## Native client control with uncompressed HTTP

Both engines used the same Rust client, the same scheduled query prefix, a fresh index, and a
five-second warm trial. The measurement requires two passing five-second trials at each rate.
OpenSearch's first measured trial missed the target, so the ladder stopped for that arm.

| Title control | nDCG@10 | Exact recall@2000 | First 10 QPS p50 | First 10 QPS p99 |
|---|---:|---:|---:|---:|
| S3 CPU | 0.48963 | 0.87670 | 11.49 ms | 67.47 ms |
| OpenSearch | 0.48985 | 0.87515 | 73.73 ms | 179.01 ms |

For S3 minus OpenSearch the paired intervals were [−0.00396, 0.00352] on nDCG and
[−0.00178, 0.00622] on recall. Both passed the equivalence rule. Both arms returned all 50
requests in the first trial. S3's second trial at 10 QPS gave 28.09 ms p99. OpenSearch's first
trial had 31.29 ms p99 client send lag, below the existing 50 ms rejection threshold but material.
S3 passed through 100 QPS (57.53 and 55.52 ms p99) and missed at 200 QPS (687.11 ms p99).
The host is noisy and p99 for 50 queries is close to the slowest request. No speedup or cost ratio
is supported. A longer run on isolated hardware with a lower starting rate is required.

## First cleanup through c3a0026

The native frontend and Python extension now include one Rust implementation of Python-style float
formatting. The default writer reuses the same binary encoder as the Rust loop for S3B1 and S3B3.
S3B2 still streams individual replies. The Python loop shares its header reader with the binary protocol.
No feature flag, externally visible protocol, or GPU kernel was removed. The production diff removes
199 lines and adds 103. Benchmark code and tests are separate from that count.

* Referee fast before and after the runtime changes passed 226 with two skips each.
* Both release builds succeeded. Five native frontend tests, 83 host-path and loop tests,
  six writer boundary tests and five benchmark tests passed.
* The full multi-process check could not start a GPU-process listener because this sandbox denies
  AF_UNIX sockets. The notebook runs the integration selection in Colab.
* Wheels built from 575ddcd and the cleanup were loaded side by side. For four batches per case
  their bytes agreed with each other and the Python reference. Over 20 alternating rounds, each
  with 20 calls, candidate median thread CPU time per reply increased by 2.08% and 0.13% at depth
  2,000 for batches 10 and 64, and by 1.73% and 3.11% for faceted replies. These are small increases
  in this microbenchmark. They do not prove that end-to-end performance is unchanged.
* The notebook checks equal ranked IDs and scores on the quality sample and requires at least three
  repeats for the load comparison. It flags a lower passing rate or more than 5% higher median p99
  at the baseline's highest passing point. This GPU check remains open.

## Serving cleanup through 0d04131

Compared with ebaf66a, the engine, native code, serving and data plane went from 20,448 to
19,156 physical Python and Rust lines excluding test directories and benchmark scripts. Including
tests, tooling and experiments, the repository went from 47,386 to 45,224 Python and Rust lines.
The cumulative reduction in runtime sources since 575ddcd is 1,388 lines.

The optional R4 loop, its Python stand-in, loop-specific tests and two experiment drivers were retired.
Remove S3_SERVING_R4 and S3_SERVING_R4_ENCODE from old launch scripts. Code importing
s3_hostpath.Loop requires the earlier revision. All three binary protocols, the native frontend,
the Rust host path, the default queue and GPU kernels remain. The serial and pipelined replay now
compares Python and Rust S3B3 writers. The refresh test reads hits via the actual wire encoder.
Removed undocumented helpers with no internal callers include encoder_names, hist_count,
Backend.accumulator and IndexState.tombstone. IndexState.delete now performs incremental deletion directly.

### S3B3 writer check

The first removal-only build showed variable CPU timing, including a slower faceted case. The final
writer reuses validated column keys and ID width and appends populated sort columns directly.
The table compares release wheels from 183468e and e954989 on the same pinned CPU, with no test
suite running. Inputs came from native/s3_hostpath/bench_batch4_phases.py with NumPy seed 42.
Four batches per case produced identical bytes. Each round timed five passes over those batches
per build, alternating which build went first for 32 rounds. Values are median thread CPU microseconds
per reply. The last column is the median change within paired rounds.

| Reply | Batch | Before | After | Paired change |
|---|---:|---:|---:|---:|
| 2,000 hits | 10 | 90.25 | 87.54 | −3.9% |
| 2,000 hits | 64 | 102.36 | 102.28 | −2.4% |
| 10 hits with facets | 10 | 15.78 | 12.30 | −10.9% |
| 10 hits with facets | 64 | 20.61 | 18.20 | −6.1% |

These local measurements cover only serialization. GPU throughput and p99 remain unverified.
The notebook pins 0d04131 and compares it with 575ddcd. Use full mode for the regression check.

## Replay commands

Run these from the repository root in an isolated Linux environment with a recent Python, Rust and the
extracted OpenSearch 2.19.1 tarball. The notebook handles installation on a fresh Colab VM.
Keep the same client, trace, CPU allocation, request depth, number of repeats, and SLA across arms.

```sh
python -m pip install -r requirements.txt aiohttp
python -c 'from referee import loader; loader.fetch(); loader.build_esci_sample()'
for target in cross cpu; do
  python -m colab.matched "$target" --os-home=../opensearch-2.19.1 \
    --depths=2000 --retrieval=title --client=native --quality=500 \
    --qps=10,25,50,100,200 --duration=5 --repeats=2 --out=results/title
done
```

For tuned retrieval, omit the title option and include weighted and lucene in the target list.
The committed JSON retains aggregate scores, paired intervals and per-trial measurements. It omits
the fit scores per query and machine paths. The notebook exports the full per-query metric files.
The recorded source trees identify the local checkout at measurement time. Earlier pilot runs
were performed during harness development and used negotiated encoding. Use the pinned notebook
for a clean replay.
