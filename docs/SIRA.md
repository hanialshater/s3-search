# Does vocabulary expansion improve shopping search?

[Open the GPU notebook](https://colab.research.google.com/github/hanialshater/s3-search/blob/55eb8cd65834e3cd1dce2fe1ce38311ba0bb6409/colab/S3-SIRA.ipynb) · [CPU measurements and per-query scores](sira-pilot.json)

## CPU pilot, 21 December 2026

Both expansions together improved mean exact Recall@100 by 1.06 percentage points on both engines.
The ranking evidence is inconclusive. The S3 change in nDCG@10 was +0.00195 with a paired
95% bootstrap interval of [−0.02626, +0.03738]. On OpenSearch the change was +0.000003
[−0.00919, +0.00875]. Each interval uses 2,000 resamples of the same 24 fit query IDs.
Document expansion alone had the highest observed S3 nDCG, changing just three queries.

| Engine | Expansion | nDCG@10 | Exact R@10 | Exact R@100 | p50 ms | p99 ms |
|---|---|---:|---:|---:|---:|---:|
| Tuned BM25F | None | .73034 | .69763 | .89687 | 5.44 | 22.00 |
| Tuned BM25F | Document | .73302 | .70142 | .90242 | 5.38 | 16.41 |
| Tuned BM25F | Query | .73125 | .69485 | .90474 | 5.19 | 44.33 |
| Tuned BM25F | Both | .73229 | .69864 | .90751 | 5.41 | 10.72 |
| OpenSearch | None | .72906 | .70142 | .89687 | 8.76 | 92.86 |
| OpenSearch | Document | .72906 | .70142 | .90242 | 7.73 | 14.70 |
| OpenSearch | Query | .72907 | .70836 | .90474 | 7.40 | 16.65 |
| OpenSearch | Both | .72907 | .70836 | .90751 | 7.37 | 19.21 |

**Small, biased candidate pool.** The 441 products are the union of products judged for the
24 selected ESCI-US training queries. This removes most unrelated competitors. No test
judgments were used. All arms returned 100 successful HTTP responses at 25 offered QPS over
four seconds. Twelve separate test query texts were replayed. A single slow request can
dominate p99 here. Original queries were tested first on each index, so warmup can favor
expansion. This is a functional check. It cannot establish capacity or GPU performance.

**Where relevance moved.** Combined expansion helped 6 queries and hurt 7 on S3.
For “ssd tb 2”, adding “hard drive capacity” coincided with +0.2954 nDCG.
Without that one query the mean change across the other 23 is −0.0108.
Query-only expansion of “leather chair covers” with “sofa cushions” hurt both engines.
Document frequency establishes that a term exists, but cannot ensure it preserves intent.

## Method and reproduction

This adapts [SIRA](https://github.com/facebookresearch/sira) to the existing English unigram indexes.
Qwen2.5-0.5B-Instruct ran locally in CPU bfloat16 with greedy decoding and at most
24 new tokens. The model revision is recorded in the JSON. The title and bullet prompt
is limited to 400 characters. We retain at most six novel analyzed words per input.
The upper frequency threshold is 10% of products, rechecked after enrichment. Query
terms must occur in the corresponding index. Both engines receive identical surface
forms selected with the S3 analyzer. OpenSearch uses its own English analyzer.
This does not implement the paper's phrase postings or its 35B model.

168 products, 17 fit queries and 8 load queries received terms. Generated product terms
go in a separate text field with weight 0.1. The original clause and optional expansion
clause (boost 0.3) share the same fields. The original index has no alias field.
S3 uses the existing tuned BM25F parameters and OpenSearch 2.19.1 uses tuned cross_fields.
Expanded requests can bypass the fused GPU path. All changes are in the experiment harness.

Generation finished before serving. CPU inference used batches of up to 16, with the
12 load prompts run separately. Timings include overlapping generation jobs and exclude
model startup. The saved JSON identifies the equivalent GitHub tree and public model ID
in place of the local commit and weights path. The cache digest includes unused proposals
from an earlier trace. Only the selected trace entered the benchmark.

Use pilot mode with 0.5B to check the workflow. Colab defaults to 3B and measures some
queries individually. Different devices and batching may change model outputs.
Use sample mode for the 48,639-product catalogue, 2,000 fit queries, 500 load texts
and three 30-second trials per rate. It needs a fresh high-RAM GPU runtime.
Keep prices at zero to leave costs unspecified. A sampled load sweep estimates cached
retrieval capacity only. Do not combine independent stage percentiles into end-to-end p99.
