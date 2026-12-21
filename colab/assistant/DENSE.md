# Dense retrieval on ESCI

This development comparison uses the same 240 fit queries, frozen assistant terms
and full 48,639-product ESCI sample index as [the lexical replay](README.md).
The queries and aggregate results have been seen before. Treat differences as
exploratory. The referee assigns zero gain to unjudged products, which can penalize
systems that retrieve different candidates.

## Results

| Retriever | nDCG@10 | + Qwen | Exact R@10 | + Qwen | Exact R@100 |
|---|---:|---:|---:|---:|---:|
| S3 BM25F | 0.50117 | 0.51421 | 0.44881 | 0.46952 | 0.77564 |
| Expanded S3 | 0.50939 | 0.54906 | 0.46270 | 0.50751 | 0.84576 |
| DenseOn | 0.52529 | 0.54744 | 0.46930 | 0.50592 | 0.79210 |
| S3 + DenseOn | 0.53926 | 0.54360 | 0.48583 | 0.50114 | 0.83014 |
| Expanded S3 + DenseOn | 0.56003 | 0.55574 | 0.50671 | 0.51612 | 0.85537 |

Against expanded S3, DenseOn added 110 judged exact pairs on 46 queries.
Keeping the whole union (160.5 IDs on average) covered 89.06% of exact
matches on a macro basis. At depth 100, fusion added 76 and displaced 36.
The paired 95% interval for the net gain spans −0.91 to +2.72 percentage points.
Against unexpanded S3, fusion added 150 and displaced 21, gaining 5.45 points
(95% interval +3.43 to +7.57). Reranking leaves Recall@100 unchanged.

See [quality](dense/quality.csv), [paired nDCG changes](dense/paired.csv),
[complementary recall](dense/complement.csv), [dense build and search](dense/cost.csv)
and [component latency](dense/latency.csv). S3 timings include local HTTP and
response parsing for three rounds. Cached terms exclude generation. The reranker
timing is a separate top-20 pass on expanded S3. Scores shared across systems
do not measure the latency of a live hybrid request.

## Reproduction

Use the repository's ESCI CPU environment with torch 2.6.0 and transformers
4.55.4. Model IDs and pinned revisions are in dense.py and rerank.py.
From the repository root, with the dataset, serving modules and bm25x available:

```bash
export SIRA_MINI=0 OPENBLAS_NUM_THREADS=1 RAYON_NUM_THREADS=4
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6 TOKENIZERS_PARALLELISM=false
mkdir -p results/dense
SIRA_ROUNDS=3 python -m colab.assistant.run esci s3
cp results/assistant/s3-baseline-candidates.json results/dense/bm25.json
cp results/assistant/s3-candidates.json results/dense/expanded.json
python -m colab.assistant.rerank results/dense/expanded.json results/dense/qwen.jsonl
python -m colab.assistant.dense denseon
python -m colab.assistant.fusion
python -m colab.assistant.dense_report
python -m unittest colab.assistant.test_dense
```

Use a fresh results/dense directory for a new experiment. Fusion resumes from
extra.jsonl only for an identical configuration. The archived runs include the
three original lists, two sets of reranker scores and dense timings. Extract at
the repository root to regenerate tables with just dense_report and the dataset.

## What was measured

* S3 uses the tuned multi-field BM25F request. Expansion uses the frozen terms
  at weight 0.3. DenseOn sees the original query and titles only, with
  query: and document: prefixes. Encode up to 64 tokens per title in BF16. Reuse identical
  titles, then restore every product ID. Pool the CLS token. Search every normalized FP32
  vector by dot product with stable catalogue-order ties.
* Each hybrid sums reciprocal ranks 1/(60+rank) over two lists of up to 100,
  with one-based ranks, lexical first on ties. Keep 100. The larger union is
  diagnostic. Only the fixed-depth list goes to reranking.
* Qwen3-Reranker-0.6B sees the original query and up to 48 title tokens. Sort
  the first 20 by yes minus no logits. Reuse one margin per query-product across
  methods, including the previous expanded replay. Ranks past 20 stay fixed.
* The referee computes graded nDCG@10 and macro recall of judged Exact products.
  judged10 is the average count with any judgment in the first ten. Paired
  intervals resample 240 query IDs with replacement 10,000 times, seed 42, without
  correction for multiple comparisons. Count columns sum query-product pairs.
  net_full_lists restricts the net recall change to full lexical lists.
* Warm serial CPU runs on shared EPYC 9V74 hardware. Dense latency includes
  encoding, exhaustive scoring and stable sort in process, one pass after five
  warmups. Matrix sizes count FP32 values only. Build seconds exclude model
  loading and disk serialization. Serial QPS is the reciprocal of mean time.
  The experiment does not establish matched-load throughput or GPU latency.
