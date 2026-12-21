# Dense retrieval on ESCI

This development comparison uses the same 240 fit queries, frozen assistant terms
and full 48,639-product ESCI sample index as [the lexical replay](README.md).
The queries and aggregate results have been seen before. Treat differences as
exploratory. The referee assigns zero gain to unjudged products, which can penalize
systems that retrieve different candidates.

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
for model in bge denseon qwenemb; do
  python -m colab.assistant.dense "$model" || exit 1
done
python -m colab.assistant.fusion
python -m colab.assistant.dense_report
python -m unittest colab.assistant.test_dense
```

Use a fresh results/dense directory for a new experiment. Fusion resumes from
extra.jsonl only for an identical configuration. The archived runs include the
five original lists, two sets of reranker scores and dense timings. Extract at
the repository root to regenerate tables with just dense_report and the dataset.

## What was measured

* S3 uses the tuned multi-field BM25F request. Expansion uses the frozen terms
  at weight 0.3. All dense models see the original query and titles only, with
  model-specific prompts. Encode up to 64 tokens per title in BF16. Reuse identical
  titles, then restore every product ID. Pool CLS for BGE-small-en-v1.5 and DenseOn,
  last nonpadding token for Qwen3-Embedding-0.6B. Search every normalized FP32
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
