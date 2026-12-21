# Decider Flash versus Qwen on ESCI

Every method starts with [expanded S3 BM25F + DenseOn](DENSE.md) on the same
240 development queries and full 48,639-product index. Both rerankers see the
original query and the same top 20 titles, truncated at 48 Qwen tokenizer
tokens. Positions 21–100 stay fixed.

* Qwen3-Reranker-0.6B scores each pair independently in a batch with a shared
  query prefix. Rank by the yes minus no logit. We replay the actual hybrid
  batch, so minor BF16 rounding differences from reused scores are possible.
* Perplexity Decider Flash v1.3 (4B) answers a single multiple-choice question
  per query. Rank by option logits, with a reproducible shuffle of the 20
  options to hide the original order. Scores depend on the alternatives.
  One permutation per query leaves possible position effects. Model size,
  training, prompt and scoring all change together. This experiment cannot
  isolate the effect of listwise scoring or represent 27B Decider.
* Time warm serial requests on shared EPYC CPUs. Retrieval includes local S3
  HTTP with cached expansion, DenseOn encoding, exact scan and reciprocal rank
  fusion in sequence. Reranking times cover preparing inputs and scoring, with
  models loaded and titles in memory. Qwen ran partly alongside downloads and
  CPU setup. Flash used PyTorch fallback kernels and memory-mapped weights.
  Stages run separately, so their percentiles do not give end-to-end tails.
* Use the referee's graded nDCG and macro exact recall. Unjudged products earn
  zero gain. Paired 95% intervals use 10,000 bootstrap samples of queries, seed
  42, without multiplicity adjustment. The development labels are incomplete.

## Replay

Follow DENSE.md through generating the first-stage lists and matrix. Use the
original CPU environment with six OMP and MKL threads. Set QWEN and DENSEON
to local directories for the pinned reranker and DenseOn checkpoints.

```bash
python -m colab.assistant.decider qwen "$QWEN"
python -m colab.assistant.hybrid_latency "$DENSEON"
```

For Flash, use the [pinned checkpoint and supplied Python source](https://huggingface.co/perplexity-ai/pplx-decider-flash-v1.3/tree/3df8d577c17facbdc995536bfb65785f1582a1e6)
in FLASH. Review the checkpoint source before importing. In a separate environment
use torch 2.6.0 CPU, transformers 5.17.0, tokenizers 0.23.3, huggingface-hub 1.31.0
and safetensors 0.8.0. The adapter loads only the text backbone, uses the release
encoder and noncausal attention hook, and projects the marker state in FP32.
Use an empty results/decider directory for a fresh experiment. The Flash command
resumes interrupted runs only when inputs and settings are unchanged.

```bash
PYTHONPATH="$FLASH/source/src:$PYTHONPATH" python -m colab.assistant.decider flash "$QWEN" --flash "$FLASH"
python -m colab.assistant.decider_report
```

For the single-field control run in the Qwen environment:

```bash
python -m colab.assistant.title_bm25 --engine-request=referee/requests/title-only.json '--engine-bm25={"k1":1.2,"b":{"product_title":0.75}}'
python -m colab.assistant.decider_comparison
```

## Results on all 240 queries

| System | nDCG@10 | Exact recall@10 | Exact recall@100 | Stage p50 | Stage p99 |
|---|---:|---:|---:|---:|---:|
| Title BM25 | .4616 | .4186 | .7454 | 9.11 ms | 20.90 ms |
| Expanded BM25F + DenseOn | .5600 | .5067 | .8554 | 54.71 ms | 274.55 ms |
| Hybrid + Qwen | .5558 | .5161 | .8554 | 2.44 s | 3.76 s |
| Hybrid + Decider Flash | .6109 | .5368 | .8554 | 15.84 s | 21.46 s |

The last two timings cover reranking alone. Flash improved nDCG@10 by .0509
over the hybrid (95% interval .0275 to .0746) and .0551 over Qwen (.0355 to
.0746). Its Recall@10 advantage over Qwen was less certain (−.0017 to .0415).
Flash resumed after 97 queries with a fresh warmup. The hybrid replay matched
every frozen ranking. The other Qwen rows reuse the earlier frozen scores.

[Full comparison](decider-comparison.csv) · [Stage timings](decider-summary.csv) ·
[Paired intervals](decider-paired.csv) · [All query measurements for both rerankers](decider-progress.csv)

In the CSV, title_bm25 is single-field BM25 and bm25 is tuned multi-field BM25F.
