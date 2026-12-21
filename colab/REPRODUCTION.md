# SIRA reproduction ledger

[Notebook](S3-SIRA-Reproduction.ipynb) · [Measured scores](reproduction.csv) · [Paper Table 2](https://arxiv.org/pdf/2605.06647)

## What ran

Full BM25X baselines use 5,183 SciFact documents and 300 test queries, 57,638 FiQA documents and 648 test queries, and 48,639 ESCI products with the same 240 fit queries as the embedded experiment. The pinned BM25X CPU extension uses Lucene scoring, Unicode stemming, k1 1.5 and b 0.75. Choose order 1 or 2 by training Recall@10 on SciFact and dev Recall@10 on FiQA. Both selected 1. ESCI uses fixed order 2. BEIR scores use binary relevance. ESCI uses graded nDCG and exact recall.

The CPU smoke test generated independent proposals with Qwen2.5-0.5B-Instruct at revision 7ae557604adf67be50417f59c2c2f167def9a775. It used the first 500 characters, a short prompt and greedy decoding capped at 24 tokens. It did not use the assistant dictionary. The small pools contain judgments for eight seeded queries each plus random distractors up to a minimum of 64 documents. These pools can greatly inflate scores. Order 2 is fixed. The full-index checks reuse only the eight query expansions per dataset with the selected full lexical index. Compare within each block only.

The small model sometimes generates generic or empty terms. On ESCI, it processed all 174 sampled products. Only 20 received usable new terms under the HTTP engines’ filter. BM25X accepted terms for 133 under its own filter. No full-catalogue 35B score has been measured.

## Remaining experiment

Use pilot35 to verify the GPU environment and full for the paper checkpoint. Both modes use per-ID inference with Qwen3.6-35B-A3B-FP8, disabled thinking and checkpointed batches. The task setting uses the authors’ claim and finance templates. The default prompt option selects their generic v06 templates. ESCI adds shopping constraints to v06. The full run includes 48,639 product prompts, 240 ESCI query prompts and the complete two BEIR evaluations. The authors’ public code is pinned at 57f9cbbe5d0a00c91a60f14f3532c8268edd6332. This harness uses BEIR archives, local vLLM and first-stage retrieval. It does not claim exact paper settings or evaluate reranking. No hosted service or external inference key is used.

To replay the extra full-index diagnostic from the shell, use the notebook dependencies, data and PYTHONPATH. From the repository root, store full baselines in results/reproduce and completed small outputs in results/mini. Run one dataset per process.

```bash
for name in scifact fiqa esci; do
    SIRA_MINI=0 SIRA_OUT=results/reproduce python -m colab.reproduce baseline "$name"
    SIRA_MINI=0 SIRA_OUT=results/mini python -m colab.reproduce check "$name"
done
```
