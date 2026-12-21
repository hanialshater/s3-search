# Query expansion on the original indexes

The assistant supplied terms for every query. SciFact and FiQA terms were written from
the query text, grouped in batches. The 240 ESCI queries carry forward 225 previous
proposals and add suggestions for 15 previous abstentions. Each row contains an ID,
a query digest and whitespace-separated terms. Rows were committed in aaaa7a8 before
running this comparison. The words are search hypotheses and can be wrong.
No per-query relevance labels were supplied for term generation. Earlier aggregate
results and some examples were already known. This is exploratory evaluation on
public benchmarks with possible model pretraining overlap.

[Scores and confidence intervals](summary.csv) include unchanged queries. The change
is expanded minus original. Each interval uses the 2.5 and 97.5 percentiles from
10,000 paired bootstrap resamples of query IDs, seed 42, without multiplicity adjustment.
For BEIR, exact recall means recall of binary positives. ESCI uses exact product
matches for recall and graded gains for nDCG.

Use the environment and datasets from the baseline mode of the reproduction notebook.
From the repository root, set PYTHONPATH to include the built bm25x extension and set
OS_HOME to the extracted OpenSearch 2.19.1 installation. Run one backend at a time.

```bash
export SIRA_MINI=0 RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4
for d in scifact fiqa esci; do python -m colab.assistant.run "$d" bm25x || exit 1; done
for e in s3 opensearch; do python -m colab.assistant.run esci "$e" || exit 1; done
python -m colab.assistant.report
```

All runs use the original documents, top 100, no neural reranking and no online
inference. BM25X uses the previous selected unigrams for BEIR and bigrams on ESCI,
5% document frequency ceiling and expansion weight 0.5. The S3 and OpenSearch
templates use a 10% ceiling and 0.3 boost. The filter can discard every proposal.
Compare within each backend. The two HTTP engines retain the original field structure
and BM25X concatenates fields. See results/assistant/queries.csv for per-query terms
and score differences after replay.

Relative to the earlier replay, S3 and BM25X reproduced all baseline scores.
OpenSearch baseline nDCG changed on 15 queries (mean 0.47312 previously,
0.47249 here). Its baseline exact Recall@100 was unchanged. Use same-run pairs.
The 225 previous proposals were split into individual words here, which also
changes BM25X filtering compared with the earlier phrase lists. For S3 those
225 rankings have identical nDCG scores in both runs. On the other 15 queries
S3 mean nDCG changed from 0.36951 to 0.26733.
