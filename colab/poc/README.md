# Assistant-generated expansion on ESCI

[All 20 quality measurements](results.csv) · CPU, top 100, 48,639 products, 120 fit queries

Query expansion raised exact Recall@100 by 6.60 percentage points on S3 (paired 95% interval
+3.54 to +10.24) and 4.64 on OpenSearch (+2.45 to +7.27). The S3 nDCG@10 difference
was +0.0242 (−0.0040 to +0.0530). OpenSearch gained +0.0431 (+0.0221 to +0.0660).
The two engines' query-expanded scores overlap in a paired comparison on both metrics.
The top-10 gain on S3 is uncertain. On S3, “nylon sweatpants men” gained 0.6444
with both expansions, while “3 inch hair clips” lost 0.4488.

## What was measured

The assistant wrote 113 reusable title rules from frequent catalogue terms before seeing the
query list. It then supplied proposed phrases for queries using only the text, with abstentions.
Commits 802c5e4 (title rules) and c88f4ef (queries) preceded evaluation. The data are the next
120 IDs after the first 24-query pilot in a seeded permutation of the ESCI sample's sorted
training IDs. They are development data and may overlap earlier tuning work. No test labels
were used. The assistant saw the queries together and did not generate 48,639 individual product
descriptions. This tests the value of these specific proposals. It cannot predict Qwen accuracy,
end-to-end latency or the cost of generating expansions.

S3 and OpenSearch use the existing tuned templates over HTTP. The shared unigram filter
kept terms for 110 queries and 10,904 products. New query terms have boost 0.3 and the
alias field has weight 0.1. The filter uses the S3 analyzer and a 10% frequency ceiling.

The comparison uses the [authors' BM25X implementation](https://github.com/facebookresearch/sira/tree/57f9cbbe5d0a00c91a60f14f3532c8268edd6332/src/sira/bm25x)
on the same five fields concatenated once, with its own tokenizer, phrase filtering,
enrichment and weighted retrieval. It uses a 5% ceiling and 0.5 boost. Compare orders within
BM25X. Its scoring parameters and field treatment differ from the other engines.
With both expansions, adding bigrams changed nDCG by −0.00646 (−0.03634 to +0.02042)
and exact Recall@100 by +0.00523 (−0.00075 to +0.01192) versus unigrams.
Including up to four terms changed nDCG by −0.01306 (−0.04526 to +0.01801).
This is a retrieval ablation without the authors' LLM or reranker.

CSV intervals use 2,000 paired query bootstrap samples with seed 42 against each
backend's own unexpanded baseline. Wins and losses refer to nDCG@10. All 120 queries
had an exact judgment. Intervals are exploratory and unadjusted for multiple comparisons.

## Replay

From the repository root on Linux with Python 3.12, Rust, the repository requirements,
aiohttp, and a local OpenSearch 2.19.1 distribution, set OS_HOME to its extracted path.
Use an unprivileged user. Run backends sequentially to bound peak RAM.

```bash
python -c 'from referee import loader; loader.fetch(); loader.build_esci_sample()'
ref=$(mktemp -d)
git clone https://github.com/facebookresearch/sira.git "$ref"
git -C "$ref" checkout 57f9cbbe5d0a00c91a60f14f3532c8268edd6332
src="$ref/src/sira/bm25x/python"
cargo build --manifest-path "$src/Cargo.toml" --release --no-default-features
cp "$src/target/release/libbm25x.so" "$ref/bm25x.so"
export PYTHONPATH="$ref" RAYON_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
for target in s3 opensearch 1 2 4; do
    python -m colab.poc.run "$target" || exit 1
done
```

Per-query metrics are written under results/poc. Use colab.matched_report.interval on
the per-query scores to compare any pair. The initial unigram filter was populated in
one batch. Larger orders used chunks of 4,096 to reduce temporary memory.

## Warm serial latency

[Colab notebook](https://colab.research.google.com/github/hanialshater/s3-search/blob/154b66dfe620a31ffc7d57ef0c28c185f053c301/colab/S3-SIRA-Live.ipynb) · [Measured CPU percentiles in ms](latency.csv)

Set SIRA_ROUNDS=10 for the s3 and opensearch replay commands above. On this shared
AMD EPYC 9V74 CPU host each engine ran separately with eight CPUs available to the
service. OpenSearch used a 1 GB heap. Each original or enriched index received both
quality passes first. For ten rounds we shuffled original and cached requests across
the 120 queries, one outstanding at a time. This gives 1,200 observations per cell.
The client timed expansion lookup, request construction, a fresh loopback HTTP
connection, top-100 retrieval and JSON decoding. Cached refers to a local dictionary
of filtered expansion terms. Search still runs. Aliases indicates document expansion.
The percentiles describe this run only. The queries repeat, the indexes run sequentially
and this does not establish capacity, tail latency under load or latency at matched quality.

The live mode replaces the query proposals with local Qwen output and adds one fresh
model call per query per engine and index to measure actual miss latency. Full mode
also generates document proposals offline. Neither GPU mode was measured on this host.

## Embedded assistant replay

[Open the notebook](https://colab.research.google.com/github/hanialshater/s3-search/blob/bench/sira-colab/colab/S3-SIRA-Embedded.ipynb).
Use a fresh high-RAM Colab runtime and Run all. No inference credentials or model weights
are required. The notebook embeds the decisions and exports products.csv and queries.csv
with raw phrases and filtered terms. Enable NGRAMS for the additional BM25X comparisons.

This is a separate development experiment with 240 fit queries, seeded positions 25–264.
It retains the original 120 and adds the next 120. The catalogue vocabulary was frozen in
c6397c0 before the new queries in 5b83da7. The assistant supplied 360 shared title rules
and reviewed 60 additional products sampled from rule misses with seed 2026. Individual
proposals were supplied for 53. Of 33,127 products with proposals, 25,694 kept at least
one alias. Of 225 queries with proposals, 224 changed on each index. No model generated
unique descriptions for the entire catalogue. Treat the results as exploratory.

### CPU phrase experiment on the 240-query replay

[20 runs and paired contrasts](paired-240.csv). The first 20 rows compare each arm
with its own baseline. The rest isolate phrase order, adding document terms to
expanded queries, and the difference between the two expanded HTTP engines.
Each delta subtracts the reference. Intervals use 10,000 paired query bootstrap
draws with seed 42, sorted numeric query IDs and unadjusted 2.5/97.5 percentiles.
Recall refers to exact Recall@100 and nDCG to nDCG@10.

The 12 new BM25X runs used the pinned Rust extension on CPU with four Rayon threads.
The eight S3 and OpenSearch results come from the earlier embedded run with identical
inputs. BM25X uses concatenated fields and different filtering and scoring. Only
comparisons within BM25X isolate a change in maximum phrase order, which also
affects candidate filtering. With both expansions, going from unigrams to order four
changed nDCG by -0.0223 and recall by +0.0043. The recall interval includes zero.
These results cover frozen proposals and development queries only.

Of 26 upstream Python binding tests, 25 passed. The concurrent indexing timing test
test_releases_gil missed its speedup threshold on two runs. No throughput inference
is made from this experiment.
