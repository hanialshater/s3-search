# G4 hybrid benchmark

[Open S3-G4.ipynb in Colab](https://colab.research.google.com/github/hanialshater/s3-search/blob/bench/g4-hybrid/colab/S3-G4.ipynb)

Select the G4 runtime. Start in quick mode to check dependencies. Use standard
for the 240-query replay, or full for all depths, extra option permutations,
binary and four-class readouts and the million-title vector build. Set SAVE_DRIVE
to persist run files. Change RUN_ID for a clean comparison.

The runner uses S3's public search API and torch on the same device. Host
materialization of the lexical top 100 remains part of latency. The held-out
student experiment uses unexpanded queries because frozen assistant terms
cover only the replay. Tree and neural student timings exclude feature
preparation. Load sweeps compare the two lexical HTTP servers. Vector capacity
runs exclude text encoding and lexical work. Only live_* rows directly time
retrieval plus reranking. All quality data comes from ESCI fit queries.

CPU checks during development used the existing 48,639-product matrix and
12 replay queries. All hybrid rankings matched the prior CPU replay. All 12
resident Qwen 0.6B results matched the staged evaluation. Both HTTP servers
completed 25 and 100 requests/s smoke tests. Student plumbing was exercised
with earlier Flash scores and rank proxies for lexical scores on a separate
small fixture. No student quality or GPU performance claim follows from these checks.

The GPU run uses the installed Colab PyTorch stack. Record any skipped models
from issues.json and check GPU telemetry and package versions before comparing
runs. Only the FP8 storage round trip is evaluated. Model inference uses BF16.
