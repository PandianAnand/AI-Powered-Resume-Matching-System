# TalentSearch — reproducible benchmarks

Run the [Step 4 controlled benchmark](../../actions/workflows/step4-benchmark.yml) on the production-demo-v1 branch. It uses a temporary localhost server on the GitHub runner; no requests are sent to Azure. Results are uploaded as step4-measured-results and, if the repository's permissions permit, posted to draft PR #1. Do not claim measured numbers until the workflow runs successfully. Previous measured-benchmark and unit-coverage artifacts are available in [CI run 51907422539](../../actions/runs/51907422539).

## Protocol
- Same deterministic 2,714 synthetic profiles, four retrieval methods, top 10.
- 12 original queries and 12 additional AI-authored queries frozen before execution; full relevance grades from role and required skill rules. These are not independent human annotations.
- Report macro precision, recall, nDCG, recall ceiling and attainable recall for each split.
- Compare cache capacity 128 against 0 in separate server processes. Both are primed with the same queries; each case uses a deterministic sequence.
- Single-worker test for all four methods; hybrid client worker counts 8, 32, 100; reranked 4. Requests are finite batches, not a sustained soak test. The server admits eight searches at a time; overload failures are part of the result.
- Record successful HTTP p50/p95/p99, all-attempt p95 in JSON, throughput, error rate and error types, startup readiness, CPU, RAM, software versions and git SHA. Local HTTP includes loopback and serialization but not Azure network latency.
- Cache warm workloads are favorable to repeated queries; they are not representative of arbitrary production traffic. First startup can build/download, second reuses the local index; do not claim a cache startup improvement.
- No real resumes or hiring decisions. No generalization to real recruiting. Model revisions are not locked. Independent human relevance judgments remain future work.

## Local reproduction
Install dependencies as in PRODUCTION.md and run:
```sh
python -m production.step4 --out step4-results
```
The script starts and stops two local server processes on port 8765 and writes raw JSON plus Markdown. Use a fresh output directory for a first-start measurement. It does not require cloud access.
