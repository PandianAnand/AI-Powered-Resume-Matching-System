# TalentSearch: synthetic retrieval service (v0.2)
An independent portfolio extension of the notebook. The web app searches 2,714 generated fictional profiles. It does not make hiring decisions, predict candidate suitability, process actual resumes, or claim results from CEI America. No company files are needed. Existing notebook outputs are not included in the application image; review the original notebook for personal or proprietary information before sharing it.

## Run locally
Use Python 3.11 on Linux, or Docker (Linux image; amd64 recommended).
```sh
python -m venv .venv
source .venv/bin/activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt -r requirements-test.txt
python -m uvicorn production.api:app --host 127.0.0.1 --port 8000 --workers 1
```
For a local Python run, first startup downloads MiniLM and the MS MARCO cross-encoder and indexes the synthetic corpus. Internet access and sufficient memory are required. Open http://localhost:8000 and /docs. Stop the server before running integration tests if sharing the same database.

```sh
docker build -t talentsearch-demo .
docker run --rm -p 127.0.0.1:8000:8000 talentsearch-demo
```
For hosted demos, deploy this Dockerfile as a single Linux instance on a container host, use HTTPS, expose only the application port, set PORT if required, configure persistent storage for runtime and model cache, and set startup timeout to accommodate indexing. Do not expose the database. Set platform rate limits and budgets before public exposure. Deployment has not been performed; no cloud account or URL is implied.

## API
POST /v1/search accepts query (3–2000 characters), method (keyword, semantic, hybrid, reranked), and top_k (1–50).
```sh
curl -X POST http://localhost:8000/v1/search -H 'Content-Type: application/json' -d '{"query":"Python REST APIs","method":"hybrid","top_k":5}'
```
GET /health reports initialized record count. Scores are raw BM25, cosine similarity, reciprocal rank fusion or cross-encoder scores, not probabilities and not comparable across methods. Lexical skill matches are exact token matches, not semantic explanations.

## Evaluation
```sh
python -m pytest -q
RUN_MILVUS_INTEGRATION=1 python -m pytest -q
python -m production.benchmark --users 8 --requests 100 > benchmark-results.json
python -m production.benchmark --users 100 --requests 500 > benchmark-results-100.json
```
The benchmark compares four retrieval methods against the same corpus and 12 fixed queries. Grade 2 means the fictional role matches and all required skills appear; grade 1 means partial skill overlap within the same role. Precision and recall count grade 2 only; nDCG uses graded relevance. Recall@10 is bounded by the number of relevant profiles. Query labels are a synthetic rule-based proxy, not independent human annotation or a held-out real-world test. Do not tune on these queries and report them as held-out. Add independently authored and adjudicated queries before making generalization claims.

Load testing repeats warm queries after evaluation, counts all failed attempts (including overload 503s), and reports latency percentiles for successful requests separately. Record server CPU, RAM, OS, package versions, model revision, commit SHA, deployment region and cold-start timing with any report. No measured results are claimed until executed.

## Design and limitations
The original notebook uses all-MiniLM-L6-v2 and Milvus Lite. This extension retains 384-dimensional embeddings and cosine similarity, adds a deterministic BM25 baseline and reciprocal rank fusion, uses a persistent file index, bounds search concurrency and logs timings without query content. Single-process Lite is a small-demo choice, not a distributed production database. Collection identity is derived from corpus content and model name; model revision is not fingerprinted. Exact dependency versions are specified for the initial compatibility target, not a complete lockfile; model revision is not pinned. The UI uses plain HTML and JavaScript to keep deployment small. No auth, distributed database, external monitoring or automatic cloud deployment yet.

## Advanced retrieval and reliability (v0.2)
The reranked mode applies a CPU MS MARCO MiniLM cross-encoder to the top 50 hybrid candidates; its output is a raw relevance score, not a probability. It may improve ordering at the cost of additional compute; quality gains are not assumed. The BM25 inverted index visits matching postings instead of scanning the entire corpus. Bounded process-local LRU caches store SHA-256 query keys and vectors/rankings; hashes are not anonymization, so do not submit sensitive queries. CACHE_CAPACITY=0 disables both caches. Cached ranking results share top-k slices; all HTTP requests limit k to 50. Failures are not cached. The service admits at most eight search requests, returns 503 on overload or model error, and retries on subsequent requests rather than hiding errors.

GET /metrics returns bounded counters, successful-request latency buckets and cache statistics. GET /dashboard displays them with five-second refresh. Metrics reset on restart, omit validation failures and do not include raw queries. No external monitoring stack or public access control is configured; restrict access and rate-limit before public exposure. Tests cover cache eviction, reranking, overload and recovery, and real model/index reload.

GitHub Actions runs coverage and real HTTP benchmarks and uploads artifacts named unit-coverage and measured-benchmark. The run summary prints measured quality and latency; reports also capture runner CPU, memory, dependencies and startup time. The varied-query workload appends unique markers to avoid exact ranking-cache hits; it is not a realistic production traffic distribution. CI measurements are local runner measurements, not cloud deployment metrics. The benchmark still uses synthetic rule-based relevance labels; independent adjudication and a separate test set remain outstanding.

## Cloud deployment
See [DEPLOYMENT.md](DEPLOYMENT.md) for the Render Blueprint, Docker image warmup, rate limits, deployment verification and cost controls. No live service is provisioned by these repository changes.
