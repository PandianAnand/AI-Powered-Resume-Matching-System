# TalentSearch: synthetic retrieval service (v0.1)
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
First startup downloads MiniLM and indexes the synthetic corpus. Internet access and sufficient memory are required. Open http://localhost:8000 and /docs. Stop the server before running integration tests if sharing the same database.

```sh
docker build -t talentsearch-demo .
docker run --rm -p 127.0.0.1:8000:8000 -v talentsearch-runtime:/app/runtime -v talentsearch-model:/app/cache talentsearch-demo
```
For hosted demos, deploy this Dockerfile as a single Linux instance on a container host, use HTTPS, expose only the application port, set PORT if required, configure persistent storage for runtime and model cache, and set startup timeout to accommodate indexing. Do not expose the database. Set platform rate limits and budgets before public exposure. Deployment has not been performed; no cloud account or URL is implied.

## API
POST /v1/search accepts query (3–2000 characters), method (keyword, semantic, hybrid), and top_k (1–50).
```sh
curl -X POST http://localhost:8000/v1/search -H 'Content-Type: application/json' -d '{"query":"Python REST APIs","method":"hybrid","top_k":5}'
```
GET /health reports initialized record count. Scores are raw BM25, cosine similarity or reciprocal rank fusion scores, not probabilities and not comparable across methods. Lexical skill matches are exact token matches, not semantic explanations.

## Evaluation
```sh
python -m pytest -q
RUN_MILVUS_INTEGRATION=1 python -m pytest -q
python -m production.benchmark --users 8 --requests 100 > benchmark-results.json
python -m production.benchmark --users 100 --requests 500 > benchmark-results-100.json
```
The benchmark compares three retrieval methods against the same corpus and 12 fixed queries. Grade 2 means the fictional role matches and all required skills appear; grade 1 means partial skill overlap within the same role. Precision and recall count grade 2 only; nDCG uses graded relevance. Recall@10 is bounded by the number of relevant profiles. Query labels are a synthetic rule-based proxy, not independent human annotation or a held-out real-world test. Do not tune on these queries and report them as held-out. Add independently authored and adjudicated queries before making generalization claims.

Load testing repeats warm queries after evaluation, counts all failed attempts (including overload 503s), and reports latency percentiles for successful requests separately. Record server CPU, RAM, OS, package versions, model revision, commit SHA, deployment region and cold-start timing with any report. No measured results are claimed until executed.

## Design and limitations
The original notebook uses all-MiniLM-L6-v2 and Milvus Lite. This extension retains 384-dimensional embeddings and cosine similarity, adds a deterministic BM25 baseline and reciprocal rank fusion, uses a persistent file index, bounds search concurrency and logs timings without query content. Single-process Lite is a small-demo choice, not a distributed production database. The fixed collection name assumes the bundled generator and model; change the collection version or remove the local demo DB when changing either. Exact dependency versions are specified for the initial compatibility target, not a complete lockfile; model revision is not pinned. The UI uses plain HTML and JavaScript to keep deployment small. No auth, distributed database, external monitoring, cross-encoder or automatic cloud deployment yet.
