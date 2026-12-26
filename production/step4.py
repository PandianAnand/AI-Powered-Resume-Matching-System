"""Reproducible localhost benchmark: no calls to the public Azure deployment."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import math
import os
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
import urllib.request

from production.benchmark import metrics, request
from production.data import generate, QUERIES, relevance
from production.retrieval import METHODS

# Frozen additional synthetic queries; authored without observing their search results.
# Rule-derived labels, not independent human judgments.
EXTRA = [
    ("Develop Java services that communicate across multiple machines", "Backend engineering", ("Java", "distributed systems")),
    ("Package Python applications for reproducible execution in containers", "Backend engineering", ("Python", "Docker")),
    ("Train neural models and assess uncertainty using statistical methods", "Data science", ("PyTorch", "statistics")),
    ("Extract records from relational tables and build predictive models", "Data science", ("SQL", "predictive modeling")),
    ("Reconcile ledger discrepancies and plan future expenditures", "Finance", ("reconciliation", "budgeting")),
    ("Use spreadsheets to estimate future business performance", "Finance", ("Excel", "forecasting")),
    ("Write promotional material and improve organic search visibility", "Marketing", ("copywriting", "SEO")),
    ("Measure social channel performance and communicate brand identity", "Marketing", ("analytics", "social media", "branding")),
    ("Administer wages and help newly hired employees settle in", "People operations", ("payroll", "onboarding")),
    ("Design components in computer-aided tools and build trial versions", "Mechanical engineering", ("CAD", "prototyping")),
    ("Protect communication networks and evaluate encryption techniques", "Security engineering", ("network security", "cryptography")),
    ("Maintain container orchestration with automated delivery and observability", "Platform engineering", ("Kubernetes", "CI/CD", "monitoring")),
]

def percentile(values, p):
    values = sorted(values)
    return values[max(0, math.ceil(len(values)*p)-1)] if values else None

def evaluate(url):
    records = generate()
    output = {}
    for label, queries in (("development", QUERIES), ("additional", EXTRA)):
        output[label] = {}
        for method in METHODS:
            rows = []
            for query, role, skills in queries:
                judgments = {r["id"]: relevance(r,role,skills) for r in records}
                result = request(url,query,method)
                if "error" in result:
                    raise RuntimeError(f"Evaluation failed: {label}/{method}: {result['error']}")
                n = sum(g == 2 for g in judgments.values())
                if not n:
                    raise ValueError("Query has no fully relevant records")
                ids = result["ids"]
                if len(set(ids)) != len(ids) or any(i not in judgments for i in ids):
                    raise ValueError("Invalid retrieval IDs")
                hits = sum(judgments[i] == 2 for i in ids[:10])
                rows.append({"query":query,"relevant_total":n,"recall_ceiling":min(n,10)/n,
                             "attainable_recall":hits/min(n,10),**metrics(ids,judgments),
                             "latency_ms":result["ms"]})
            keys = ("precision","recall","ndcg","recall_ceiling","attainable_recall")
            output[label][method] = {"mean":{k:statistics.mean(x[k] for x in rows) for k in keys},"queries":rows}
    return output

def workload(url, method, concurrency, count, seed=2026):
    rng = random.Random(seed)
    queries = [rng.choice(EXTRA)[0] for _ in range(count)]
    start = time.perf_counter()
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        results = list(pool.map(lambda q: request(url,q,method), queries))
    elapsed = time.perf_counter()-start
    success = [x["ms"] for x in results if "error" not in x]
    errors = Counter(x["error"] for x in results if "error" in x)
    return {"method":method,"concurrency":concurrency,"requests":count,"successes":len(success),
            "errors":dict(errors),"error_rate":1-len(success)/count,
            "p50_ms":percentile(success,.5),"p95_ms":percentile(success,.95),
            "p99_ms":percentile(success,.99),"all_attempt_p95_ms":percentile([x["ms"] for x in results],.95),
            "success_rps":len(success)/elapsed,"attempt_rps":count/elapsed,"seconds":elapsed}

def run(out):
    url = "http://127.0.0.1:8765"
    out.mkdir(parents=True,exist_ok=True)
    data = {"commit":os.getenv("GITHUB_SHA","local"),"run_id":os.getenv("GITHUB_RUN_ID","local"),
            "platform":platform.platform(),"logical_cpus":os.cpu_count(),"corpus_size":2714,
            "query_count":len(QUERIES)+len(EXTRA),"modes":{}}
    for capacity in (128,0):
        env = {**os.environ,"CACHE_CAPACITY":str(capacity),"SEARCHES_PER_MINUTE":"0",
               "OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","DEMO_DB":str(out/"demo.db")}
        start = time.perf_counter()
        with (out/f"server-{capacity}.log").open("w") as log:
            server = subprocess.Popen([sys.executable,"-m","uvicorn","production.api:app","--host","127.0.0.1",
                                       "--port","8765","--workers","1"],env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(300):
                    if server.poll() is not None:
                        raise RuntimeError("Server exited before readiness")
                    try:
                        with urllib.request.urlopen(url+"/health",timeout=2) as res:
                            health = json.load(res)
                        if health.get("records")==2714 and health.get("synthetic") is True:
                            break
                    except Exception:
                        time.sleep(1)
                else:
                    raise TimeoutError("Health endpoint not ready")
                mode = {"startup_seconds":time.perf_counter()-start}
                if capacity:
                    data["evaluation"] = evaluate(url)
                # Prime the same workload queries for both modes. With capacity=0 these are not cached.
                for method in METHODS:
                    for query,_,_ in EXTRA:
                        result = request(url,query,method)
                        if "error" in result:
                            raise RuntimeError(f"Warmup failed: {method}: {result['error']}")
                cases = [(m,1,24) for m in METHODS]
                cases += [("hybrid",8,100),("hybrid",32,100),("hybrid",100,100),("reranked",4,24)]
                mode["workloads"] = [workload(url,*case) for case in cases]
                with urllib.request.urlopen(url+"/metrics",timeout=15) as res:
                    mode["telemetry"] = json.load(res)
                data["modes"][str(capacity)] = mode
            finally:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    return data

def render(data):
    lines = ["## Step 4: measured retrieval and performance report","",
             f"Commit: `{data['commit']}` | Run: {data['run_id']} | {data['logical_cpus']} logical CPUs",
             f"Corpus: {data['corpus_size']:,} synthetic profiles; {data['query_count']} queries. Localhost CPU runner, not Azure.", "",
             "### Retrieval quality (rule-based synthetic labels)", "",
             "| Query split | Method | P@10 | R@10 | nDCG@10 | R@10 ceiling | Attainable recall |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for split,methods in data["evaluation"].items():
        for method,row in methods.items():
            m=row["mean"]
            lines.append(f"| {split} | {method} | {m['precision']:.3f} | {m['recall']:.3f} | {m['ndcg']:.3f} | {m['recall_ceiling']:.3f} | {m['attainable_recall']:.3f} |")
    lines += ["","### HTTP load and caching","",
              "| Cache capacity | Method | Workers | OK / total | Error rate | P50 ms | P95 ms | P99 ms | Success/s |",
              "|---:|---|---:|---:|---:|---:|---:|---:|---:|"]
    def fmt(v):
        return f"{v:.2f}" if v is not None else "N/A"
    for cap,mode in data["modes"].items():
        for w in mode["workloads"]:
            lines.append(f"| {cap} | {w['method']} | {w['concurrency']} | {w['successes']}/{w['requests']} | {w['error_rate']:.1%} | {fmt(w['p50_ms'])} | {fmt(w['p95_ms'])} | {fmt(w['p99_ms'])} | {w['success_rps']:.2f} |")
    lines += ["","### Startup and limitations",""]
    for cap,mode in data["modes"].items():
        lines.append(f"- Cache capacity {cap}: startup to readiness {mode['startup_seconds']:.2f} s.")
    lines += ["","The first startup builds a local index (and may download models); the second reuses it. These times are not comparable cold starts.",
              "Latency percentiles use successful attempts only; errors and throughput are reported separately. Workers are client concurrency limits, not guaranteed simultaneous in-flight requests. Eight server slots intentionally reject overload. The workload repeats 12 queries, so cache gains are not representative of arbitrary traffic.",
              "Recall@10 is bounded when there are more than ten fully relevant profiles. Attainable recall divides hits by min(10, relevant count). Additional queries are AI-authored and frozen before execution; labels remain synthetic rules, not human judgments. No production or hiring-quality claims.",
              "Full per-query measurements, failure counts, dependencies, CPU and memory details are in the run artifacts."]
    return "\n".join(lines)+"\n"

if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,default=Path("step4-results"))
    args=parser.parse_args()
    data=run(args.out)
    (args.out/"results.json").write_text(json.dumps(data,indent=2))
    (args.out/"report.md").write_text(render(data))
    print(render(data))
