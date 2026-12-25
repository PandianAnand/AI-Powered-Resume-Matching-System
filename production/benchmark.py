"""HTTP retrieval evaluation and concurrent-load measurement. No invented metrics."""
import argparse
import json
import math
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from statistics import mean
import urllib.request
from production.data import generate, QUERIES, relevance

METHODS = ("keyword","semantic","hybrid")

def metrics(ids, judgments, k=10):
    grades = [judgments.get(i,0) for i in ids[:k]]
    relevant = sum(v == 2 for v in judgments.values())
    hits = sum(v == 2 for v in grades)
    def dcg(g):
        return sum((2**v-1)/math.log2(i+2) for i,v in enumerate(g))
    ideal = dcg(sorted(judgments.values(),reverse=True)[:k])
    return {"precision":hits/k,"recall":hits/relevant if relevant else 0,
            "ndcg":dcg(grades)/ideal if ideal else 0}

def request(url, query, method):
    start = time.perf_counter()
    body = json.dumps({"query":query,"method":method,"top_k":10}).encode()
    req = urllib.request.Request(url.rstrip("/")+"/v1/search",body,{"Content-Type":"application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as res:
            payload = json.load(res)
        if not payload.get("synthetic"):
            raise ValueError("Unexpected dataset")
        return {"ids":[r["id"] for r in payload["results"]],"ms":(time.perf_counter()-start)*1000}
    except Exception as exc:
        return {"error":type(exc).__name__,"ms":(time.perf_counter()-start)*1000}

def evaluate(url):
    records = generate()
    out = {}
    for method in METHODS:
        rows = []
        for query,role,required in QUERIES:
            result = request(url,query,method)
            if "error" in result:
                raise RuntimeError(f"Evaluation request failed: {method}, {result['error']}")
            judgments = {r["id"]:relevance(r,role,required) for r in records}
            rows.append({"query":query,**metrics(result["ids"],judgments),"ms":result["ms"]})
        out[method] = {"mean":{k:mean(r[k] for r in rows) for k in ("precision","recall","ndcg")},"queries":rows}
    return out

def load(url, users, requests):
    start = time.perf_counter()
    def call(i):
        return request(url,QUERIES[i%len(QUERIES)][0],"hybrid")
    with ThreadPoolExecutor(max_workers=users) as pool:
        rows = list(pool.map(call,range(requests)))
    duration = time.perf_counter()-start
    times = sorted(r["ms"] for r in rows if "error" not in r)
    def percentile(p):
        return times[max(0,math.ceil(len(times)*p)-1)] if times else None
    return {"concurrency":users,"requests":requests,"successes":len(times),"error_rate":1-len(times)/requests,
            "successful_p50_ms":percentile(.5),"successful_p95_ms":percentile(.95),
            "successful_p99_ms":percentile(.99),"attempts_per_second":requests/duration,
            "successes_per_second":len(times)/duration,"duration_seconds":duration}

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url",default="http://127.0.0.1:8000")
    parser.add_argument("--users",type=int,default=8)
    parser.add_argument("--requests",type=int,default=100)
    args = parser.parse_args()
    if args.users < 1 or args.requests < 1:
        parser.error("users and requests must be positive")
    print(json.dumps({"dataset":"synthetic-v1-seed42","client_platform":platform.platform(),
                      "evaluation":evaluate(args.url),"warm_repeated_query_load":load(args.url,args.users,args.requests)},indent=2))
