"""Actual loopback HTTP comparison, same admission limit and cache disabled."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import urllib.request
from statistics import mean
from production.benchmark import metrics,request,load
from production.data import generate,relevance

QUERIES=[
("Develop Java services that communicate across multiple machines","Backend engineering",("Java","distributed systems")),
("Package Python applications for reproducible execution in containers","Backend engineering",("Python","Docker")),
("Train neural models and assess uncertainty using statistical methods","Data science",("PyTorch","statistics")),
("Extract records from relational tables and build predictive models","Data science",("SQL","predictive modeling")),
("Reconcile ledger discrepancies and plan future expenditures","Finance",("reconciliation","budgeting")),
("Use spreadsheets to estimate future business performance","Finance",("Excel","forecasting")),
("Write promotional material and improve organic search visibility","Marketing",("copywriting","SEO")),
("Measure social channel performance and communicate brand identity","Marketing",("analytics","social media","branding")),
("Administer wages and help newly hired employees settle in","People operations",("payroll","onboarding")),
("Design components in computer-aided tools and build trial versions","Mechanical engineering",("CAD","prototyping")),
("Protect communication networks and evaluate encryption techniques","Security engineering",("network security","cryptography")),
("Maintain container orchestration with automated delivery and observability","Platform engineering",("Kubernetes","CI/CD","monitoring")),
]

def get(base,path):
    with urllib.request.urlopen(base+path,timeout=5) as res:
        return json.load(res)

def run(out,model_dir):
    base="http://127.0.0.1:8766"
    out.mkdir(parents=True,exist_ok=True)
    records=generate()
    results={"commit":os.getenv("GITHUB_SHA","local"),"run":os.getenv("GITHUB_RUN_ID","local"),"modes":{}}
    for mode in ("pytorch","onnx_fp32","onnx_int8"):
        env={**os.environ,"INFERENCE_BACKEND":mode,"ONNX_MODEL_DIR":str(model_dir.resolve()),
             "DEMO_DB":str((out/"demo.db").resolve()),"CACHE_CAPACITY":"0","SEARCHES_PER_MINUTE":"0",
             "OMP_NUM_THREADS":"2","MKL_NUM_THREADS":"2","ONNX_THREADS":"2"}
        with (out/f"{mode}.log").open("w") as log:
            start=time.perf_counter()
            server=subprocess.Popen([sys.executable,"-m","uvicorn","production.api:app","--host","127.0.0.1",
                                     "--port","8766","--workers","1"],env=env,stdout=log,stderr=subprocess.STDOUT)
            try:
                for _ in range(300):
                    if server.poll() is not None:
                        raise RuntimeError("Server exited: "+mode)
                    try:
                        h=get(base,"/health")
                        if h=={"status":"ok","records":2714,"synthetic":True}:
                            break
                    except Exception:
                        time.sleep(1)
                else:
                    raise TimeoutError("Startup timeout")
                row={"startup_seconds":time.perf_counter()-start,"quality":{},"workloads":[]}
                assert get(base,"/metrics")["inference_backend"]==mode
                for method in ("keyword","semantic","hybrid","reranked"):
                    quality=[]
                    for q,role,skills in QUERIES:
                        answer=request(base,q,method)
                        if "error" in answer or len(answer["ids"])!=10 or len(set(answer["ids"]))!=10:
                            raise RuntimeError(f"Invalid response: {mode}/{method}")
                        labels={r["id"]:relevance(r,role,skills) for r in records}
                        quality.append(metrics(answer["ids"],labels))
                    row["quality"][method]={k:mean(v[k] for v in quality) for k in ("precision","recall","ndcg")}
                for method,workers,count in [("hybrid",1,24),("hybrid",8,100),("hybrid",32,100),
                                              ("hybrid",100,100),("reranked",1,24),("reranked",4,24)]:
                    row["workloads"].append(load(base,workers,count,method=method,varied=True))
                row["telemetry"]=get(base,"/metrics")
                assert row["telemetry"]["cache"]["ranking"]["capacity"]==0
                assert row["telemetry"]["cache"]["embedding"]["capacity"]==0
                results["modes"][mode]=row
                (out/"results.json").write_text(json.dumps(results,indent=2))
            finally:
                server.terminate()
                try:
                    server.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    server.kill()
                    server.wait()
    return results

def render(data):
    lines=["## Integrated inference backend HTTP benchmark","",f"Commit: `{data['commit']}` | Run: {data['run']}",
           "Actual FastAPI + Milvus, local CPU runner; both caches disabled, eight admission slots unchanged.",
           "", "| Backend | Method | P@10 | nDCG@10 |","|---|---|---:|---:|"]
    for mode,row in data["modes"].items():
        for method,q in row["quality"].items():
            lines.append(f"| {mode} | {method} | {q['precision']:.3f} | {q['ndcg']:.3f} |")
    lines+=["","| Backend | Method | Workers | OK / total | Error rate | P95 success ms | Success/s |",
            "|---|---|---:|---:|---:|---:|---:|"]
    for mode,row in data["modes"].items():
        for w in row["workloads"]:
            p=w["successful_p95_ms"]
            lines.append(f"| {mode} | {w['method']} | {w['concurrency']} | {w['successes']}/{w['requests']} | {w['error_rate']:.1%} | {p if p is None else round(p,2)} | {w['successes_per_second']:.2f} |")
    lines+=["","Startup-to-readiness (includes index creation if absent):"]
    for mode,row in data["modes"].items():
        lines.append(f"- {mode}: {row['startup_seconds']:.2f} s")
    lines+=["","Limitations: twelve additional synthetic queries, rule-derived relevance; varied repeated base queries, finite batches, no Azure traffic, no claims of sustained capacity. Successful latency excludes failures. Each backend uses its own index identity; startup includes build differences. No dynamic batching integration yet. Admission and serialization unchanged to isolate backend effects."]
    return "\n".join(lines)+"\n"

if __name__=="__main__":
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--models",type=Path,required=True)
    args=parser.parse_args()
    data=run(args.out,args.models)
    (args.out/"report.md").write_text(render(data))
    print(render(data))
