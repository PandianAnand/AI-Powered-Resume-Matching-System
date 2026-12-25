"""Generate a Markdown summary from measured JSON only."""
import json
import sys

def render(data):
    lines = ["## Synthetic retrieval benchmark", "",
             "Rule-based synthetic relevance; not independent human judgment.", "",
             "| Method | Precision@10 | Recall@10 | nDCG@10 |", "|---|---:|---:|---:|"]
    for method, result in data["evaluation"].items():
        m = result["mean"]
        lines.append(f"| {method} | {m['precision']:.4f} | {m['recall']:.4f} | {m['ndcg']:.4f} |")
    lines += ["", "| Method | Varied queries | Concurrency | Successes | Error rate | P95 (ms), successes |", "|---|---|---:|---:|---:|---:|"]
    for w in data["workloads"]:
        p = w["successful_p95_ms"]
        lines.append(f"| {w['method']} | {w['varied_queries']} | {w['concurrency']} | {w['successes']}/{w['requests']} | {w['error_rate']:.2%} | {p if p is not None else 'N/A'} |")
    return "\n".join(lines)

if __name__ == "__main__":
    with open(sys.argv[1]) as source:
        print(render(json.load(source)))
