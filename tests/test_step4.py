from production.step4 import EXTRA, percentile, render
from production.data import generate, relevance, QUERIES

def test_additional_queries():
    records=generate()
    assert len(EXTRA)==12
    assert not set(q[0] for q in EXTRA) & set(q[0] for q in QUERIES)
    assert all(any(relevance(r,role,skills)==2 for r in records) for _,role,skills in EXTRA)

def test_percentile():
    assert percentile([], .95) is None
    assert percentile(range(1,101), .95)==95
    assert percentile([7], .99)==7

def test_report():
    data={"commit":"test","run_id":"test","logical_cpus":2,"corpus_size":2714,"query_count":24,
          "evaluation":{"additional":{"keyword":{"mean":{"precision":.5,"recall":.1,"ndcg":.7,"recall_ceiling":.2,"attainable_recall":.5}}}},
          "modes":{"0":{"startup_seconds":1,"workloads":[{"method":"hybrid","concurrency":8,"requests":10,"successes":0,
                  "error_rate":1,"p50_ms":None,"p95_ms":None,"p99_ms":None,"success_rps":0}]}}}
    report=render(data)
    assert "100.0%" in report and "N/A" in report and "not Azure" in report
