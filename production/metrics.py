"""Low-cardinality, process-local telemetry; no queries or identifiers."""
import threading
from collections import Counter
from production.retrieval import METHODS

BUCKETS = (5, 10, 25, 50, 100, 250, 500, 1000, 2500, 5000, 10000, 30000)

class Metrics:
    def __init__(self):
        self.lock = threading.Lock()
        self.counts = Counter()
        self.histograms = {m: Counter() for m in METHODS}
        self.totals = Counter()
        self.inflight = 0

    def start(self):
        with self.lock:
            self.inflight += 1

    def finish(self, method, outcome, ms, admitted=True):
        with self.lock:
            if admitted:
                self.inflight -= 1
            self.counts[(method, outcome)] += 1
            if outcome == "ok":
                self.totals[method] += ms
                self.histograms[method][next((b for b in BUCKETS if ms <= b), "inf")] += 1

    def snapshot(self):
        with self.lock:
            methods = {}
            for m in METHODS:
                counts = {status: self.counts[m,status] for status in ("ok","error","overload")}
                n = sum(counts.values())
                hist = self.histograms[m]
                methods[m] = {"requests":n, **counts,
                              "error_rate":(counts["error"]+counts["overload"])/n if n else 0,
                              "mean_success_ms":self.totals[m]/counts["ok"] if counts["ok"] else None,
                              "success_latency_buckets_ms":{str(b):hist[b] for b in (*BUCKETS,"inf")}}
            return {"inflight":self.inflight, "methods":methods}
