## Step 4: measured retrieval and performance report

Commit: `4849cc6570b7b58e100b63776f78cb07327238d5` | Run: 51907854788 | 4 logical CPUs
Corpus: 2,714 synthetic profiles; 24 queries. Localhost CPU runner, not Azure.

### Retrieval quality (rule-based synthetic labels)

| Query split | Method | P@10 | R@10 | nDCG@10 | R@10 ceiling | Attainable recall |
|---|---|---:|---:|---:|---:|---:|
| development | keyword | 0.333 | 0.047 | 0.361 | 0.106 | 0.333 |
| development | semantic | 0.408 | 0.042 | 0.590 | 0.106 | 0.408 |
| development | hybrid | 0.608 | 0.071 | 0.727 | 0.106 | 0.608 |
| development | reranked | 0.767 | 0.085 | 0.824 | 0.106 | 0.767 |
| additional | keyword | 0.058 | 0.005 | 0.147 | 0.100 | 0.058 |
| additional | semantic | 0.475 | 0.043 | 0.606 | 0.100 | 0.475 |
| additional | hybrid | 0.383 | 0.035 | 0.554 | 0.100 | 0.383 |
| additional | reranked | 0.683 | 0.063 | 0.745 | 0.100 | 0.683 |

### HTTP load and caching

| Cache capacity | Method | Workers | OK / total | Error rate | P50 ms | P95 ms | P99 ms | Success/s |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 128 | keyword | 1 | 24/24 | 0.0% | 1.42 | 1.47 | 1.69 | 725.00 |
| 128 | semantic | 1 | 24/24 | 0.0% | 1.35 | 1.60 | 1.62 | 699.16 |
| 128 | hybrid | 1 | 24/24 | 0.0% | 1.36 | 1.48 | 1.58 | 701.95 |
| 128 | reranked | 1 | 24/24 | 0.0% | 1.37 | 1.52 | 1.58 | 705.68 |
| 128 | hybrid | 8 | 100/100 | 0.0% | 9.00 | 11.28 | 12.47 | 834.72 |
| 128 | hybrid | 32 | 100/100 | 0.0% | 32.79 | 40.95 | 43.83 | 850.56 |
| 128 | hybrid | 100 | 100/100 | 0.0% | 55.88 | 72.33 | 74.16 | 810.68 |
| 128 | reranked | 4 | 24/24 | 0.0% | 4.86 | 6.05 | 6.27 | 776.33 |
| 0 | keyword | 1 | 24/24 | 0.0% | 1.56 | 2.99 | 4.52 | 584.25 |
| 0 | semantic | 1 | 24/24 | 0.0% | 14.80 | 15.21 | 15.29 | 67.64 |
| 0 | hybrid | 1 | 24/24 | 0.0% | 14.77 | 15.79 | 18.07 | 66.60 |
| 0 | reranked | 1 | 24/24 | 0.0% | 304.63 | 337.79 | 350.12 | 3.26 |
| 0 | hybrid | 8 | 100/100 | 0.0% | 135.10 | 152.42 | 159.68 | 58.45 |
| 0 | hybrid | 32 | 9/100 | 91.0% | 157.95 | 200.91 | 200.91 | 40.97 |
| 0 | hybrid | 100 | 9/100 | 91.0% | 161.96 | 207.65 | 207.65 | 38.98 |
| 0 | reranked | 4 | 24/24 | 0.0% | 1405.88 | 1508.01 | 1513.05 | 2.82 |

### Startup and limitations

- Cache capacity 128: startup to readiness 21.23 s.
- Cache capacity 0: startup to readiness 6.02 s.

The first startup builds a local index (and may download models); the second reuses it. These times are not comparable cold starts.
Latency percentiles use successful attempts only; errors and throughput are reported separately. Workers are client concurrency limits, not guaranteed simultaneous in-flight requests. Eight server slots intentionally reject overload. The workload repeats 12 queries, so cache gains are not representative of arbitrary traffic.
Recall@10 is bounded when there are more than ten fully relevant profiles. Attainable recall divides hits by min(10, relevant count). Additional queries are AI-authored and frozen before execution; labels remain synthetic rules, not human judgments. No production or hiring-quality claims.
Full per-query measurements, failure counts, dependencies, CPU and memory details are in the run artifacts.

## Analysis

Source: [successful run 51907854788](https://github.com/PandianAnand/AI-Powered-Resume-Matching-System/actions/runs/51907854788) and [automated report](https://github.com/PandianAnand/AI-Powered-Resume-Matching-System/pull/1#issuecomment-8086383001). The following derived comparisons use the rounded figures in the measured report above.

- Additional-query reranking precision rose from 0.475 to 0.683 versus semantic retrieval (20.8 percentage points, approximately 43.8% relative). nDCG increased from 0.606 to 0.745 (approximately 22.9% relative).
- Hybrid search alone underperformed semantic search on the additional split (0.383 vs 0.475 precision), despite outperforming it on development queries. Do not assume fusion always improves retrieval.
- In the eight-worker repeated-query hybrid workload, caching reduced successful-request P95 from 152.42 ms to 11.28 ms (approximately 92.6%) and raised successful throughput from 58.45 to 834.72 requests/s (approximately 14.3x). Both cases succeeded 100/100 times.
- The cached 100-worker batch succeeded 100/100 times at 72.33 ms successful P95; the uncached batch succeeded only 9/100 times. This is a finite burst, not evidence of sustained 100-user service capacity. The eight-slot server deliberately rejects overload.
- At one worker with no cache, reranking P95 was 337.79 ms vs 15.21 ms for semantic search (roughly 22.2x). Quality comes at a compute cost.
- Recommend semantic search for latency-sensitive novel queries, reranking for quality-sensitive requests, and keeping bounded caching and overload protection. Test admission/queueing changes and cache-miss traffic before claiming scalable production capacity.
- All results are for a synthetic rule-labeled corpus, four logical CPUs on a GitHub runner, loopback HTTP, and repeated workloads. Not a measure of Azure network performance or actual candidate suitability. Recall ceilings explain the low absolute recall; independent human judgments remain missing. No code optimization or cloud load test is implied by this report.
