## TalentSearch inference optimization lab

Commit: `2aa62f05d827efda366bdb8675f66e11944292fe` | Run: 52242602907 | CPU threads: 2 | logical CPUs: 4
Measured locally on a CPU runner; not Azure latency. No deployment changes.

### Model file sizes (ONNX graph files)

| Model | FP32 MiB | INT8 MiB | Reduction |
|---|---:|---:|---:|
| embedding | 86.21 | 56.03 | 35.0% |
| reranking | 86.76 | 56.16 | 35.3% |

### Retrieval quality (additional 12 synthetic queries)

| Backend | Semantic P@10 | Semantic nDCG | Reranked P@10 | Reranked nDCG | Min query cosine vs PyTorch |
|---|---:|---:|---:|---:|---:|
| pytorch | 0.475 | 0.606 | 0.683 | 0.745 | 1.00000 |
| onnx_fp32 | 0.475 | 0.606 | 0.683 | 0.745 | 1.00000 |
| onnx_int8 | 0.475 | 0.585 | 0.667 | 0.744 | 0.98983 |

### Inference measurements (tokenization included)

| Backend | Stage | Batch | P95 batch ms | Items/sec |
|---|---|---:|---:|---:|
| pytorch | embedding | 1 | 7.48 | 140.40 |
| pytorch | embedding | 8 | 20.10 | 428.54 |
| pytorch | embedding | 16 | 34.10 | 495.26 |
| pytorch | reranking | 1 | 10.87 | 103.42 |
| pytorch | reranking | 8 | 53.82 | 168.43 |
| pytorch | reranking | 16 | 102.87 | 174.67 |
| onnx_fp32 | embedding | 1 | 2.53 | 449.65 |
| onnx_fp32 | embedding | 8 | 14.09 | 619.98 |
| onnx_fp32 | embedding | 16 | 27.56 | 619.27 |
| onnx_fp32 | reranking | 1 | 6.14 | 192.47 |
| onnx_fp32 | reranking | 8 | 43.92 | 205.69 |
| onnx_fp32 | reranking | 16 | 84.79 | 210.26 |
| onnx_int8 | embedding | 1 | 1.33 | 950.94 |
| onnx_int8 | embedding | 8 | 6.13 | 1405.61 |
| onnx_int8 | embedding | 16 | 11.63 | 1467.52 |
| onnx_int8 | reranking | 1 | 2.79 | 416.48 |
| onnx_int8 | reranking | 8 | 18.18 | 496.74 |
| onnx_int8 | reranking | 16 | 33.65 | 531.60 |

### Dynamic batching prototype (INT8 embeddings)

| Workers | Max batch | Wait ms | Success | Mean batch | P95 request ms | Items/sec |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 | 0 | 96/96 | 1.00 | 1.49 | 713.65 |
| 1 | 8 | 5 | 96/96 | 1.00 | 6.48 | 158.00 |
| 8 | 1 | 0 | 96/96 | 1.00 | 10.62 | 837.40 |
| 8 | 8 | 5 | 96/96 | 8.00 | 9.42 | 1109.60 |
| 32 | 1 | 0 | 96/96 | 1.00 | 41.66 | 789.31 |
| 32 | 8 | 5 | 96/96 | 8.00 | 27.64 | 1170.94 |

Limitations: synthetic rule-based judgments; exact NumPy cosine search (not Milvus) for controlled backend comparison; near-identical and duplicate profiles can change tie order; graph file sizes exclude runtime/tokenizer; INT8 is dynamic weight quantization of supported matrix operations, not fully integer execution; fixed two-thread setting; finite repeated workload, no network, no cache, no public load test. Batch prototype is not integrated into the API. FP32 numerical parity is checked before reporting; no quality or speedup target is assumed.

## Engineering interpretation

Source: [successful inference lab run](https://github.com/PandianAnand/AI-Powered-Resume-Matching-System/actions/runs/52242602907) and [automated report](https://github.com/PandianAnand/AI-Powered-Resume-Matching-System/pull/1#issuecomment-8142052621). Derived comparisons use rounded measurements.

- Single-item embedding P95: PyTorch 7.48 ms, ONNX FP32 2.53 ms (66.2% lower), ONNX INT8 1.33 ms (82.2% lower). Single-item throughput: 140.40 vs 950.94 items/s (6.77x).
- Single-pair reranking P95: PyTorch 10.87 ms, ONNX FP32 6.14 ms, ONNX INT8 2.79 ms (74.3% lower than PyTorch). These are model-stage measurements, not full reranking of 50 candidates or HTTP latency.
- Combined ONNX graph sizes: 172.97 MiB FP32 vs 112.19 MiB INT8 (35.1% smaller). Graph size is not peak RAM or container image size.
- FP32 matched the reported additional-query retrieval metrics. INT8 retained semantic P@10 but decreased semantic nDCG by 0.021 and reranked P@10 by 1.6 percentage points. These are synthetic measurements, not real hiring accuracy.
- With 32 client workers, dynamic batching improved INT8 embedding throughput from 789.31 to 1170.94 items/s (48.4%) and reduced request P95 from 41.66 to 27.64 ms (33.7%). At one worker the 5 ms collection window hurt latency and throughput. Use adaptive or configurable batching rather than enabling it indiscriminately.
- Proposed integration: preserve PyTorch fallback, add selectable ONNX FP32 and INT8 backends with separately fingerprinted indexes, test cache-miss HTTP workloads, compare peak memory and cold startup, and validate numerical/ranking parity on the target architecture before updating Azure. FP32 is the initial quality-preserving candidate; INT8 is an experimental speed/size option. The experiment does not prove the prior 91% uncached HTTP overload rate is resolved.
- The live deployment is unchanged. Dynamic batching is an isolated embedding prototype; no production integration, Apple hardware acceleration or GPU measurements are claimed.
