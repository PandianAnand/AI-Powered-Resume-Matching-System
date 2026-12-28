# Optional optimized service backends

The existing API now supports selecting one backend per server process:
- `INFERENCE_BACKEND=pytorch` (default, original compatibility behavior)
- `INFERENCE_BACKEND=onnx_fp32` (accuracy-preserving candidate)
- `INFERENCE_BACKEND=onnx_int8` (quantized candidate)

This is server configuration, not an untrusted user-controlled request parameter. Explicit backend selection fails closed if the required local bundle is absent or corrupted. No silent fallback. To roll back, select PyTorch using its original environment and restart the service. The existing Dockerfile still packages PyTorch only; do not set ONNX mode on that deployed image.

## Local build and execution

Install dependencies as described in PRODUCTION.md plus requirements-inference.txt. Run:

```sh
python -m production.export_onnx --out runtime/onnx
INFERENCE_BACKEND=onnx_fp32 ONNX_MODEL_DIR=runtime/onnx HF_HUB_OFFLINE=1 python -m uvicorn production.api:app --host 127.0.0.1 --port 8000
```

Export requires original model downloads. Runtime ONNX uses local tokenizer and graph files with SHA-256 integrity checks and no model download. A manifest records model IDs, graph checksums, tokenizer checksums and maximum sequence lengths. Every ONNX embedding backend gets a distinct corpus/index fingerprint; the existing PyTorch collection remains compatible. Manifest integrity assumes trusted build output, not cryptographic signing.

The HTTP request schema and health response are unchanged. The metrics route adds the selected backend. Ranking scores retain the original cross-encoder activation. The same cache and eight-slot admission behavior remain in place. Dynamic batching is not integrated here: this intentionally isolates the effect of model optimization before changing concurrency.

## Reproducible service comparison

```sh
python -m production.integration_benchmark --out integration-results --models runtime/onnx
```

Runs three separate local FastAPI/Milvus server processes sequentially, with both caches disabled and fixed thread settings. Reports synthetic retrieval quality, successful request latency, failures, throughput and readiness. The CI workflow runs offline after model export and publishes measured results. No public load tests or Azure changes. Model revisions are not pinned; exported content hashes identify a particular bundle. Before cloud rollout, build and verify a separate optimized container with immutable tag, inspect peak RAM and validate Azure resource limits. This commit does not publish that optimized image.
