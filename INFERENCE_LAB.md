# TalentSearch v3 research — CPU inference optimization
This is an isolated experiment. It does not modify the deployed FastAPI engine, container image contents or Azure configuration. The ONNX dependencies are optional. No external service is contacted except dependency/model downloads and GitHub reporting.

## Hypotheses (not measured claims)
1. ONNX FP32 graph execution may reduce CPU overhead without material numerical drift.
2. Dynamic INT8 quantization of constant-weight matrix multiplications may reduce model graph size and improve throughput, with possible ranking changes.
3. A bounded queue with a 5 ms collection window and batches up to eight may improve concurrent embedding throughput, at the cost of queue latency.

## Method
- Export the original MiniLM sentence embedding model, including pooling and normalization, and the original MS MARCO MiniLM cross-encoder logits, with dynamic sequence and batch axes.
- Check PyTorch wrapper parity against the existing SentenceTransformer.encode and CrossEncoder.predict paths, then check ONNX FP32 numerical parity.
- Compare PyTorch, ONNX FP32 and ONNX INT8 using two CPU threads, identical tokenization and fixed workloads. Measure graph sizes, batch p50/p95 and items/second for batch sizes 1, 8 and 16.
- Re-encode all 2,714 synthetic records and evaluate semantic and reranked retrieval for 24 queries with the same label protocol as Step 4. Exact NumPy cosine search isolates model differences; it is not a Milvus latency test. Tie ordering may differ for near-duplicate text. Measure document/query embedding agreement and cross-encoder logit deviation.
- Compare a bounded single-worker inference queue with max batch 1 versus dynamic batches up to 8 at 1, 8 and 32 client workers. Report observed batch sizes, latency, error counts and throughput. This is a prototype for embedding inference only, not full HTTP request batching.
- Save measured JSON, report and runner environment in GitHub Actions artifacts and post the report to PR #1. Exported weights are not uploaded or committed.

## Reproduce
Use Linux and Python 3.11; install the CPU PyTorch version in PRODUCTION.md and then:
```sh
pip install -r requirements.txt -r requirements-test.txt -r requirements-inference.txt
python -m pytest tests/test_batching.py -q
python -m experiments.inference_lab --out inference-results
```
Model downloads need network access. Model revisions are not yet pinned. The benchmark may take several minutes; graph files stay local and may use substantial disk space. No Azure charges are incurred by this workflow itself.

## Decision gate
Do not select a production backend solely on speed. Check model numerical fidelity, additional-query precision/nDCG, memory requirements, startup latency and uncached end-to-end HTTP throughput on the actual service first. If ranking quality regresses, retain PyTorch or FP32 for that model. Integrate only after correctness and latency tests, then validate on the target architecture. No claim of GPU, Apple Silicon, Core ML or Neural Engine acceleration is made.
