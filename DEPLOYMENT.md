# Deploy TalentSearch on Render
This is a proposed paid deployment, not an active service. No cloud account or credentials are needed to build locally. Review all charges before approval.

## Setup
1. Confirm the GitHub Actions checks for the intended commit pass, including Docker deployment smoke test.
2. Sign in at https://dashboard.render.com/ with GitHub. Grant repository access to this repository only.
3. Choose New > Blueprint. Select the repository and branch production-demo-v1; use render.yaml in the root.
4. Review the proposed single 1 CPU / 2 GB service, plan ID 1c-2g, region Oregon. The quoted price must be checked in the Render dashboard; this sizing is an initial candidate, not a proven memory requirement. No paid disk or database is provisioned. Approve only if the estimated charges are acceptable.
5. Deploy. In the service dashboard, check the build and startup logs and copy its assigned HTTPS URL.
6. Verify /health reports status ok, synthetic true and 2714 records. Open /, /docs and /dashboard. Test each of the four methods using synthetic queries.
7. If startup runs out of memory, inspect logs and metrics before changing plans. Do not automatically upgrade to a more expensive tier.

## Architecture and safeguards
The Dockerfile warms the model cache and constructs a deterministic Milvus Lite database in the image at build time; the runtime runs offline with a non-root user. The synthetic index is reproducible and not user-mutable, so persistent cloud storage is unnecessary. Mounting empty volumes over the baked cache or database directories will hide the image contents; do not use empty volumes with offline mode.
The hosted demo uses one process, an eight-request concurrency limit, and a global 30 searches/minute token bucket with burst eight. It protects compute but is not per-user fairness or authentication. Rate-limited requests return 429 and are omitted from the existing /metrics request counters; HTTP benchmark clients report them as errors. The public dashboard exposes only aggregate process-local telemetry. Do not enter confidential text.
Auto-deploy is off so changes can be validated before manually deploying. No real resumes, notebook outputs or credentials are copied into the image.
The Docker smoke test builds and executes the container and checks all four retrieval modes and the assigned port. It does not prove cloud deployment or cloud resource sufficiency.

## Cost management and measurements
Review current pricing, included bandwidth/build allowances and any account charges. Monitor memory, CPU and spend in the provider dashboard. Suspend or delete the service when no longer needed. Do not run high-concurrency benchmarks on the public demo without permission; the demo limiter is deliberately enabled. Use a separate controlled environment with SEARCHES_PER_MINUTE=0 to measure uncapped throughput, and report hardware and limits with results.
