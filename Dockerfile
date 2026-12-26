FROM python:3.11-slim
LABEL org.opencontainers.image.source="https://github.com/PandianAnand/AI-Powered-Resume-Matching-System" \
      org.opencontainers.image.description="TalentSearch synthetic retrieval demonstration"
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 HF_HOME=/app/cache DEMO_DB=/app/runtime/demo.db
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 && rm -rf /var/lib/apt/lists/*
COPY requirements.txt .
RUN pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install -r requirements.txt
COPY production/ production/
RUN useradd --create-home appuser && mkdir -p /app/runtime /app/cache && chown -R appuser:appuser /app
USER appuser
# Download models and build the deterministic synthetic index at image build time.
# No private data or external credentials are needed.
RUN python -c "from production.api import default_engine; engine=default_engine(); engine.close()"
ENV HF_HUB_OFFLINE=1
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=300s CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/health',timeout=4)"
CMD ["sh","-c","exec uvicorn production.api:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1"]
