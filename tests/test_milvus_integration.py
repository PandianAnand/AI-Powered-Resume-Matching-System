import os
import pytest
from production.data import generate
from production.retrieval import DenseIndex, Engine, Reranker

@pytest.mark.skipif(os.getenv("RUN_MILVUS_INTEGRATION") != "1",reason="Requires model download and Milvus Lite")
def test_real_index(tmp_path):
    records = generate(24)
    path = str(tmp_path/"test.db")
    reranker = Reranker()
    for _ in range(2):
        engine = Engine(records,DenseIndex(records,path),reranker)
        try:
            for method in ("semantic","hybrid","reranked"):
                hits = engine.search("Python backend REST services",method,5)
                assert len(hits) == 5
                assert len({x["id"] for x in hits}) == 5
        finally:
            engine.close()
