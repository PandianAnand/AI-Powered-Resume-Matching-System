from concurrent.futures import ThreadPoolExecutor
from threading import Event
from fastapi.testclient import TestClient
from production.cache import Cache, query_key
from production.api import create_app
from production.data import generate
from production.retrieval import Engine

class Dense:
    def __init__(self):
        self.calls = 0
        self.fail = False
    def search(self, query, limit):
        self.calls += 1
        if self.fail:
            raise RuntimeError("transient")
        return [(0,.9),(1,.8)]
    def close(self):
        pass

class Reverse:
    def rank(self, query, candidates):
        return [(r["id"],float(i)) for i,r in reversed(list(enumerate(candidates)))]

def test_cache_lru():
    cache = Cache(2)
    a,b,c = map(query_key,("a","b","c"))
    cache.put(a,())
    cache.put(b,1)
    assert cache.get(a) == ()
    cache.put(c,2)
    assert cache.get(b) is None
    assert cache.snapshot() == dict(hits=1,misses=1,evictions=1,entries=2,capacity=2)

def test_rerank_cache_and_top_k():
    dense = Dense()
    engine = Engine(generate(20),dense,Reverse())
    first = engine.search("zzzz", "reranked", 1)
    second = engine.search("zzzz", "reranked", 2)
    assert first[0]["id"] == 1 and second[0]["id"] == 1
    assert dense.calls == 1
    assert engine.cache_stats()["ranking"]["hits"] == 1
    engine.close()

def test_recover_and_metrics():
    dense = Dense()
    with TestClient(create_app(lambda:Engine(generate(20),dense,Reverse()))) as client:
        body = {"query":"Python","method":"semantic"}
        dense.fail = True
        assert client.post("/v1/search",json=body).status_code == 503
        dense.fail = False
        assert client.post("/v1/search",json=body).status_code == 200
        assert client.post("/v1/search",json=body).status_code == 200
        metrics = client.get("/metrics").json()
        assert metrics["inflight"] == 0
        assert metrics["methods"]["semantic"]["ok"] == 2
        assert metrics["methods"]["semantic"]["error"] == 1
        assert metrics["cache"]["ranking"]["hits"] == 1
        assert client.get("/dashboard").status_code == 200

def test_overload_and_recovery():
    started, release = Event(), Event()
    class Slow(Dense):
        def search(self, query, limit):
            started.set()
            if not release.wait(10):
                raise RuntimeError("test timed out")
            return super().search(query,limit)
    engine = Engine(generate(20),Slow())
    with TestClient(create_app(lambda:engine)) as client:
        def request(i):
            return client.post("/v1/search",json={"query":f"query {i}","method":"semantic"}).status_code
        with ThreadPoolExecutor(max_workers=8) as pool:
            futures = [pool.submit(request,i) for i in range(8)]
            try:
                assert started.wait(5)
                import time
                end = time.monotonic()+5
                while client.get("/metrics").json()["inflight"] != 8:
                    assert time.monotonic() < end
                    time.sleep(.02)
                assert request(99) == 503
            finally:
                release.set()
            assert all(f.result(timeout=10)==200 for f in futures)
        assert request(100) == 200
        assert client.get("/metrics").json()["methods"]["semantic"]["overload"] == 1
