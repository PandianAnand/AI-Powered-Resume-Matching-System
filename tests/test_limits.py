from fastapi.testclient import TestClient
from production.api import create_app
from production.data import generate
from production.retrieval import Engine
from production.limits import TokenBucket

def test_bucket_refill():
    time = [0.]
    bucket = TokenBucket(60, burst=2, clock=lambda:time[0])
    assert bucket.allow() and bucket.allow()
    assert not bucket.allow()
    time[0] = 1.
    assert bucket.allow()
    assert not bucket.allow()

def test_unlimited():
    bucket = TokenBucket(0, burst=1)
    assert all(bucket.allow() for _ in range(100))

def test_http_limit(monkeypatch):
    class FakeDense:
        def search(self, query, limit):
            return [(0,.9)]
        def close(self):
            pass
    monkeypatch.setenv("SEARCHES_PER_MINUTE", "1")
    with TestClient(create_app(lambda:Engine(generate(10),FakeDense()))) as client:
        for _ in range(8):
            assert client.post("/v1/search",json={"query":"Python","method":"keyword"}).status_code == 200
        response=client.post("/v1/search",json={"query":"Python","method":"keyword"})
        assert response.status_code == 429
        assert client.get("/health").status_code == 200
