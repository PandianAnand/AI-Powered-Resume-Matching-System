from fastapi.testclient import TestClient
from production.api import create_app
from production.data import generate, relevance, QUERIES
from production.retrieval import BM25, Engine, fuse
from production.benchmark import metrics

class FakeDense:
    def search(self, query, limit):
        return [(0,.9),(1,.7)][:limit]
    def close(self):
        pass

def test_dataset():
    a = generate()
    assert a == generate() and len(a) == 2714
    assert len({r["id"] for r in a}) == len(a)
    assert all(r["text"].startswith("Fictional") for r in a)
    for _,role,skills in QUERIES:
        assert any(relevance(r,role,skills)==2 for r in a)

def test_bm25():
    index = BM25(["python python docker","marketing campaign"])
    assert index.search("python",10)[0][0] == 0
    assert index.search("unmatched",10) == []

def test_rrf():
    assert fuse([(0,4),(1,3)],[(1,.9),(2,.8)])[0][0] == 1

def test_metrics():
    result=metrics([1,2],{1:2,2:1,3:2},2)
    assert result["precision"] == .5 and result["recall"] == .5
    assert 0 < result["ndcg"] < 1

def test_api():
    with TestClient(create_app(lambda:Engine(generate(20),FakeDense()))) as client:
        assert client.get("/health").json()["synthetic"]
        assert client.get("/").status_code == 200
        for method in ("keyword","semantic","hybrid"):
            res=client.post("/v1/search",json={"query":"Python REST APIs","method":method,"top_k":2})
            assert res.status_code == 200
            assert len(res.json()["results"]) <= 2
            assert res.json()["synthetic"]
        for invalid in ({"query":"   "},{"query":"python","top_k":0},{"query":"python","method":"invalid"}):
            assert client.post("/v1/search",json=invalid).status_code == 422

def test_backend_error():
    class Broken(FakeDense):
        def search(self,*args):
            raise RuntimeError("private implementation detail")
    with TestClient(create_app(lambda:Engine(generate(20),Broken()))) as client:
        response=client.post("/v1/search",json={"query":"python","method":"semantic"})
        assert response.status_code == 503
        assert "private" not in response.text
        assert client.post("/v1/search",json={"query":"python","method":"keyword"}).status_code == 200
