import math
import hashlib
import json
import os
import re
import threading
from collections import Counter, defaultdict
from production.cache import Cache, query_key
from pathlib import Path

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L6-v2"
METHODS = ("keyword", "semantic", "hybrid", "reranked")
def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())

class BM25:
    def __init__(self, documents, k1=1.5, b=.75):
        self.docs = [Counter(tokenize(d)) for d in documents]
        self.lengths = [sum(d.values()) for d in self.docs]
        self.average = sum(self.lengths) / max(1, len(self.docs)) or 1
        df = Counter(t for d in self.docs for t in d)
        self.idf = {t: math.log(1 + (len(self.docs)-n+.5)/(n+.5)) for t,n in df.items()}
        self.k1, self.b = k1, b
        self.postings = defaultdict(list)
        for i, doc in enumerate(self.docs):
            for term, tf in doc.items():
                self.postings[term].append((i, tf))
    def search(self, query, limit):
        terms = set(tokenize(query))
        scores = defaultdict(float)
        for term in sorted(terms):
            for i, tf in self.postings.get(term, ()):
                norm = self.k1 * (1-self.b+self.b*self.lengths[i]/self.average)
                scores[i] += self.idf[term]*tf*(self.k1+1)/(tf+norm)
        return sorted(scores.items(), key=lambda p: (-p[1], p[0]))[:limit]

def fuse(*rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for rank, (ident, _) in enumerate(ranking, 1):
            scores[ident] += 1/(k+rank)
    return sorted(scores.items(), key=lambda p: (-p[1], p[0]))

class DenseIndex:
    def __init__(self, records, db, backend="pytorch", model_dir=None):
        from pymilvus import MilvusClient
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(db)
        self.cache = Cache(int(os.getenv('CACHE_CAPACITY', '128')))
        try:
            if backend == "pytorch":
                from sentence_transformers import SentenceTransformer
                self.model = SentenceTransformer(MODEL, device="cpu")
                identity = MODEL
            else:
                from production.onnx_backend import OnnxModel
                self.model = OnnxModel(model_dir, "embedding", backend)
                identity = self.model.fingerprint
            fingerprint = hashlib.sha256(json.dumps([identity, records], sort_keys=True).encode()).hexdigest()[:20]
            self.collection = "fictional_" + fingerprint
            # Demo dataset and model are fixed. Rebuild an incomplete collection.
            if self.client.has_collection(self.collection):
                if int(self.client.get_collection_stats(self.collection)["row_count"]) != len(records):
                    self.client.drop_collection(self.collection)
            if not self.client.has_collection(self.collection):
                self.client.create_collection(collection_name=self.collection, dimension=384, metric_type="COSINE", auto_id=False)
                for start in range(0, len(records), 128):
                    batch = records[start:start+128]
                    vectors = self.model.encode([r["text"] for r in batch], normalize_embeddings=True, batch_size=32)
                    self.client.insert(collection_name=self.collection, data=[{"id":r["id"],"vector":v.tolist()} for r,v in zip(batch,vectors)])
                self.client.flush(self.collection)
        except Exception:
            self.client.close()
            raise

    def embed(self, query):
        key = query_key(query)
        vector = self.cache.get(key)
        if vector is None:
            vector = self.model.encode(query, normalize_embeddings=True).tolist()
            self.cache.put(key, vector)
        return vector

    def search(self, query, limit):
        hits = self.client.search(collection_name=self.collection, data=[self.embed(query)], limit=limit, search_params={"metric_type":"COSINE"})[0]
        return [(int(h["id"]), float(h["distance"])) for h in hits]

    def close(self):
        self.cache.clear()
        self.client.close()

class Reranker:
    def __init__(self, backend="pytorch", model_dir=None):
        if backend == "pytorch":
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(RERANK_MODEL, device="cpu", max_length=512)
        else:
            from production.onnx_backend import OnnxModel
            self.model = OnnxModel(model_dir, "reranking", backend)
    def rank(self, query, candidates):
        if not candidates:
            return []
        scores = self.model.predict([(query, record["text"]) for record in candidates],
                                    batch_size=16, show_progress_bar=False)
        return sorted(((r["id"], float(s)) for r, s in zip(candidates, scores)),
                      key=lambda p: (-p[1], p[0]))

class Engine:
    def __init__(self, records, dense, reranker=None, capacity=None):
        self.records = records
        self.by_id = {r["id"]: r for r in records}
        self.ids = [r["id"] for r in records]
        self.dense = dense
        self.reranker = reranker
        self.bm25 = BM25([r["text"] for r in records])
        self.lock = threading.Lock()
        self.cache = Cache(int(os.getenv("CACHE_CAPACITY", "128")) if capacity is None else capacity)

    def search(self, query, method, top_k):
        if method not in METHODS:
            raise ValueError("Unknown method")
        depth = min(len(self.records), max(50, top_k))
        key = (method, query_key(query))
        # Serialize cache misses and model/database access in this single-process demo.
        with self.lock:
            ranking = self.cache.get(key)
            if ranking is None:
                keyword = [(self.ids[i], s) for i, s in self.bm25.search(query, depth)] if method != "semantic" else []
                semantic = self.dense.search(query, depth) if method != "keyword" else []
                if method == "keyword":
                    ranking = keyword
                elif method == "semantic":
                    ranking = semantic
                else:
                    ranking = fuse(keyword, semantic)
                    if method == "reranked":
                        if self.reranker is None:
                            raise RuntimeError("Reranker unavailable")
                        ranking = self.reranker.rank(query, [self.by_id[i] for i, _ in ranking[:50]])
                if any(not math.isfinite(score) or i not in self.by_id for i, score in ranking):
                    raise RuntimeError("Invalid ranking")
                ranking = tuple(ranking)
                self.cache.put(key, ranking)
        terms = set(tokenize(query))
        return [{**self.by_id[i], "rank":rank, "score":float(score),
                 "lexical_matches":[s for s in self.by_id[i]["skills"] if set(tokenize(s)) <= terms]}
                for rank,(i,score) in enumerate(ranking[:top_k],1)]

    def cache_stats(self):
        return {"ranking": self.cache.snapshot(),
                "embedding": self.dense.cache.snapshot() if hasattr(self.dense, "cache") else {}}

    def close(self):
        self.cache.clear()
        self.dense.close()
