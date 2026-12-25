import math
import re
import threading
from collections import Counter
from functools import lru_cache
from pathlib import Path

MODEL = "sentence-transformers/all-MiniLM-L6-v2"
COLLECTION = "fictional_v1_2714_seed42_minilm"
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
    def search(self, query, limit):
        terms = set(tokenize(query))
        scores = []
        for i, doc in enumerate(self.docs):
            norm = self.k1 * (1-self.b+self.b*self.lengths[i]/self.average)
            score = sum(self.idf.get(t,0)*doc[t]*(self.k1+1)/(doc[t]+norm) for t in terms if doc[t])
            if score > 0:
                scores.append((i, score))
        return sorted(scores, key=lambda p: (-p[1], p[0]))[:limit]

def fuse(*rankings, k=60):
    scores = Counter()
    for ranking in rankings:
        for rank, (ident, _) in enumerate(ranking, 1):
            scores[ident] += 1/(k+rank)
    return sorted(scores.items(), key=lambda p: (-p[1], p[0]))

class DenseIndex:
    def __init__(self, records, db):
        from pymilvus import MilvusClient
        from sentence_transformers import SentenceTransformer
        Path(db).parent.mkdir(parents=True, exist_ok=True)
        self.client = MilvusClient(db)
        try:
            self.model = SentenceTransformer(MODEL, device="cpu")
            # Demo dataset and model are fixed. Rebuild an incomplete collection.
            if self.client.has_collection(COLLECTION):
                if int(self.client.get_collection_stats(COLLECTION)["row_count"]) != len(records):
                    self.client.drop_collection(COLLECTION)
            if not self.client.has_collection(COLLECTION):
                self.client.create_collection(collection_name=COLLECTION, dimension=384, metric_type="COSINE", auto_id=False)
                for start in range(0, len(records), 128):
                    batch = records[start:start+128]
                    vectors = self.model.encode([r["text"] for r in batch], normalize_embeddings=True, batch_size=32)
                    self.client.insert(collection_name=COLLECTION, data=[{"id":r["id"],"vector":v.tolist()} for r,v in zip(batch,vectors)])
                self.client.flush(COLLECTION)
        except Exception:
            self.client.close()
            raise

    @lru_cache(maxsize=128)
    def embed(self, query):
        return self.model.encode(query, normalize_embeddings=True).tolist()

    def search(self, query, limit):
        hits = self.client.search(collection_name=COLLECTION, data=[self.embed(query)], limit=limit, search_params={"metric_type":"COSINE"})[0]
        return [(int(h["id"]), float(h["distance"])) for h in hits]

    def close(self):
        self.embed.cache_clear()
        self.client.close()

class Engine:
    def __init__(self, records, dense):
        self.records = records
        self.dense = dense
        self.bm25 = BM25([r["text"] for r in records])
        self.lock = threading.Lock()
    def search(self, query, method, top_k):
        if method not in ("keyword", "semantic", "hybrid"):
            raise ValueError("Unknown method")
        depth = min(len(self.records), max(50, top_k))
        # Single-process Lite, serialized model/database calls.
        with self.lock:
            keyword = self.bm25.search(query, depth) if method != "semantic" else []
            semantic = self.dense.search(query, depth) if method != "keyword" else []
            ranking = keyword if method == "keyword" else semantic if method == "semantic" else fuse(keyword, semantic)
        terms = set(tokenize(query))
        return [{**self.records[i], "rank":rank, "score":float(score),
                 "lexical_matches":[s for s in self.records[i]["skills"] if set(tokenize(s)) <= terms]}
                for rank,(i,score) in enumerate(ranking[:top_k],1)]
    def close(self):
        self.dense.close()
