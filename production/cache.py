"""Bounded, thread-safe in-memory cache; never store raw query keys."""
import hashlib
import threading
from collections import OrderedDict

def query_key(query):
    return hashlib.sha256(query.encode("utf-8")).hexdigest()

class Cache:
    def __init__(self, capacity=128):
        if capacity < 0:
            raise ValueError("Negative capacity")
        self.capacity = capacity
        self.values = OrderedDict()
        self.lock = threading.Lock()
        self.hits = self.misses = self.evictions = 0
    def get(self, key):
        with self.lock:
            if key not in self.values:
                self.misses += 1
                return None
            self.hits += 1
            self.values.move_to_end(key)
            return self.values[key]
    def put(self, key, value):
        with self.lock:
            if self.capacity == 0:
                return
            self.values[key] = value
            self.values.move_to_end(key)
            if len(self.values) > self.capacity:
                self.values.popitem(last=False)
                self.evictions += 1
    def snapshot(self):
        with self.lock:
            return dict(hits=self.hits, misses=self.misses, evictions=self.evictions,
                        entries=len(self.values), capacity=self.capacity)
    def clear(self):
        with self.lock:
            self.values.clear()
