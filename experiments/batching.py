"""Bounded experimental inference queue. Independent of the deployed API."""
from concurrent.futures import Future
from queue import Queue, Empty, Full
from threading import Lock, Thread
from time import monotonic

_STOP = object()

class Overloaded(RuntimeError):
    pass

class DynamicBatcher:
    def __init__(self, infer, max_batch=8, wait_ms=5, capacity=128):
        if max_batch < 1 or wait_ms < 0 or capacity < 1:
            raise ValueError("Invalid batch settings")
        self.infer = infer
        self.max_batch = max_batch
        self.wait = wait_ms / 1000
        self.queue = Queue(capacity)
        self.lock = Lock()
        self.closed = False
        self.sizes = []
        self.worker = Thread(target=self._run, daemon=True)
        self.worker.start()

    def submit(self, item):
        future = Future()
        with self.lock:
            if self.closed:
                raise RuntimeError("Batcher closed")
            try:
                self.queue.put_nowait((item, future))
            except Full:
                raise Overloaded("Inference queue full") from None
        return future

    def _run(self):
        stop = False
        while not stop:
            first = self.queue.get()
            if first is _STOP:
                return
            batch = [first]
            deadline = monotonic() + self.wait
            while len(batch) < self.max_batch:
                try:
                    remaining = deadline - monotonic()
                    next_item = self.queue.get(timeout=max(0, remaining))
                except Empty:
                    break
                if next_item is _STOP:
                    stop = True
                    break
                batch.append(next_item)
            active = [(item,f) for item,f in batch if f.set_running_or_notify_cancel()]
            if not active:
                continue
            self.sizes.append(len(active))
            try:
                values = list(self.infer([item for item,_ in active]))
                if len(values) != len(active):
                    raise ValueError("Inference output count mismatch")
            except Exception as exc:
                for _,f in active:
                    f.set_exception(exc)
            else:
                for (_,f),value in zip(active,values):
                    f.set_result(value)

    def close(self):
        with self.lock:
            if not self.closed:
                self.closed = True
                self.queue.put(_STOP)
        self.worker.join()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
