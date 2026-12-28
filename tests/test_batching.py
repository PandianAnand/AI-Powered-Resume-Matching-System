from threading import Event
import pytest
from experiments.batching import DynamicBatcher, Overloaded

def test_results_and_batching():
    with DynamicBatcher(lambda items:[i*2 for i in items],max_batch=4,wait_ms=30) as b:
        futures=[b.submit(i) for i in range(4)]
        assert [f.result(timeout=2) for f in futures]==[0,2,4,6]
    assert sum(b.sizes)==4
    with pytest.raises(RuntimeError):
        b.submit(5)

def test_exception_and_recovery():
    def infer(items):
        if -1 in items:
            raise ValueError("test")
        return items
    with DynamicBatcher(infer,max_batch=1) as b:
        with pytest.raises(ValueError):
            b.submit(-1).result(timeout=2)
        assert b.submit(2).result(timeout=2)==2

def test_bounded_queue():
    started,release=Event(),Event()
    def infer(items):
        started.set()
        if not release.wait(3):
            raise TimeoutError()
        return items
    with DynamicBatcher(infer,max_batch=1,capacity=1) as b:
        first=b.submit(1)
        assert started.wait(2)
        try:
            second=b.submit(2)
            with pytest.raises(Overloaded):
                b.submit(3)
        finally:
            release.set()
        assert first.result(timeout=2)==1
        assert second.result(timeout=2)==2

def test_invalid_output_count():
    with DynamicBatcher(lambda items:[],max_batch=1) as b:
        with pytest.raises(ValueError):
            b.submit(1).result(timeout=2)
