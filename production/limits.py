"""Single-process global token bucket for a small, publicly accessible demo."""
import threading
import time

class TokenBucket:
    def __init__(self, per_minute=0, burst=8, clock=time.monotonic):
        if per_minute < 0 or burst < 1:
            raise ValueError("Invalid rate limit")
        self.rate = per_minute / 60
        self.burst = burst
        self.tokens = float(burst)
        self.clock = clock
        self.last = clock()
        self.lock = threading.Lock()

    def allow(self):
        if self.rate == 0:
            return True
        with self.lock:
            now = self.clock()
            self.tokens = min(self.burst, self.tokens + max(0, now-self.last)*self.rate)
            self.last = now
            if self.tokens < 1:
                return False
            self.tokens -= 1
            return True
