"""Thread-safe sliding-window in-memory API rate limiter."""

from __future__ import annotations

import threading
import time
from collections import defaultdict, deque


class RateLimitExceededError(Exception):
    """Raised when a client exceeds the configured request rate limit."""


class RateLimiter:
    """Sliding-window rate limiter keyed by client identifier and route bucket."""

    def __init__(self, window_seconds: int = 60) -> None:
        self.window_seconds = window_seconds
        self._events: dict[tuple[str, str], deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def check(self, client_key: str, bucket: str, max_requests: int) -> None:
        """Record a request timestamp or raise RateLimitExceededError if over quota."""
        if max_requests <= 0:
            return
        now = time.monotonic()
        cutoff = now - self.window_seconds
        key = (client_key or "unknown", bucket)

        with self._lock:
            q = self._events[key]
            while q and q[0] < cutoff:
                q.popleft()
            if len(q) >= max_requests:
                raise RateLimitExceededError(
                    f"Rate limit exceeded ({max_requests} requests per {self.window_seconds}s). Please slow down."
                )
            q.append(now)

    def reset(self) -> None:
        with self._lock:
            self._events.clear()
