"""
ROADGUARD AI (Version 1.0) — In-Memory Sliding-Window API Rate Limiter.
"""

from __future__ import annotations

import time
from collections import defaultdict, deque
from threading import Lock
from typing import Deque, Dict

from fastapi import HTTPException, Request, status

from config import settings


class RateLimiter:
    """Thread-safe per-client IP sliding-window rate limiter."""

    def __init__(self, max_requests_per_minute: int | None = None) -> None:
        self.limit = max_requests_per_minute or settings.RATE_LIMIT_REQUESTS_PER_MINUTE
        self._hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, client_key: str) -> None:
        now = time.time()
        window_start = now - 60.0
        with self._lock:
            q = self._hits[client_key]
            while q and q[0] < window_start:
                q.popleft()
            if len(q) >= self.limit:
                raise HTTPException(
                    status_code=status.HTTP_429_TOO_MANY_REQUESTS,
                    detail="Rate limit exceeded. Please wait briefly before retrying.",
                )
            q.append(now)


rate_limiter = RateLimiter()


def enforce_rate_limit(request: Request) -> None:
    client_host = request.client.host if request.client else "unknown"
    rate_limiter.check(client_host)
