import time
from contextlib import contextmanager


@contextmanager
def log_latency(logger, label: str, level="info"):
    start = time.perf_counter()
    try:
        yield
    finally:
        elapsed_ms = (time.perf_counter() - start) * 1000
        log_fn = getattr(logger, level)
        log_fn("Latency | %s = %.2f ms", label, elapsed_ms)
