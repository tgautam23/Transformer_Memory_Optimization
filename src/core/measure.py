import time
import tracemalloc
import psutil
import os
from contextlib import contextmanager

@contextmanager
def measure():
    """Measure wall time and memory (RSS delta + tracemalloc peak)."""
    proc = psutil.Process(os.getpid())
    start_rss = proc.memory_info().rss
    tracemalloc.start()
    t0 = time.perf_counter()
    try:
        yield
    finally:
        dur = time.perf_counter() - t0
        curr, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        end_rss = proc.memory_info().rss
        print(f"[measure] time: {dur:.4f}s | rss_delta: {(end_rss-start_rss)/1e6:.2f}MB | tracemalloc_peak: {peak/1e6:.2f}MB")
