"""CPU worker pools, including a mode without multiprocessing pipes on Windows."""
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor


def worker_pool(workers):
    """workers=0 uses one in-process worker; positive values use processes."""
    if workers < 0: raise ValueError('workers must be nonnegative')
    return ThreadPoolExecutor(max_workers=1) if workers == 0 else ProcessPoolExecutor(max_workers=workers)
