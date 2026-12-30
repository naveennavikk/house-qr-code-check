"""Share one slow result per photo between the checks that run in parallel."""

import hashlib
import threading
from collections import OrderedDict
from concurrent.futures import Future

import numpy as np


class OncePerImage:
    """Keeps the last results by image content. When several threads ask for the same
    image at the same time, the first one computes and the others wait for its result."""

    def __init__(self, size: int = 32):
        self._size = size
        self._results: OrderedDict[tuple, Future] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, image: np.ndarray, compute):
        image = np.ascontiguousarray(image)
        key = (image.shape, hashlib.blake2b(image.data, digest_size=16).digest())
        with self._lock:
            future = self._results.get(key)
            mine = future is None
            if mine:
                future = self._results[key] = Future()
                while len(self._results) > self._size:
                    self._results.popitem(last=False)
        if mine:
            try:
                future.set_result(compute(image))
            except BaseException as exc:
                with self._lock:  # a failure is not kept: the next call tries again
                    if self._results.get(key) is future:
                        del self._results[key]
                future.set_exception(exc)
                raise
        return future.result()
