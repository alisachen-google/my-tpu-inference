"""Static probe for the D TP0 and P PP0 scheduler process, no ID logging."""

import functools
import logging
import time

import torch.distributed as dist

logger = logging.getLogger(__name__)
_active = None
_summary = {}
_walk = {}


def enabled():
    global _active
    if _active is None:
        if not dist.is_initialized():
            return False
        _active = dist.get_rank() == 0
    return _active


def write(kind, n, elapsed, edges=0, copies=0, scans=0, hashing=0):
    z = _summary.setdefault(kind, [0] * 13)
    z[0] += 1
    z[1] += n
    z[2] += elapsed
    z[3] += edges
    z[4] += copies
    z[5] += int(edges >= 4)
    z[6] += int(edges >= 16)
    z[7] += scans
    z[8] += hashing
    z[9] = max(z[9], elapsed)
    z[10] = max(z[10], edges)
    z[11] += int(elapsed >= 1_000_000)
    z[12] += int(elapsed >= 10_000_000)
    if z[0] == 1 or z[0] % 32 == 0:
        logger.info(
            "Radix timing %s calls=%d tokens=%d ns=%d edges=%d suffix=%d ge4=%d ge16=%d phases=%d hashes=%d maxns=%d depth=%d ms=%d slow=%d",
            kind,
            *z,
        )


def edge(kind, prefix):
    w = _walk.get(kind)
    if w is None:
        return
    w[2] += 1
    w[3] -= prefix
    w[4] += w[3]


def timing(kind):
    def wrapper(f):
        @functools.wraps(f)
        def step(self, *args, **kwargs):
            if not enabled():
                return f(self, *args, **kwargs)
            op = "device" if kind == "resume" else kind
            if kind != "resume":
                if op == "host":
                    key = args[1] if len(args) > 1 else kwargs["key"]
                elif op == "full":
                    key = args[0] if args else kwargs["key"]
                else:
                    key = (args[0] if args else kwargs["params"]).key
                n = len(key) // self.page_size * self.page_size
                _walk[op] = [n, 0, 0, n, 0, 0]
            w = _walk.get(op)
            if w is None:
                return f(self, *args, **kwargs)
            t = time.perf_counter_ns()
            try:
                result = f(self, *args, **kwargs)
            except BaseException:
                _walk.pop(op, None)
                raise
            w[1] += time.perf_counter_ns() - t
            w[5] += 1
            if op != "device" or result.result is not None:
                _walk.pop(op, None)
                write(op, w[0], w[1], w[2], w[4], w[5])
            return result

        return step

    return wrapper


def tic():
    return time.perf_counter_ns() if enabled() else None


def toc(name, t, key, core=None):
    if t is not None:
        elapsed = time.perf_counter_ns() - t
        on = core is not None and (
            core.enable_storage or core.enable_external_cache_linker
        )
        write(name, len(key), elapsed, hashing=int(on))
