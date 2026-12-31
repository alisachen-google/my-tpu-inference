"""Check mixed range and single-page asynchronous copies and semaphore reuse with TPU interpret mode.

Run from the candidate checkout in a CPU test environment. The TPU
interpreter does not support the packed bitcast transform for its race
detector. Use raw page views for waits, then test transformed reads
separately using generic interpret mode. This does not test TPU timing.
"""

import importlib
import itertools

import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental import pallas as pl
from jax.experimental.pallas import tpu as pltpu
from sglang_tpu.megakernels.muse_megakernel.decode.tp import kv_ring

runtime = importlib.import_module(
    "jax._src.pallas.mosaic.interpret.interpret_pallas_call"
)


def run(ps, cp, slots, mode):
    page = (4, 16, 4, ps)
    blocks = slots * 2 + 1
    src = np.random.default_rng(ps + cp + slots).uniform(-12, 12, size=(19, *page))
    pool = jnp.asarray(src, dtype=jnp.float8_e4m3fn)
    order = [[(i * 5 + j * 2 + 7) % len(src) for j in range(cp)] for i in range(blocks)]

    # Alternate fused and gathered reads on reuse of the same slot.
    for i in range(blocks):
        if ((i // slots) + i) % 2 == 0:
            base = len(src) - cp if i == 0 else (i * 3) % (len(src) - cp + 1)
            order[i] = list(range(base, base + cp))
        elif i % 3 == 0:
            order[i] = [0] * cp

    def kernel(ids, source, out, ring, sem):
        def issue(i):
            sl = (i + slots - 1) % slots
            pages = [ids[i, j] for j in range(cp)]
            kv_ring.start_kv_chunk(source, pages, ring, sl, sem.at[sl])

        for i in range(slots):
            issue(i)
        for i in range(blocks):
            sl = (i + slots - 1) % slots
            chunk = ring.at[sl]
            pltpu.make_async_copy(chunk, chunk, sem.at[sl]).wait()
            out[i] = ring[sl]
            if i + slots < blocks:
                issue(i + slots)

    call = pl.pallas_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((blocks, cp, *page), pool.dtype),
        grid_spec=pltpu.PrefetchScalarGridSpec(
            num_scalar_prefetch=1,
            grid=(),
            in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
            scratch_shapes=(
                pltpu.VMEM((slots, cp, *page), pool.dtype),
                pltpu.SemaphoreType.DMA((slots,)),
            ),
        ),
        interpret=pltpu.InterpretParams(
            dma_execution_mode=mode, detect_races=True, buffer_bounds="logical"
        ),
    )
    got = np.asarray(call(jnp.asarray(order, dtype=jnp.int32), pool))
    np.testing.assert_array_equal(
        got.view(np.uint8), np.asarray(pool)[order].view(np.uint8)
    )
    assert runtime.races is not None and not runtime.races.races_found
    return got.nbytes


if __name__ == "__main__":
    total = 0
    for ps, cp, slots, mode in itertools.product(
        [128, 256, 512], [2, 4], [2, 4], ["on_wait", "eager"]
    ):
        size = run(ps, cp, slots, mode)
        print(ps, cp, slots, mode, size, flush=True)
        total += size
    print("passed", total, "bytes")
