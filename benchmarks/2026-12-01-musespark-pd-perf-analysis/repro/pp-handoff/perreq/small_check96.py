"""Run actual TP8 fallback paths including short and ragged batches."""

import os
from pathlib import Path
from types import SimpleNamespace

for line in Path("benchmark/tpu/recipe/muse_decode_bench.env").read_text().splitlines():
    if line.startswith("SGLANG_"):
        key, val = line.split("=", 1)
        os.environ[key] = val.strip('"')
os.environ["SGLANG_TPU_MUSE_MK_MAX_ROWS"] = "48"

from attention_check96 import run  # noqa: E402
import jax  # noqa: E402

for n in (1, 2, 3, 5, 6):
    for swa in (True, False):
        print("case", n, int(swa), flush=True)
        a = SimpleNamespace(
            q=8, batch=n, dynamic=True, swa=swa, count=4, reference=True
        )
        run(a)
        jax.clear_caches()
