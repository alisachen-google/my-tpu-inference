"""Execute a single logical replay in a recipe-aligned FULL/SWA context.
Call this module once per process before building a replay cache.
"""

import runpy
import sys
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from pp_logical_paths import PAGE, WIDTH
from sglang.srt.environ import envs

import pp_dual_replay as dual


def execute():
    script = Path(sys.argv[1]).resolve()
    assert script.name in (
        "pp_remote.py",
        "pp_touch_replay.py",
    )
    del sys.argv[0]
    settings = {
        "SGLANG_HICACHE_SWA_BACKUP_BACKED_NODES": True,
        "SGLANG_HICACHE_SWA_HOST_KEEP_CHAINED": True,
        "SGLANG_HICACHE_SWA_RESUME_STRIDE": 32768 // PAGE * WIDTH,
    }
    original = dual.build
    observed = []

    def builder(*a, **kw):
        c, p = original(*a, **kw)
        t = c.tree_core
        state = (
            t.swa_backup_backed_nodes,
            t.swa_host_keep_chained,
            t.swa_resume_stride,
        )
        assert state == tuple(settings.values()), state
        observed.append(state)
        return c, p

    with ExitStack() as s:
        for k, v in settings.items():
            s.enter_context(getattr(envs, k).override(v))
        s.enter_context(patch.object(dual, "build", builder))
        runpy.run_path(str(script), run_name="__main__")
    assert observed
    print("checked trees", len(observed), observed[0], file=sys.stderr)


if __name__ == "__main__":
    execute()
