"""Compare the same packed Raiden header before and after listener preparation.

Run in the serving checkout with PYTHONPATH=python:. and the parent Git
revision as argument. Uses synthetic signed IDs. Hashing is timed on the
thread where the handler runs. No wire transmission, lock contention,
KV transfer, rank collective, or TPU kernel is simulated here.
"""

import argparse
import ast
from array import array
import gc
import random
import statistics as st
import subprocess
import threading
import time
from types import SimpleNamespace

from sglang_tpu.disaggregation.decode_dram_offload import decode_stage_branches as br
from sglang_tpu.disaggregation.raiden import dram_offload_channel as ch
from sglang_tpu.disaggregation.raiden.serde import VictimPush


def previous(rev, module, name):
    path = (
        "sglang_tpu/"
        + module.__name__.split("sglang_tpu.")[1].replace(".", "/")
        + ".py"
    )
    tree = ast.parse(subprocess.check_output(["git", "show", rev + ":" + path]))
    (node,) = [
        x for x in ast.walk(tree) if isinstance(x, ast.FunctionDef) and x.name == name
    ]
    scope = dict(vars(module))
    exec(compile(ast.Module(body=[node], type_ignores=[]), path, "exec"), scope)
    return scope[name]


def header(data, seq):
    return VictimPush(
        prefill="stage",
        seq=seq,
        ack_endpoint="e",
        tokens=[],
        blocks=[],
        token_bytes=data,
        stage=0,
        stages=4,
        extra_key="extra" if seq % 2 else None,
        cache_salt=str(seq) if seq % 3 else None,
        window_pages=seq % 5,
        window_ends=[1, 2] if seq % 7 else [],
    )


def main(args):
    reference = previous(args.parent, br, "_manifest")
    before = previous(args.parent, ch, "_on_victim_push")
    after = ch.DramOffloadChannel._on_victim_push
    endpoint = ch.DramOffloadChannel(SimpleNamespace(_state_lock=threading.Lock()))
    generator = random.Random(69)

    def sample(recv, encode, wire, seq):
        start = time.perf_counter_ns()
        recv(endpoint, wire)
        t = time.perf_counter_ns()
        entry = endpoint.take_stage_push(("stage", seq))
        assert entry is not None
        key = entry.manifest if entry.manifest is not None else encode(entry.header)
        end = time.perf_counter_ns()
        return key, ((t - start) / 1e6, (end - t) / 1e6, (end - start) / 1e6)

    for seq in range(1, 1001):
        data = array(
            "q", [generator.randrange(-(1 << 62), 1 << 62) for _ in range(1 + seq % 79)]
        )
        wire = header(br.pack_tokens(data), seq).to_frames()
        assert (
            sample(before, reference, wire, seq)[0]
            == sample(after, br._manifest, wire, seq)[0]
        )
    print("headers checked", 1000, flush=True)
    for length in args.sizes:
        data = array("q", range(length))
        wire = header(br.pack_tokens(data), 1).to_frames()
        del data
        rows = [[], []]
        for i in range(args.reps + 4):
            for k in (i % 2, 1 - i % 2):
                method, fn = (after, br._manifest) if k else (before, reference)
                key, m = sample(method, fn, wire, 1)
                if i == 0 and k == 0:
                    expected = key
                assert key == expected
                if i >= 4:
                    rows[k].append(m)
        for k, values in enumerate(rows):
            print(
                length,
                "new" if k else "old",
                "median ms listener take+agreement total",
                *[round(st.median(v), 5) for v in zip(*values)],
                "P90 total",
                round(
                    st.quantiles([r[2] for r in values], n=10, method="inclusive")[8], 5
                ),
                flush=True,
            )
        gc.collect()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("parent")
    p.add_argument("--reps", type=int, default=32)
    p.add_argument(
        "--sizes", nargs="+", type=int, default=[2048, 65536, 262144, 1048576]
    )
    main(p.parse_args())
