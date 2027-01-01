"""Add the same temporary aggregate counters to the selected four builds."""

import ast
import os
import sys
from pathlib import Path

root = Path(sys.argv[1])
core = Path(os.environ["core270"])
obs = core.with_name("_pp_radix_counter.py")
base = Path(__file__).parent
edits = {obs: (base / "pp_radix_counter.py").read_text()}


def one(s, a, b):
    assert s.count(a) == 1, (a, s.count(a))
    return s.replace(a, b)


def module(p):
    return one(
        (root / p).read_text(),
        "from sglang.srt.mem_cache.radix_cache import RadixKey",
        "from sglang.srt.mem_cache.unified_cache import _pp_radix_counter as _radix_probe\nfrom sglang.srt.mem_cache.radix_cache import RadixKey",
    )


s = module(core)
for name, kind in [
    ("begin_insert", "device"),
    ("resume_insert", "resume"),
    ("match_prefix", "lookup"),
    ("match_full_device_prefix", "full"),
    ("insert_host", "host"),
]:
    a = "    def " + name + "("
    s = one(s, a, '    @_radix_probe.timing("' + kind + '")\n' + a)
for name, kind in [("_insert_walk_step", "device"), ("insert_host", "host")]:
    i = s.index("    def " + name + "(")
    j = s.index("\n    def ", i)
    q = s[i:j]
    (line,) = [line for line in q.splitlines() if "prefix_len = node.key.match" in line]
    q = one(
        q,
        line,
        line
        + "\n"
        + line[: len(line) - len(line.lstrip())]
        + '_radix_probe.edge("'
        + kind
        + '", prefix_len)',
    )
    s = s[:i] + q + s[j:]
edits[core] = s
p = Path(os.environ["h271"])
s = module(p)
(a,) = [a for a in s.splitlines() if "hashes = _page_hashes(" in a]
edits[p] = one(
    s,
    a,
    "    _t = _radix_probe.tic()\n"
    + a
    + '\n    _radix_probe.toc("hash", _t, key, core)',
)
for k in ["u271", "v271"]:
    p = Path(os.environ[k])
    s = (root / p).read_text()
    a = "from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams"
    s = one(
        s,
        a,
        a
        + "\nfrom sglang.srt.mem_cache.unified_cache import _pp_radix_counter as _radix_probe",
    )
    i = s.index("            key = ", s.index("# Matching can split a node, so every"))
    j = s.index("            match = ", i)
    assert "aligned_prompt_key(" in s[i:j] or ".page_aligned(" in s[i:j]
    edits[p] = (
        s[:i]
        + "            _t = _radix_probe.tic()\n"
        + s[i:j]
        + '            _radix_probe.toc("bootstrap", _t, key)\n'
        + s[j:]
    )
for p, s in edits.items():
    ast.parse(s)
assert not (root / obs).exists()
for p, s in edits.items():
    (root / p).write_text(s)
