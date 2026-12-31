"""Check inserts with an adjacent fast-match module in an isolated process.

Place a trusted copy of fast_radix_match.py beside this script or
run on a checkout that includes it. Activate exactly the declared
specs, and check the targets changed before dispatch to the CPU tests.
"""

from pathlib import Path
import sys
import pkgutil
import runpy

import pytest

from sglang.srt.plugins.hook_registry import HookRegistry

if Path(__file__).with_name("fast_radix_match.py").exists():
    from fast_radix_match import hook_specs
else:
    from sglang_tpu.hooks.fast_radix_match import hook_specs


def check():
    specs = hook_specs()
    original = {name: pkgutil.resolve_name(name) for name, _, _ in specs}
    assert len(original) == 5
    for spec in specs:
        HookRegistry.register(*spec)
    HookRegistry.apply_hooks()
    assert all(pkgutil.resolve_name(k) is not fn for k, fn in original.items())


if __name__ == "__main__":
    check()
    script = sys.argv.pop(0)
    if sys.argv[0] == "pytest":
        sys.exit(
            pytest.main(["-q", "-p", "no:cacheprovider", "--tb=short", *sys.argv[1:]])
        )
    runpy.run_path(sys.argv[0], run_name="__main__")
