"""Verify registered prefix comparisons against control using synthetic integer paths."""

import sys
from functools import partial
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.plugins.hook_registry import HookRegistry
from sglang_tpu.hooks import HOOKS

import pp_touch_replay as replay

target = "sglang.srt.mem_cache.radix_cache.RadixKey.match_at"
chosen = [(name, hook, method) for name, hook, method in HOOKS if name == target]
assert len(chosen) in (0, 1)
expect = int(sys.argv.pop(1))
assert len(chosen) == expect, (chosen, expect)
# The registry propagates patched aliases into module globals. Keep a container.
original = (RadixKey.match_at,)
if chosen:
    assert not HookRegistry._hooks.get(target)
    for row in chosen:
        HookRegistry.register(*row)
    HookRegistry.apply_hooks()
    assert target in HookRegistry._patched
    assert RadixKey.match_at is not original[0]
    assert RadixKey.match_at.__wrapped__ is original[0]
impl = RadixKey.match_at
calls = wide = cross = 0


def count(self, other, offset, page_size=1):
    global calls, wide, cross
    length = min(len(self), len(other) - offset)
    calls += 1
    wide += int(length > page_size)
    cross += int(length > 4096)
    return impl(self, other, offset, page_size)


RadixKey.match_at = count
replay.run = partial(replay.run, verify_steps=True)
replay.main()
assert calls > 0 and wide > 0
print("hook", expect, "calls", calls, "multi", wide, "long", cross, file=sys.stderr)
