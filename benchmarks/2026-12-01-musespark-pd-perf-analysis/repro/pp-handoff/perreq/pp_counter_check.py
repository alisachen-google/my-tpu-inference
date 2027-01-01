"""Confirm synthetic edge, suspended-phase and hash counter consistency."""
import sys,runpy
from sglang.srt.mem_cache.unified_cache import _pp_radix_counter as c
c._active=True
runpy.run_path(sys.argv[1],run_name="__main__")
assert not c._walk
for k in sorted(c._summary):
    z=c._summary[k]
    assert z[0]>0 and z[2]>0 and z[4]>=0
    print(k,*z[:2],*z[3:9],z[10])
