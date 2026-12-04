"""Offline check of a bf16-native exp2 for the attention tile (numpy emulation of bf16 arithmetic).

exp2(x), x in [-64, 63]:  t = x + 192 (bf16 add rounds to an integer r + 192), f = x - (t - 192) in [-0.5, 0.5],
poly = c0 + f * (c1 + f * c2), scale = 2^r from the bits of t, result = poly * scale. Every op rounds to bf16.
"""
import itertools
import numpy as np


def bf16(x):
    """Round float64/float32 to bfloat16 (round to nearest even), returned as float64."""
    a = np.asarray(x, dtype=np.float32)
    b = a.view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32).astype(np.float64)


def all_bf16(lo, hi):
    """Every bf16 value in [lo, hi]."""
    hi16 = np.arange(0, 1 << 16, dtype=np.uint32) << 16
    v = hi16.view(np.float32).astype(np.float64)
    v = v[np.isfinite(v)]
    return np.unique(v[(v >= lo) & (v <= hi)])


def exp2_bf16(x, c0, c1, c2):
    xc = np.minimum(np.maximum(x, -64.0), 63.0)
    t = bf16(xc + 192.0)
    r = t - 192.0                      # exact
    f = bf16(xc - r)                   # exact for bf16 x
    inner = bf16(c1 + bf16(f * c2))
    poly = bf16(c0 + bf16(f * inner))
    return poly * np.exp2(r), r, f     # power-of-two scale is exact


xs = all_bf16(-64.0, 63.0)
truth = np.exp2(xs)
truth_bf16 = bf16(truth)
print("bf16 inputs in [-64, 63]:", xs.size)

# Least squares on Chebyshev nodes for 2^f on [-0.5, 0.5] (relative error), then a search over nearby bf16 constants.
k = np.arange(4000)
fn = 0.5 * np.cos(np.pi * (k + 0.5) / k.size)
A = np.stack([np.ones_like(fn), fn, fn * fn], axis=1) / np.exp2(fn)[:, None]
c_ls = np.linalg.lstsq(A, np.ones_like(fn), rcond=None)[0]
print("least-squares quadratic:", c_ls, "max rel err (exact arithmetic): %.5f" %
      np.max(np.abs((c_ls[0] + fn * (c_ls[1] + fn * c_ls[2])) / np.exp2(fn) - 1)))


def neighbours(c, n=3):
    base = float(bf16(c))
    out = {base}
    b = np.float32(base).view(np.uint32)
    for d in range(-n, n + 1):
        out.add(float(np.uint32(int(b) + d * 0x10000).view(np.float32)))
    return sorted(out)


best = None
for c0, c1, c2 in itertools.product(neighbours(c_ls[0]), neighbours(c_ls[1]), neighbours(c_ls[2])):
    y, _, _ = exp2_bf16(xs, c0, c1, c2)
    rel = np.abs(y / truth - 1)
    score = rel.max()
    if best is None or score < best[0]:
        best = (score, c0, c1, c2, np.sqrt(np.mean(rel ** 2)))
print("best bf16 constants: c0=%r c1=%r c2=%r  max rel err %.5f  rms %.5f" % (best[1], best[2], best[3], best[0], best[4]))

c0, c1, c2 = best[1:4]
y, r, f = exp2_bf16(xs, c0, c1, c2)
print("f range: [%.3f, %.3f]; r range: [%d, %d]" % (f.min(), f.max(), r.min(), r.max()))
ref_rel = np.abs(truth_bf16 / truth - 1)
print("for scale: exact 2^x rounded to bf16 has max rel err %.5f, rms %.5f" % (ref_rel.max(), np.sqrt(np.mean(ref_rel ** 2))))
ulps = np.abs(y - truth_bf16) / (np.exp2(np.floor(np.log2(truth_bf16))) * 2.0 ** -7)
print("distance from correctly rounded bf16 result, in bf16 ulps: max %.1f, mean %.2f, exact %.1f%%" % (ulps.max(), ulps.mean(), 100 * np.mean(ulps == 0)))

# Bit trick for the scale: bits(t) = (134 << 7) | w with w = r + 64; wanted bits = (w + 63) << 7.
t = bf16(np.minimum(np.maximum(xs, -64.0), 63.0) + 192.0)
bits = (np.asarray(t, np.float32).view(np.uint32) >> 16).astype(np.int64)
w = bits & 0x7F
e_bits = ((w + 0x3F) << 7).astype(np.uint32) << 16
scale = e_bits.view(np.float32).astype(np.float64)
print("scale bit trick matches 2^r for all inputs:", bool(np.all(scale == np.exp2(r))), "| bits high part constant 0x4300:", bool(np.all((bits & ~0x7F) == 0x4300)))
# Packed-pair form: two bf16 in one int32 word.
lo, hi = bits[0::2][: bits.size // 2], bits[1::2][: bits.size // 2]
word = (hi << 16) | lo
e = ((word & 0x007F007F) + 0x003F003F) << 7
print("packed int32 form: no carry between halves:", bool(np.all((e & 0xFFFF) == ((lo & 0x7F) + 0x3F) << 7)) and bool(np.all((e >> 16) == ((hi & 0x7F) + 0x3F) << 7)), "| max word fits int32:", bool(e.max() < 2 ** 31))

# The existing f32 cubic (_exp2_valu), result rounded to bf16, for comparison.
C = (1.0, 0.69583356, 0.22606716, 0.07802460)
x32 = np.maximum(xs, -126.0)
xi = np.floor(x32)
ff = x32 - xi
poly = C[0] + ff * (C[1] + ff * (C[2] + ff * C[3]))
y3 = bf16(poly * np.exp2(xi))
rel3 = np.abs(y3 / truth - 1)
print("existing f32 cubic, rounded to bf16: max rel err %.5f, rms %.5f" % (rel3.max(), np.sqrt(np.mean(rel3 ** 2))))
