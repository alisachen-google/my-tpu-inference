"""Shared page geometry and event order for the fixed-arrival D replay."""

REAL = 256
CAP = 6_614_784  # Original FULL token capacity in the 1/16 D profile.
WIN = 2047


def events(rows):
    for i, (start, first, end, p, o, actual, path) in enumerate(rows):
        yield start, i, 0, 0
        yield first, i, 1, p
        last = p + o - 1
        # Reserve two q8 verify windows and advance by page, including the
        # extra page a reservation may touch at the end of a decode.
        for pos in range(((p + 16 + 255) // 256) * 256 - 15, last + 1, 256):
            assert pos > p
            yield first + (end - first) * (pos - p) / (o - 1), i, 2, pos
        # The allocation frontier advances 16 positions ahead of the
        # retained cursor. Move the latter when a full old page expires.
        for pos in range((p // 256 + 9) * 256, last + 1, 256):
            yield first + (end - first) * (pos - p) / (o - 1), i, 2, pos
        yield end, i, 3, last
