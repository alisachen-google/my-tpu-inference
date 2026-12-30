"""Test the XPlane reader with synthetic events and no service data."""

import io
import tarfile
import tempfile
import unittest
from pathlib import Path

try:
    from xplane_pb2 import XSpace
except ModuleNotFoundError:
    XSpace = None

if XSpace is not None:
    from xplane_step43 import extract, summarize


def space():
    x = XSpace()
    for tc in range(2):
        p = x.planes.add(name=f"/device:TPU:{tc}")
        p.event_metadata[1].name = "%muse_megakernel_r32_q8.1 = test"
        p.event_metadata[2].name = "bench_muse_megakernel_step_L200_split8_fwd(3)"
        p.event_metadata[3].name = "unrelated op"
        ops = p.lines.add(name="XLA Ops", timestamp_ns=1000)
        mods = p.lines.add(name="XLA Modules", timestamp_ns=999)
        for i in (2, 0, 1):
            t = i * 50000000
            mods.events.add(metadata_id=2, offset_ps=t, duration_ps=40000000)
            ops.events.add(
                metadata_id=1,
                offset_ps=t,
                duration_ps=(10 + (i if tc else 2 - i)) * 1000000,
            )
            ops.events.add(metadata_id=3, offset_ps=t, duration_ps=20)
    return x


@unittest.skipIf(XSpace is None, "Generate xplane_pb2 with protoc before running")
class XPlaneTest(unittest.TestCase):
    def test_local_streams(self):
        out = extract(space())
        self.assertEqual(out["sample_us"]["tc0"], [12, 11, 10])
        self.assertEqual(out["sample_us"]["tc1"], [10, 11, 12])
        self.assertEqual(out["sample_us"]["core_max"], [12, 11, 12])
        self.assertEqual(out["median_us"]["module_max"], 40)
        self.assertEqual(out["median_us"]["core_abs_delta"], 2)

    def test_missing(self):
        x = space()
        del x.planes[0]
        with self.assertRaisesRegex(ValueError, "two local"):
            extract(x)

    def test_partial(self):
        x = space()
        del x.planes[1].lines[1].events[2]
        with self.assertRaisesRegex(ValueError, "missing steps"):
            extract(x)

    def test_unrelated_module(self):
        x = space()
        x.planes[0].lines[0].timestamp_ns = 0
        with self.assertRaisesRegex(ValueError, "fall within"):
            extract(x)

    def test_archive(self):
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "trace.tgz"
            data = space().SerializeToString()
            with tarfile.open(f, "w:gz") as tf:
                for i in [1, 2]:
                    e = tarfile.TarInfo(
                        f"steps/trace{i}/test/plugins/profile/test.xplane.pb"
                    )
                    e.size = len(data)
                    tf.addfile(e, io.BytesIO(data))
            self.assertEqual(set(summarize(f)), {"trace1/test", "trace2/test"})


if __name__ == "__main__":
    unittest.main()
