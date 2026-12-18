import tempfile, time, unittest, json
from pathlib import Path
import numpy as np
import capture as c
import episodes as ep


class CaptureTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.p = Path(tmp.name)
        self.r = c.Recorder(self.p, "T001", "test")
        self.addCleanup(self.r.close)

    def wait(self, phase):
        for i in range(200):
            if self.r.phase == phase:
                return
            time.sleep(0.01)
        self.fail(self.r.hud())

    def record(self, skip=-1, offset=0):
        r = self.r
        r.put("grip", dict(actual=60, target=80, limits=[0, 100], status=1))
        r.switch("start")
        self.wait("rec")
        t = time.monotonic_ns()
        for i in range(31):
            stamp = t + round(i * 1e9 / 30)
            for k in (0, 1):
                if k and i == skip:
                    continue
                r.frame(
                    k,
                    np.full((32, 48, 3), 50 + k * 100, np.uint8),
                    stamp + k * offset,
                    seq=i,
                )
            r.put("state", dict(t=stamp, q=[i] * 6))
            r.put("action", dict(t=stamp, q=[i + 1] * 6))
        r.switch("end")
        r.switch("success")
        self.wait("idle")
        return r.path

    def test_align(self):
        p = self.record()
        q = ep.check(p)
        self.assertEqual(q["quality"], "PASS", q)
        rows = ep.pq.read_table(p / "aligned.parquet").to_pylist()
        self.assertEqual(len(rows), 21)
        self.assertAlmostEqual(rows[0]["action"][0], np.pi / 180)
        self.assertEqual(rows[0]["state"][-1], 0.6)
        self.assertNotEqual(p, self.record())

    def test_gap(self):
        self.assertEqual(ep.check(self.record(12))["quality"], "FAIL")

    def test_short_camera(self):
        self.assertEqual(ep.check(self.record(offset=300000000))["quality"], "FAIL")

    def test_black(self):
        p = self.record()
        (p / "cam0_0000000.jpg").write_bytes(b"")
        self.assertEqual(ep.check(p)["quality"], "FAIL")

    def test_interrupt(self):
        self.r.switch("start")
        self.r.close()
        self.assertEqual(ep.read(self.r.path / "result.json")["result"], "interrupted")

    def test_recovery(self):
        p = self.p
        (p / "streams.jsonl").write_text('{}\n{"broken"')
        ep.recover(p)
        self.assertEqual((p / "recovered.jsonl").read_text(), "{}\n")

    def test_buttons(self):
        def press(x, y):
            self.r.buttons(
                {
                    "frame": {
                        "hands": {
                            "left": {
                                "buttons": [{}] * 4 + [dict(pressed=x), dict(pressed=y)]
                            }
                        }
                    }
                }
            )

        press(0, 0)
        press(1, 0)
        self.wait("rec")
        press(0, 0)
        press(0, 1)
        self.wait("confirm")
        press(0, 0)
        press(0, 1)
        self.wait("idle")
        self.assertEqual(ep.read(self.r.path / "result.json")["result"], "failed")

    def test_adapter(self):
        from unittest.mock import MagicMock, patch

        p = self.record()
        fake = MagicMock()
        with patch.dict(
            "sys.modules", {"lerobot.common.datasets.lerobot_dataset": fake}
        ):
            ep.export([p], "local/unit")
        create = fake.LeRobotDataset.create
        self.assertEqual(create.call_args.kwargs["features"]["image"]["dtype"], "image")
        frame = create.return_value.add_frame.call_args.args[0]
        self.assertEqual(frame["actions"].shape, (7,))
        self.assertEqual(frame["wrist_image"][0, 0, 0], 150)
        self.assertEqual(create.return_value.add_frame.call_count, 21)
