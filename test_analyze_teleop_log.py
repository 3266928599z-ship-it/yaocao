import contextlib
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import xml.etree.ElementTree as ET

from analyze_teleop_log import main, metrics, read_log, series, split_segments


def trial(mode):
    return [
        dict(event="session", mode=mode, pose_filter=mode == "live"),
        dict(monotonic_s=5, action="engage", stream="a", seq=1),
        *[
            dict(monotonic_s=5 + i / 4, action="pose", stream="a", seq=min(i + 1, 3),
                 hand_pose=dict(position=[i / 1000, 0, 0], orientation=[0, 0, 0, 1]),
                 target_tcp=[i, 0, 0, 0, 0, 179 if i == 1 else -179],
                 actual_tcp=[0] * 6, feedback_stamp=min(i, 2),
                 sent_joint_deg=[0] * 6 if mode == "live" else None)
            for i in (1, 2, 3)
        ],
        dict(monotonic_s=6, event="stop_requested"),
        dict(monotonic_s=6.1, event="standstill_confirmed"),
        dict(monotonic_s=6.2, action="release", stream="a"),
        dict(dropped=0),
    ]


class LogAnalysisTests(unittest.TestCase):
    def test_segments_and_samples(self):
        rows = trial("live")[1:-1]
        segment, = split_segments(rows)
        self.assertEqual(segment.end, 6)
        self.assertEqual(len(list(series(segment, "actual_tcp"))), 2)
        hand = list(series(segment, "hand_pose"))
        self.assertEqual(len(hand), 2)
        self.assertAlmostEqual(metrics(hand, "hand_pose")[0][3], 1)
        self.assertAlmostEqual(metrics(list(series(segment, "target_tcp")), "target_tcp")[-1][3], 2)

    def test_duplicate_idle_and_session_change(self):
        rows = [
            dict(monotonic_s=0, action="engage", stream="a", reference_space="first", seq=1),
            dict(monotonic_s=1, action="idle", stream="a", reference_space="first", seq=1),
            dict(monotonic_s=2, action="idle", stream="a", reference_space="second", seq=1),
            dict(monotonic_s=3, action="engage", stream="a", reference_space="second", seq=2),
        ]
        first, second = split_segments(rows)
        self.assertEqual(first.end, 2)
        self.assertEqual(len(first.rows), 2)
        self.assertEqual(second.start, 3)

    def test_legacy_truncated_log(self):
        with TemporaryDirectory() as root:
            path = Path(root) / "old.jsonl"
            path.write_text(json.dumps(dict(monotonic_s=1, action="engage")) + '\n{"mono', encoding="utf-8")
            metadata, rows, dropped, invalid = read_log(path)
            self.assertEqual(metadata["mode"], "未知")
            self.assertIsNone(dropped)
            self.assertEqual((len(rows), invalid), (1, 1))

    def test_compare_reports(self):
        with TemporaryDirectory() as root:
            root = Path(root)
            for mode in ("robot-preview", "live"):
                (root / mode).write_text("\n".join(map(json.dumps, trial(mode))), encoding="utf-8")
            log = io.StringIO()
            with contextlib.redirect_stdout(log):
                result = main([str(root / "robot-preview"), "--segment", "1", "--window", ".2", ".8",
                               "--compare", str(root / "live"), "--compare-segment", "1",
                               "--compare-window", ".2", ".8", "--out", str(root)])
            self.assertEqual(result, 0)
            self.assertIn("指标差值", log.getvalue())
            preview_csv = (root / "run1-segment1-summary.csv").read_text(encoding="utf-8-sig")
            self.assertIn("target_tcp", preview_csv)
            self.assertNotIn("actual_tcp", preview_csv)
            live_csv = (root / "run2-segment1-summary.csv").read_text(encoding="utf-8-sig")
            self.assertIn("actual_tcp", live_csv)
            svg = root / "run2-segment1-trajectory.svg"
            ET.parse(svg)
            self.assertIn("standstill_confirmed", svg.read_text(encoding="utf-8"))
