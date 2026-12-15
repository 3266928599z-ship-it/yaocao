import json
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from test_nova2_teleop import sample
from nova2_teleop import DEFAULT_CONFIG, TeleopPlanner, load_config, fresh_hand, TeleopDashboard
from nova2_diagnostics import Diagnostics


class Reliability(unittest.TestCase):
    def test_release_requires_new_neutral(self):
        from core.control_loop import preview_origin
        cfg = load_config(DEFAULT_CONFIG)
        planner = TeleopPlanner(cfg)
        for seq, held in enumerate([False, True, False, True]):
            action = planner.update(dict(sample(seq, trigger=held), control_epoch=seq),
                                    lambda: preview_origin(cfg))
            if seq == 2:
                self.assertEqual(action.kind, "release")
                self.assertIn("pressed=False", action.reason)
        self.assertFalse(planner.engaged)

    def test_backlog(self):
        from core.inputs import DelayTracker
        tracker = DelayTracker()
        self.assertEqual(tracker.observe(1000, 500), 0)
        self.assertAlmostEqual(tracker.observe(1040, 500.25), .21)
        self.assertIsNone(fresh_hand(dict(sample(2), relative_delay_s=.21), True))
        self.assertIsNotNone(fresh_hand(dict(sample(3), relative_delay_s=.01), True))

    def test_async_ack_is_exclusive_and_errors_latch(self):
        sock = Mock()
        gate = threading.Event()
        def receive(_):
            gate.wait(1)
            raise TimeoutError()
        sock.recv.side_effect = receive
        dash = TeleopDashboard("test", connect=Mock(return_value=sock))
        self.addCleanup(dash.close)
        self.addCleanup(gate.set)
        dash.enable_async_ack()
        dash.sendRecvMsg("ServoJ(1)")
        self.assertTrue(dash.pending)
        with self.assertRaises(RuntimeError):
            dash.sendRecvMsg("ServoJ(2)")
        gate.set()
        with self.assertRaises(TimeoutError):
            dash.finish_ack()
        self.assertFalse(dash.connected)
        sock.sendall.assert_called_once()

    def test_summary(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.jsonl"
            log = Diagnostics(path)
            for dt in (25, 30, 35):
                log.record(cycle_ms=dt, action="idle")
            log.close()
            last = json.loads(path.read_text().splitlines()[-1])
            self.assertEqual(last["summary"]["cycle_ms"]["p50"], 30)
            self.assertEqual(last["dropped"], 0)

    def test_offline_replay(self):
        from tools.replay import replay
        rows = [{"snapshot": sample(i, x=i*.001, trigger=i>0)} for i in range(4)]
        with patch("socket.create_connection", side_effect=AssertionError):
            out = list(replay(rows, load_config(DEFAULT_CONFIG)))
            self.assertEqual([r["action"] for r in out], ["idle", "engage", "pose", "pose"])
            self.assertEqual(list(replay(rows, load_config(DEFAULT_CONFIG), delay_ms=250))[-1]["action"], "lost")

    def test_gripper_cancel(self):
        from robot.jobs import GripperJob
        started = threading.Event()
        def move(active):
            started.set()
            while active():
                time.sleep(.001)
            return "released"
        job = GripperJob(move)
        self.addCleanup(job.close)
        self.assertTrue(started.wait(1))
        self.assertFalse(job.done)
        job.close()
        self.assertEqual(job.result(), "released")

    def test_successful_ack_required_before_reuse(self):
        sock = Mock()
        sock.recv.side_effect = [b"0,{},Servo", b"J(1);", b"0,{},Stop();"]
        dash = TeleopDashboard("test", connect=Mock(return_value=sock))
        self.addCleanup(dash.close)
        dash.enable_async_ack()
        dash.sendRecvMsg("ServoJ(1)")
        self.assertGreaterEqual(dash.finish_ack(), 0)
        self.assertEqual(dash.Stop(), "0,{},Stop();")
        self.assertEqual(sock.sendall.call_count, 2)

    def test_semantic_release_does_not_log_interruption(self):
        from core.control_loop import run_loop
        cfg = load_config(DEFAULT_CONFIG)
        log, receiver = Mock(), Mock()
        receiver.latest.side_effect = [dict(sample(i, trigger=i == 1), control_epoch=i)
                                       for i in range(3)] + [KeyboardInterrupt()]
        with patch("time.sleep"), patch("builtins.print"), self.assertRaises(KeyboardInterrupt):
            run_loop(receiver, TeleopPlanner(cfg), diagnostics=log)
        events = [c.kwargs for c in log.record.call_args_list if "action" in c.kwargs]
        self.assertEqual(events[-1]["action"], "release")
        self.assertTrue(all(not e["input_block_reason"] for e in events))

    def test_replay_solver_paths(self):
        from tools.replay import replay
        cfg = load_config(DEFAULT_CONFIG)
        q = [-61.276, -5.237, -87.199, -82.891, -51.911, 91.954]
        tcp = [7.543, -371.215, 378.71, -52.713, -83.925, 133.41]
        rows = [dict(snapshot=sample(i, x=.0001*i, trigger=i>0), tool_value=[0]*6,
                     actual_joint_deg=q, actual_tcp=tcp, feedback_stamp=i*30)
                for i in range(4)]
        with patch("socket.create_connection", side_effect=AssertionError), patch("robot.backend.QP_BUDGET_S", 1.):
            for mode in ("current", "qp", "qp-baseline"):
                cfg.tracking_controller = mode
                out = list(replay(rows, cfg))
                self.assertIsNotNone(out[-1]["candidate_deg"], (mode, out))

    def test_replay_preserves_live_validation(self):
        from tools.replay import replay
        snap = sample(1)
        snap["frame"]["hands"]["right"]["profiles"] = ["generic-hand-select"]
        out = list(replay([{"event": "session", "mode": "live"}, {"snapshot": snap}],
                          load_config(DEFAULT_CONFIG)))
        self.assertEqual(out[0]["action"], "lost")

    def test_late_ack_blocks_new_motion_and_stop_is_checked(self):
        from robot.backend import NovaBackend
        sock = Mock()
        gate = threading.Event()
        def reply(_):
            gate.wait(1)
            return b"0,{},ServoJ(1);" if sock.sendall.call_count == 1 else b"0,{},Stop();"
        sock.recv.side_effect = reply
        dash = TeleopDashboard("offline", connect=Mock(return_value=sock))
        self.addCleanup(dash.close)
        self.addCleanup(gate.set)
        dash.enable_async_ack()
        dash.sendRecvMsg("ServoJ(1)")
        backend = NovaBackend.__new__(NovaBackend)
        backend.robot, backend.sent_motion, backend.live = dash, True, True
        backend.wait_for_standstill = Mock()
        def alert(message, **kwargs):
            if "尚未发送" in message:
                gate.set()
        with patch("builtins.print", side_effect=alert):
            backend.stop_and_observe("超期")
        self.assertTrue(gate.is_set())
        self.assertEqual([c.args[0] for c in sock.sendall.call_args_list], [b"ServoJ(1)", b"Stop()"])
        backend.wait_for_standstill.assert_called_once()

    def test_gripper_steps_can_be_paused_and_released(self):
        from nova2_gripper import Gripper, FAULT, POSITION
        registers = {FAULT: 0}
        g = Gripper(None, 0, None)
        g.limits = lambda: (0, 260)
        g.ready_arm = lambda: None
        g.idle_state = g.status = lambda: (1, 1, registers.get(POSITION, 0))
        g.read = registers.__getitem__
        g._set_register = registers.__setitem__
        active = True
        steps = g.hold_steps(opening=True, still_active=lambda: active)
        with patch("time.sleep", side_effect=AssertionError):
            self.assertEqual(next(steps), "waiting_feedback")
            active = False
            with self.assertRaises(StopIteration) as finished:
                next(steps)
        self.assertIn("停止", finished.exception.value)
        self.assertEqual(registers[POSITION], 6)

    def test_preview_log_round_trip(self):
        from core.control_loop import run_loop
        from tools.replay import replay
        from analyze_teleop_log import read_log
        receiver = Mock()
        receiver.latest.side_effect = [sample(i, trigger=i in (1, 2), x=.001*i) for i in range(4)] + [KeyboardInterrupt()]
        cfg = load_config(DEFAULT_CONFIG)
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "run.jsonl"
            log = Diagnostics(path)
            try:
                with patch("time.sleep"), patch("builtins.print"), self.assertRaises(KeyboardInterrupt):
                    run_loop(receiver, TeleopPlanner(cfg), diagnostics=log)
            finally:
                log.close()
            _, rows, dropped, invalid = read_log(path)
            self.assertEqual((dropped, invalid), (0, 0))
            actions = list(replay(rows, cfg))
            expected = [r for r in rows if r.get("action")]
            self.assertEqual([r["action"] for r in actions], [r["action"] for r in expected])
            self.assertEqual(actions[2]["target_tcp"], expected[2]["target_tcp"])
