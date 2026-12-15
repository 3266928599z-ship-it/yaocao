"""Offline tests for the VR-to-Nova target mapping and command guards."""
import asyncio
from contextlib import nullcontext
import math
import json
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import AsyncMock, Mock, patch

import numpy as np

from nova2_gripper import GripperCalibrationError
from nova2_kinematics import Nova2Kinematics, rotation_angle
from nova2_teleop import LIMITS
from nova2_teleop_calibrate import fit_basis, fit_horizontal_basis, fit_horizontal_sweep, headset_instructions, prepare_live_tracking
from nova2_teleop import (
    BaseJogLimit, HandTargetRejected, InputReceiver, LocalIKBlocked, NovaBackend, RobotFeedback, TeleopDashboard, TeleopPlanner,
    DEFAULT_CONFIG, TrackingSpaceChanged, fresh_hand, load_config, matrix_rpy, rpy_matrix, run_live_session, run_loop,
    wrist_error_vector,
)


def sample(seq, x=0., angle=0., trigger=False, a=False, b=False, stream=1, age=0., squeeze=False, axes=()):
    half = math.radians(angle) / 2
    pose = {"position": [x, 1., -.3], "orientation": [0., math.sin(half), 0., math.cos(half)]}
    return {
        "connected": True, "age_s": age, "stream_id": stream,
        "received_monotonic": time.monotonic()-age,
        "frame": {
            "seq": seq, "time_ms": seq * 20, "reference_space": "local-floor",
            "head": pose, "head_emulated_position": False,
            "hands": {"left": None, "right": {
                "pose": pose, "emulated_position": False, "mapping": "xr-standard",
                "profiles": ["meta-quest-touch-plus"],
                "buttons": [{"pressed": v, "touched": v, "value": float(v)}
                            for v in (trigger, squeeze, False, False, a, b)], "axes": list(axes),
            }},
        },
    }


class TeleopTests(unittest.TestCase):
    def setUp(self):
        # Keep offline tests independent of the operator's current Quest session.
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.config_path = Path(self.temp.name) / "config.json"
        self.config_path.write_text(json.dumps({
            "quest_to_base_rotation": None, "calibration_stream_id": None,
            "calibration_reference_space": None, "translation_scale": .25,
            "max_translation_mm": 80., "max_rotation_deg": 30.,
            "workspace_min_mm": None, "workspace_max_mm": None,
            "tool_index": None, "max_joint_speed_deg_s": 3., "servo_validated": False,
        }))
        self.config = load_config(self.config_path)
        self.planner = TeleopPlanner(self.config, strict=True)
        self.tcp = Mock(return_value=np.array([300., 20., 200., 0., 0., 0.]))

    def update(self, seq, **kwargs):
        return self.planner.update(sample(seq, **kwargs), self.tcp)

    def test_stick_tolerance_matches_server(self):
        from quest_webxr_server import held_control
        for axis, x, y in (("base", .7, .6), ("lift", .6, .7)):
            self.update(0, axes=[0, 0, 0, 0])
            tilted = sample(1, axes=[0, 0, x, y])
            self.assertEqual(held_control(tilted["frame"]), (axis, True))
            self.assertEqual(self.planner.update(tilted, self.tcp).kind, axis)
            diagonal = sample(2, axes=[0, 0, .7, .68])
            self.assertIsNone(held_control(diagonal["frame"]))
            self.assertEqual(self.planner.update(diagonal, self.tcp).kind, "release")
            self.planner = TeleopPlanner(self.config, strict=True)

    def test_coalesced_trigger_release_prevents_continued_motion(self):
        for seq in range(2):
            self.planner.update(dict(sample(seq, trigger=bool(seq)), control_epoch=0), self.tcp)
        action = self.planner.update(dict(sample(3, trigger=True), control_epoch=1), self.tcp)
        self.assertEqual(action.kind, "release")
        self.assertFalse(self.planner.engaged)
        action = self.planner.update(dict(sample(4, trigger=True), control_epoch=1), self.tcp)
        self.assertEqual(action.kind, "idle")

    def test_speed_uses_capture_time_and_resets_after_gap(self):
        with patch("nova2_teleop.ssl.create_default_context"):
            receiver = InputReceiver("https://localhost/?k=test", "test")
        receiver.accept_snapshot(sample(1))
        receiver.accept_snapshot(sample(2, x=.01))
        np.testing.assert_allclose(receiver.latest()["hand_velocity_m_s"], [.5, 0, 0])
        receiver.accept_snapshot(sample(20, x=.2))
        self.assertNotIn("hand_velocity_m_s", receiver.latest())

    def test_pose_filter_step_release_and_raw_jump(self):
        self.config.pose_filter = True
        self.config.max_hand_frame_jump_mm = 80.
        self.update(0)
        self.update(1, trigger=True)
        goal = self.update(2, x=.01, angle=10, trigger=True).target
        alpha = 1 - math.exp(-.020/.050)
        self.assertAlmostEqual(np.linalg.norm(goal[:3] - self.tcp.return_value[:3]), 2.5 * alpha)
        self.assertAlmostEqual(rotation_angle(rpy_matrix(goal[3:])), 10 * alpha)
        self.assertEqual(self.update(3, trigger=False).kind, "release")
        self.update(4, x=.2, trigger=True)
        reanchored = self.update(5, x=.2, trigger=True).target
        np.testing.assert_allclose(reanchored, self.tcp.return_value)
        self.assertEqual(self.update(6, x=.29, trigger=True).kind, "reclutch")

    def test_input_start_retries_handshake_and_waits_for_first_service_snapshot(self):
        async def snapshots():
            if socket.recv.await_count == 1:
                return json.dumps({"connected": False, "frame": None})
            await asyncio.sleep(5)
            return "{}"
        socket = AsyncMock()
        socket.recv.side_effect = snapshots
        with (patch("nova2_teleop.ssl.create_default_context") as tls,
              patch("core.receiver.connect", AsyncMock(side_effect=[TimeoutError(), socket])) as opening,
              patch("builtins.print")):
            with InputReceiver("https://example.test:8443/monitor?k=test", "cert") as receiver:
                self.assertEqual(receiver.latest(), {"connected": False, "frame": None})
            self.assertEqual(opening.await_count, 2)
            self.assertEqual(opening.call_args.args[0], "wss://example.test:8443/ws/teleop?k=test")
            self.assertIs(opening.call_args.kwargs["ssl"], tls.return_value)
            self.assertFalse(receiver.thread.is_alive())
            socket.close.assert_awaited_once()

    def test_instruction_handshake_timeout_names_channel_and_message_is_never_replayed(self):
        socket = AsyncMock()
        socket.send.side_effect = asyncio.TimeoutError()
        with (patch("nova2_teleop_calibrate.ssl.create_default_context"),
              patch("core.receiver.connect", AsyncMock(side_effect=[asyncio.TimeoutError(),
                    asyncio.TimeoutError(), socket])) as opening,
              patch("builtins.print"),
              headset_instructions("https://example.test:8443/monitor?k=test", "cert") as notify):
            with self.assertRaisesRegex(ConnectionError, "/ws/calibration 连续两次握手超时"):
                notify("第一次")
            socket.send.assert_not_awaited()
            with self.assertRaisesRegex(ConnectionError, "发送头显提示超时"):
                notify("第二次")
            self.assertEqual(opening.await_count, 3)
            socket.send.assert_awaited_once()
            socket.close.assert_awaited_once()

    def test_relative_clutch(self):
        self.assertEqual(self.update(0, trigger=True).kind, "idle")
        self.tcp.assert_not_called()
        self.update(1)
        self.assertEqual(self.update(2, trigger=True).kind, "engage")
        action = self.update(3, x=.04, angle=10, trigger=True)
        self.assertEqual(action.kind, "pose")
        np.testing.assert_allclose(action.target, [300., 10., 200., 0., 0., 10.], atol=1e-8)
        self.assertEqual(self.update(3, x=.04, trigger=True).kind, "idle")
        self.assertEqual(self.update(4, x=.04).kind, "release")
        self.assertEqual(self.update(5, x=.05, trigger=True).kind, "engage")
        self.assertEqual(self.tcp.call_count, 2)

    def test_gripper_edges(self):
        self.update(0)
        self.assertEqual(self.update(1, a=True).opening, 0)
        self.assertEqual(self.update(2, a=True).kind, "idle")
        self.update(3)
        self.assertEqual(self.update(4, b=True).opening, 1000)
        self.assertEqual(self.update(5, a=True, b=True).kind, "idle")
        self.update(6)
        self.update(7, trigger=True)
        self.assertEqual(self.update(8, trigger=True, a=True).kind, "pose")
        self.assertEqual(self.update(9, a=True).kind, "release")
        self.assertEqual(self.update(10, a=True).kind, "idle")

    def test_base_advances_on_fresh_held_frame_and_discards_expired_rate(self):
        with patch("nova2_teleop.time.monotonic", return_value=10.) as clock:
            self.update(0, axes=[0., 0., 0., 0.])
            held = sample(1, axes=[0., 0., -1., 0.])
            self.assertEqual(self.planner.update(held, self.tcp).kind, "base")
            self.assertAlmostEqual(self.planner.j1_velocity, .9)
            clock.return_value = 10.09
            tick = self.planner.update(held, self.tcp)
            self.assertEqual(tick.kind, "base")
            self.assertAlmostEqual(tick.j1_dt, .03)
            self.assertAlmostEqual(self.planner.j1_velocity, 1.8)
            clock.return_value = 10.21
            self.assertEqual(self.planner.update(held, self.tcp).kind, "lost")
            self.assertEqual(self.planner.j1_velocity, 0.)
            self.assertEqual(self.update(2, axes=[0., 0., -1., 0.]).kind, "idle")

    def test_thumbstick_requires_neutral_and_uses_standard_axes(self):
        def stick(seq, x, **kwargs):
            return self.update(seq, axes=[1., -1., x, .03], **kwargs)
        self.assertEqual(stick(0, -1.).kind, "idle")
        self.assertEqual(stick(1, .19).kind, "idle")
        left = stick(2, -.6)
        self.assertEqual(left.kind, "base")
        self.assertAlmostEqual(left.j1_speed, 1.5)
        self.assertEqual(stick(2, -.6).kind, "base")  # fresh held stick, same Quest frame
        self.assertEqual(stick(3, -1.).j1_speed, 3.)
        self.tcp.assert_called_once()
        self.assertEqual(stick(4, 0.).kind, "release")
        self.assertEqual(stick(5, 0.).kind, "idle")
        self.assertEqual(stick(6, 1.).j1_speed, -3.)
        self.assertEqual(self.update(7, axes=[1., 1.]).kind, "release")
        self.assertEqual(stick(8, 1.).kind, "idle")
        self.assertEqual(stick(9, 0.).kind, "idle")
        self.assertEqual(stick(10, 1.2).kind, "idle")  # malformed X never drives J1
        self.assertEqual(stick(11, 1.).kind, "idle")

    def test_lift_locks_pose_bounds_feedback_lead_and_requires_center_to_switch(self):
        center, up, down = [0,0,0,0], [0,0,.1,-1], [0,0,.1,1]
        anchor = self.tcp.return_value.copy()
        self.update(0, axes=center)
        self.assertEqual(self.update(1, axes=[0,0,.9,.91]).kind, "idle")
        first = self.update(2, axes=down)
        self.assertEqual((first.kind, first.z_speed), ("lift", -15.))
        self.assertAlmostEqual(first.target[2], anchor[2] - .45)
        for i in range(3, 40):
            action = self.planner.update(sample(i, angle=i, x=i*.01, axes=down), self.tcp,
                                         feedback={"ToolVectorActual": anchor})
        np.testing.assert_allclose(action.target, anchor - [0,0,2,0,0,0])
        np.testing.assert_array_equal(self.tcp.return_value, anchor)
        self.assertEqual(self.update(40, axes=[0,0,1,0]).kind, "release")
        self.assertEqual(self.update(41, axes=up).kind, "idle")
        self.update(42, axes=center)
        self.assertEqual(self.update(43, axes=up).z_speed, 15.)
        self.assertEqual(self.update(44, axes=up, a=True).kind, "release")
        self.update(45, axes=center)
        self.config.workspace_min = anchor[:3] - [10,10,1]
        self.config.workspace_max = anchor[:3] + [10,10,20]
        self.assertEqual(self.update(46, axes=down).kind, "reclutch")
        self.assertEqual(self.update(47, axes=down).kind, "idle")
        self.update(48, axes=center)
        self.assertEqual(self.update(49, axes=up).kind, "lift")

    def test_trigger_and_gripper_switches_do_not_start_another_motion(self):
        center, left = [0,0,0,0], [0,0,-1,0]
        self.update(0, axes=center)
        self.assertEqual(self.update(1, axes=left).kind, "base")
        self.assertEqual(self.update(2, axes=left, trigger=True).kind, "release")
        self.assertEqual(self.update(3, axes=center, trigger=True).kind, "idle")
        self.update(4, axes=center)
        self.tcp.return_value = np.array([302., 24., 200., 0., 0., 1.])
        self.assertEqual(self.update(5, axes=center, trigger=True).kind, "engage")
        pose = self.update(6, axes=left, trigger=True, x=.01)
        self.assertEqual(pose.kind, "pose")
        np.testing.assert_allclose(pose.target, self.tcp.return_value + [0., -2.5, 0., 0., 0., 0.])
        self.assertEqual(self.update(7, axes=left).kind, "release")
        self.assertEqual(self.update(8, axes=left).kind, "idle")
        self.update(9, axes=center)
        self.assertEqual(self.update(10, axes=left, b=True).kind, "idle")
        self.update(11, axes=center)
        self.assertEqual(self.update(12, axes=center, b=True).kind, "gripper")
        wrist = TeleopPlanner(self.config, strict=True, rotation_only=True)
        wrist.update(sample(0, axes=center), self.tcp)
        self.assertEqual(wrist.update(sample(1, axes=left), self.tcp).kind, "idle")

    def test_j1_from_logged_posture_reaches_workspace_edge_and_can_back_out(self):
        q = np.array([93.50,19.34,86.96,343.05,270.29,248.23])
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = self.config
        self.config.workspace_min = np.array([140.5, -427.7, 325.])
        self.config.workspace_max = np.array([170.5, -397.7, 350.])
        model = backend.kinematics = Nova2Kinematics(np.zeros(6), LIMITS)
        def frame(joints):
            xyz, rot = model.forward(joints)
            return {"QActual": joints, "ToolVectorActual": np.r_[xyz, matrix_rpy(rot, np.zeros(3))]}
        state = frame(q)
        backend.check_ready = Mock(return_value=state)
        backend.last_joint = q.copy()
        backend.live = True
        backend.robot = Mock()
        def apply(*joints, t):
            target = np.asarray(joints)
            np.testing.assert_array_equal(target[1:], q[1:])
            self.assertLessEqual(abs(target[0] - state["QActual"][0]), 3*t + 1e-10)
            state.update(frame(target))
            self.config.check_workspace(state["ToolVectorActual"][:3])
        backend.robot.ServoJ.side_effect = apply
        with self.assertRaisesRegex(BaseJogLimit, "TCP 工作区边界"):
            for _ in range(100):
                backend.servo(backend.base_target(3.), lambda: True)
        self.assertGreater(backend.robot.ServoJ.call_count, 1)
        last = state["QActual"][0]
        backend.servo(backend.base_target(-3.), lambda: True)
        self.assertLess(state["QActual"][0], last)
        backend.live = False
        backend.robot.reset_mock()
        backend.last_joint = None
        backend.servo(backend.base_target(-3.), lambda: True)
        backend.robot.ServoJ.assert_not_called()
        state.update(frame(np.array([359.49, *q[1:]])))
        self.config.workspace_min = self.config.workspace_max = None
        with self.assertRaisesRegex(BaseJogLimit, "关节行程端"):
            backend.base_target(3.)
        self.assertLess(backend.base_target(-3.)[0], 359.49)

    def test_joystick_stops_on_latest_input_before_servo_and_never_replays(self):
        from itertools import product
        self.config.calibration_stream_id = "test"
        self.config.calibration_reference_space = "local-floor"
        for axis, end in product(("base", "lift"), ("center", "other_axis", "opposite", "trigger", "grip", "lost", "stale", "space")):
            with self.subTest(axis=axis, end=end):
                center, right, down = [0.,0.,0.,0.], [0.,0.,1.,0.], [0.,0.,0.,1.]
                direction = right if axis == "base" else down
                def snap(seq, axes=direction, stream="test", **kwargs):
                    return sample(seq, axes=axes, stream=stream, **kwargs)
                finish = {"center": snap(3, center), "opposite": snap(3, [-a for a in direction]),
                          "other_axis": snap(3, down if axis == "base" else right),
                          "trigger": snap(3, trigger=True), "grip": snap(3, a=True),
                          "lost": None, "stale": snap(3, age=1.), "space": snap(3, stream="changed")}[end]
                receiver, backend = Mock(), Mock()
                backend.live, backend.sent_motion = True, False
                backend.check_ready.return_value = {"QActual": np.zeros(6), "ToolVectorActual": self.tcp.return_value}
                backend.get_tcp = self.tcp
                backend.base_target.return_value = np.zeros(6)
                receiver.latest.side_effect = [snap(0, center), snap(1), snap(1), snap(2), finish,
                                               snap(4), KeyboardInterrupt()]
                events = []
                def send(ik, active, *, rotation_only, base_jog=False):
                    self.assertEqual(base_jog, axis == "base")
                    self.assertFalse(rotation_only)
                    if not active():
                        return False
                    events.append("move")
                    backend.sent_motion = True
                    return True
                def stop(reason):
                    events.append("stop")
                    backend.sent_motion = False
                backend.servo.side_effect = send
                backend.stop_and_observe.side_effect = stop
                expected = TrackingSpaceChanged if end == "space" else KeyboardInterrupt
                with patch("nova2_teleop.time.sleep"), patch("builtins.print"), self.assertRaises(expected):
                    run_loop(receiver, TeleopPlanner(self.config, strict=True), backend)
                self.assertEqual(events, ["move", "stop"])
                if axis == "base":
                    backend.solve.assert_not_called()
                else:
                    self.assertEqual(backend.solve.call_count, 2)
                    backend.base_target.assert_not_called()

    def test_rotation_clutch_locks_tcp_through_ninety_degrees_until_trigger_release(self):
        self.config.max_rotation_deg = 120.
        self.config.translation_scale = self.config.rotation_scale = 1.
        self.config.workspace_min = self.tcp.return_value[:3] - 1.
        self.config.workspace_max = self.tcp.return_value[:3] + 1.
        self.update(0)
        self.assertEqual(self.update(1, trigger=True, squeeze=True).kind, "engage")
        goal = self.update(2, x=.12, angle=90, trigger=True).target
        np.testing.assert_allclose(goal[:3], self.tcp.return_value[:3])
        np.testing.assert_allclose(rpy_matrix(goal[3:]), rpy_matrix([0, 0, 90]), atol=1e-8)
        self.assertEqual(self.update(3, angle=121, trigger=True).kind, "reclutch")
        self.assertEqual(self.update(4, angle=90, trigger=True).kind, "idle")
        self.update(5)
        self.update(6, trigger=True)
        self.assertFalse(self.planner.rotation_only)
        edge = self.update(7, x=.012, angle=10, trigger=True, squeeze=True)
        self.assertEqual(edge.kind, "pose")
        self.assertIn("Y", edge.reason)
        np.testing.assert_allclose(edge.target[:3], self.tcp.return_value[:3] + [0., -.5, 0.])
        np.testing.assert_allclose(rpy_matrix(edge.target[3:]), rpy_matrix([0., 0., 10.]), atol=1e-8)
        back = self.update(8, x=.0117, trigger=True)  # 0.3 mm retreat from the clipped target
        self.assertEqual(back.reason, "")
        self.assertAlmostEqual(back.target[1], self.tcp.return_value[1] - .2)

    def test_rotation_only_flag_locks_xyz_with_trigger_alone(self):
        self.planner = TeleopPlanner(self.config, strict=True, rotation_only=True)
        self.update(0)
        self.update(1, trigger=True)
        goal = self.update(2, x=.2, angle=20, trigger=True)
        self.assertTrue(self.planner.rotation_only)
        np.testing.assert_allclose(goal.target[:3], self.tcp.return_value[:3])
        self.assertAlmostEqual(rotation_angle(rpy_matrix(goal.target[3:])), 20.)

    def test_logged_joint_limit_permits_retreat_on_same_branch(self):
        q = np.array([86.088837, 18.363180, 85.080429, 359.809265, 306.943878, 97.819931])
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = self.config
        model = backend.kinematics = Nova2Kinematics(np.zeros(6), LIMITS)
        def pose(joints):
            xyz, rotation = model.forward(joints)
            return np.r_[xyz, matrix_rpy(rotation, np.zeros(3))]
        backend.check_ready = Mock(return_value={"QActual": q, "ToolVectorActual": pose(q)})
        logged_goal = np.array([142.388572,-418.435202,341.168444,145.329881,-18.265046,79.250436])
        with self.assertRaisesRegex(LocalIKBlocked, "J4.*0.19°"):
            backend.solve(logged_goal)
        retreat = backend.solve(pose(q - [0, 0, 0, 1, 0, 0]))
        self.assertLess(retreat[3], q[3] - .5)
        self.assertLessEqual(max(abs(retreat-q)), 10.)

    def test_trial_log_uses_feedback_and_records_no_preview_command(self):
        from nova2_diagnostics import Diagnostics
        from nova2_feedback_v4 import FEEDBACK_DTYPE
        config = load_config(DEFAULT_CONFIG)
        self.assertTrue(config.adaptive_tracking)
        self.assertEqual(config.adaptive_max_joint_speed_deg_s, 20.)
        self.assertEqual((config.translation_scale, config.rotation_scale, config.rotation_only_scale),
                         (1., 1., 1.))
        path = Path(self.temp.name) / "trial.jsonl"
        frame = np.zeros(1, dtype=FEEDBACK_DTYPE)[0]
        backend = Mock(live=False)
        backend.check_ready.return_value = frame
        backend.get_tcp = self.tcp
        backend.solve.return_value = np.zeros(6)
        backend.local_ik_step_mm = .25
        backend.local_ik_backtracks = 0
        receiver = Mock()
        receiver.latest.side_effect = [sample(0), sample(1, trigger=True),
                                       sample(2, x=.01, trigger=True), KeyboardInterrupt()]
        log = Diagnostics(path)
        try:
            with patch("nova2_teleop.time.sleep"), patch("builtins.print"), self.assertRaises(KeyboardInterrupt):
                run_loop(receiver, self.planner, backend, log)
        finally:
            log.close()
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        self.assertEqual(rows[-2]["action"], "pose")
        self.assertEqual(rows[-2]["actual_joint_deg"], [0.] * 6)
        self.assertIsNone(rows[-2]["sent_joint_deg"])
        self.assertEqual(rows[-2]["local_ik_step_mm"], .25)
        self.assertEqual(rows[-1]["dropped"], 0)
        self.assertIn("summary", rows[-1])

    def test_blocked_direction_requires_release_and_new_anchor(self):
        receiver, backend = Mock(), Mock()
        self.config.calibration_stream_id = "tracked"
        self.config.calibration_reference_space = "local-floor"
        backend.live, backend.sent_motion = True, False
        backend.get_tcp = self.tcp
        backend.check_ready.return_value = {"ToolVectorActual": self.tcp.return_value}
        xs = [0, 0, 0, .02, .02, .0201, -.01, -.01, -.01, -.04]
        receiver.latest.side_effect = [sample(i, x=x, trigger=i not in (0, 7), stream="tracked") for i,x in enumerate(xs)] + [KeyboardInterrupt()]
        backend.solve.side_effect = [np.zeros(6), LocalIKBlocked("J4"), np.ones(6)]
        events = []
        def send(*args, **kwargs):
            events.append("servo")
            backend.sent_motion = True
            return True
        def stop(reason):
            events.append("stop")
            backend.sent_motion = False
        backend.servo.side_effect, backend.stop_and_observe.side_effect = send, stop
        with patch("nova2_teleop.time.sleep"), patch("builtins.print"), self.assertRaises(KeyboardInterrupt):
            run_loop(receiver, self.planner, backend)
        self.assertEqual(events, ["servo", "stop", "servo", "stop"])
        self.assertEqual(backend.solve.call_count, 3)
        self.assertEqual(self.tcp.call_count, 2)  # idle start and confirmed-stop recovery
        # The new displacement starts at the fresh engagement at x=-.01.
        self.assertAlmostEqual(backend.solve.call_args.args[0][1], self.tcp.return_value[1] + 7.5)

    def test_gripper_completion_or_missing_calibration_allows_arm_following(self):
        self.config.calibration_stream_id = "tracked"
        self.config.calibration_reference_space = "local-floor"
        for error in (None, GripperCalibrationError("缺少夹爪行程标定文件")):
            with self.subTest(error=error):
                receiver = Mock()
                receiver.latest.side_effect = [
                    sample(0, stream="tracked"),
                    sample(1, b=True, stream="tracked"),
                    sample(2, b=True, stream="tracked"),
                    sample(3, stream="tracked"),
                    sample(4, trigger=True, stream="tracked"),
                    sample(5, x=.01, trigger=True, stream="tracked"),
                    KeyboardInterrupt(),
                ]
                backend = Mock(live=True, sent_motion=False, get_tcp=self.tcp)
                backend.check_ready.return_value = {"ToolVectorActual": self.tcp.return_value}
                backend.solve.return_value = np.zeros(6)
                backend.servo.return_value = True
                gripper = Mock()
                gripper.move_while_held.return_value = "夹爪已到工作张开端。"
                gripper.move_while_held.side_effect = error
                with (patch("core.control_loop.tool_session", return_value=nullcontext(gripper)),
                      patch("nova2_teleop.time.sleep"), patch("builtins.print") as log,
                      self.assertRaises(KeyboardInterrupt)):
                    run_loop(receiver, TeleopPlanner(self.config, strict=True), backend)
                gripper.move_while_held.assert_called_once()
                backend.servo.assert_called_once()
                expected = str(error) if error else "夹爪已到工作张开端"
                self.assertTrue(any(expected in call.args[0] for call in log.call_args_list))

    def test_logged_j4_limit_retreat_after_release_and_new_anchor(self):
        cfg = load_config(DEFAULT_CONFIG, live=True)
        cfg.pose_filter = cfg.adaptive_tracking = False
        cfg.tracking_controller = "current"
        cfg.translation_scale = 10.  # Reproduce the historical J4-limit recording.
        planner = TeleopPlanner(cfg, strict=True)
        backend = NovaBackend.__new__(NovaBackend)
        backend.config, backend.live = cfg, True
        model = backend.kinematics = Nova2Kinematics(np.zeros(6), LIMITS)
        joints = [77.333493,31.701282,63.145039,359.510559,273.684494,121.017962]
        frame = {}
        def measure(*joints, t=0):
            xyz, rot = model.forward(joints)
            frame.update(QActual=np.array(joints), ToolVectorActual=np.r_[xyz, matrix_rpy(rot, np.zeros(3))])
        measure(*joints)
        start = frame["ToolVectorActual"].copy()
        backend.check_ready = Mock(return_value=frame)
        def capture():
            backend.last_joint = frame["QActual"].copy()
            backend.last_wrist_error = None
            return frame["ToolVectorActual"].copy()
        backend.get_tcp = Mock(side_effect=capture)
        backend.robot = Mock()
        backend.robot.ServoJ.side_effect = measure
        backend.sent_motion = False
        backend.stop_and_observe = Mock()
        def hand(seq, height, pressure, pressed):
            snap = sample(seq, trigger=pressed, stream=cfg.calibration_stream_id)
            right = snap["frame"]["hands"]["right"]
            right["pose"]["position"][1] = height
            right["buttons"][0]["value"] = pressure
            return snap
        samples = [hand(0, 1., 0., False), hand(1, 1., 1., True),
                   hand(2, 1.04, 1., True), hand(3, 1.04, 1., True), hand(4, 1.04, 1., True)]
        samples += [hand(5, 1.037, .45, True), hand(6, 1.037, 0., False),
                    hand(7, 1.037, 1., True)]
        for seq in range(8, 78):
            samples += [hand(seq, 1.034, .45, True)] * 2
        samples += [hand(78, 1.034, .45, False)]
        frames = iter(samples)
        def receive():
            snap = next(frames, None)
            if snap is None:
                raise KeyboardInterrupt
            snap["received_monotonic"] = time.monotonic()
            return snap
        receiver = Mock()
        receiver.latest.side_effect = receive
        def stop(reason):
            backend.sent_motion = False
        backend.stop_and_observe.side_effect = stop
        with patch("nova2_teleop.time.sleep"), patch("builtins.print"), self.assertRaises(KeyboardInterrupt):
            run_loop(receiver, planner, backend)
        self.assertEqual(backend.get_tcp.call_count, 2)
        self.assertEqual(backend.robot.ServoJ.call_count, 70)
        self.assertLess(frame["QActual"][3], joints[3] - 1.)
        np.testing.assert_allclose(frame["ToolVectorActual"][:3], start[:3] - [0,0,30], atol=.05)
        self.assertIn("pressed=False", backend.stop_and_observe.call_args.args[0])

    def test_space_reset_closes_robot_before_realigning_and_stop_failure_exits(self):
        for confirm in (True, False):
            with self.subTest(confirm=confirm):
                events = []
                self.config.calibration_stream_id = "first"
                def align(config, receiver, notify):
                    events.append(("align", config.calibration_stream_id))
                    return self.config
                def connect(ip, stack, config, live):
                    events.append("connect")
                    stack.callback(events.append, "close")
                    return Mock()
                first_error = TrackingSpaceChanged("reset") if confirm else ValueError("stop unconfirmed")
                with (patch("nova2_teleop_calibrate.prepare_live_tracking", side_effect=align),
                      patch("nova2_teleop.NovaBackend", side_effect=connect),
                      patch("nova2_teleop.run_loop", side_effect=[first_error, KeyboardInterrupt()]),
                      patch("builtins.print"), self.assertRaises(KeyboardInterrupt if confirm else ValueError)):
                    run_live_session("offline", Mock(), self.config, Mock(), rotation_only=True)
                expected = [("align", "first"), "connect", "close"]
                if confirm:
                    expected.extend([("align", None), "connect", "close"])
                self.assertEqual(events, expected)

    def test_rpy_roundtrip_at_both_pitch_poles(self):
        for pitch in (90., -90., 89.99999, -90.00001):
            matrix = rpy_matrix([144., pitch, -117.])
            angles = matrix_rpy(matrix, np.array([140., pitch+1., -115.]))
            np.testing.assert_allclose(rpy_matrix(angles), matrix, atol=1e-9)

    def test_xyz_and_scaled_rotation_from_reported_robot_posture(self):
        q = [83.106544, 17.146088, 100.648140, 349.244019, 349.173340, 66.640648]
        model = Nova2Kinematics(np.zeros(6), LIMITS)
        p, r = model.forward(q)
        self.tcp.return_value = np.r_[p, matrix_rpy(r, [100., 6., 87.])]
        self.config.rotation_scale = .4
        self.update(0)
        self.update(1, trigger=True)
        # In this fixture Quest right/up/forward map to base -Y/+Z/+X.
        directions = [([0, 0, -.02], [5, 0, 0]), ([.02, 0, 0], [0, -5, 0]),
                      ([0, .02, 0], [0, 0, 5])]
        for axis, (hand_delta, tcp_delta) in enumerate(directions):
            for index, sign in enumerate((-1, 1)):
                state = sample(2 + 2*axis + index, trigger=True)
                pose = state["frame"]["hands"]["right"]["pose"]
                pose["position"] = (np.array(pose["position"]) + sign*np.array(hand_delta)).tolist()
                goal = self.planner.update(state, self.tcp).target
                np.testing.assert_allclose(goal[:3], p + sign*np.array(tcp_delta), atol=1e-8)
                achieved, orientation = model.forward(model.inverse(goal, q))
                self.assertLess(np.linalg.norm(achieved-goal[:3]), .02)
                self.assertLess(rotation_angle(orientation @ r.T), .02)
        goal = self.update(8, angle=10, trigger=True).target
        np.testing.assert_allclose(rpy_matrix(goal[3:]), rpy_matrix([0, 0, 4]) @ r, atol=1e-8)
        self.assertEqual(self.update(9, angle=31, trigger=True).kind, "reclutch")
        self.assertEqual(self.update(10, trigger=True).kind, "idle")

    def test_stale_tracking_and_restart(self):
        self.update(0)
        self.update(1, trigger=True)
        self.assertEqual(self.update(2, trigger=True, age=1).kind, "lost")
        self.assertEqual(self.update(3, trigger=True).kind, "idle")
        self.update(4)
        self.update(5, trigger=True)
        self.assertEqual(self.update(0, stream=2, trigger=True).kind, "lost")
        self.assertEqual(self.update(1, stream=2, trigger=True).kind, "idle")

    def test_emulated_and_old_frames_rejected_for_live(self):
        state = sample(0)
        hand = state["frame"]["hands"]["right"]
        hand["emulated_position"] = True
        self.assertIsNone(fresh_hand(state, True))
        del hand["emulated_position"]
        self.assertIsNone(fresh_hand(state, True))
        self.assertIsNotNone(fresh_hand(state, False))
        state["frame"]["hands"]["right"] = None
        self.assertIsNone(fresh_hand(state, False))

    def test_large_delta_and_rotation_round_trip(self):
        self.update(0)
        self.update(1, trigger=True)
        self.assertEqual(self.update(2, x=1, trigger=True).kind, "reclutch")
        for angles in ([10, 20, 30], [170, -20, -170], [35, 100, -45]):
            result = matrix_rpy(rpy_matrix(angles), np.array(angles))
            np.testing.assert_allclose(rpy_matrix(result), rpy_matrix(angles), atol=1e-8)

    def test_amplified_tracking_saturates_and_preserves_wrist_only_mode(self):
        data = json.loads(self.config_path.read_text())
        data.update(translation_scale=1.5, rotation_scale=1.25, rotation_only_scale=1.,
                    max_joint_speed_deg_s=6., max_rotation_deg=120.)
        self.config_path.write_text(json.dumps(data))
        self.planner = TeleopPlanner(load_config(self.config_path), strict=True)
        self.update(0, axes=[0,0,0,0])
        self.assertEqual(self.update(1, axes=[0,0,-1,0]).j1_speed, 6.)
        self.update(2, axes=[0,0,0,0])
        self.update(3)
        self.update(4, trigger=True)
        small = self.update(5, x=.004, angle=20, trigger=True)
        np.testing.assert_allclose(small.target, [300., 14., 200., 0., 0., 25.], atol=1e-8)
        capped = self.update(6, x=.070, angle=110, trigger=True)
        np.testing.assert_allclose(capped.target, [300., -60., 200., 0., 0., 120.], atol=1e-8)
        held = self.update(7, x=.081, trigger=True)
        self.assertEqual(held.kind, "pose")
        self.assertIn("单次平移上限", held.reason)
        self.assertEqual(self.update(8, x=.19, trigger=True).kind, "reclutch")
        self.update(9)
        self.update(10, trigger=True, squeeze=True)
        wrist = self.update(11, x=.004, angle=20, trigger=True)
        np.testing.assert_allclose(wrist.target, [300., 20., 200., 0., 0., 20.], atol=1e-8)

    def test_legacy_rotation_gain_applies_to_wrist_only(self):
        data = json.loads(self.config_path.read_text())
        data["rotation_scale"] = .4
        self.config_path.write_text(json.dumps(data))
        self.planner = TeleopPlanner(load_config(self.config_path), strict=True, rotation_only=True)
        self.update(0)
        self.update(1, trigger=True)
        self.assertAlmostEqual(self.update(2, angle=20, trigger=True).target[5], 8.)

    def test_cylindrical_live_path_through_old_box_and_back_to_cartesian(self):
        from contextlib import ExitStack
        cfg = load_config(DEFAULT_CONFIG, live=True)
        model = Nova2Kinematics(np.zeros(6), LIMITS)
        start = np.array([94.573, 20.244791, 82.410214, 351.433212, 269.202397, 210.235364])
        frame = dict(RobotMode=5, EnableStatus=1, SafetyState=0x7f, ToolValue=np.zeros(6),
                     User=0, Tool=0, ErrorStatus=0, DragStatus=0, JogStatusCR=0,
                     CollisionState=0, RunningStatus=0, RunQueuedCmd=0)
        def measure(*joint, t=0):
            q = np.array(joint)
            xyz, rot = model.forward(q)
            rpy = matrix_rpy(rot, np.zeros(3))
            cx,cy,cz = np.cos(np.deg2rad(rpy)/2)
            sx,sy,sz = np.sin(np.deg2rad(rpy)/2)
            frame.update(QActual=q, ToolVectorActual=np.r_[xyz,rpy], ActualQuaternion=np.array(
                [cx*cy*cz+sx*sy*sz, sx*cy*cz-cx*sy*sz, cx*sy*cz+sx*cy*sz, cx*cy*sz-sx*sy*cz]))
        measure(*start)
        with ExitStack() as stack:
            feedback = stack.enter_context(patch("robot.backend.RobotFeedback"))
            feedback.return_value.__enter__.return_value.latest.return_value = frame
            dashboard = stack.enter_context(patch("robot.backend.TeleopDashboard"))
            dashboard.return_value.ServoJ.side_effect = measure
            backend = NovaBackend("offline", stack, cfg, live=True)
            initial_tcp = backend.get_tcp()
            planner = TeleopPlanner(cfg)
            def jog(seq, y):
                return planner.update(sample(seq, axes=[0,0,0,y], stream=cfg.calibration_stream_id),
                                      backend.get_tcp, feedback=frame)
            jog(0, 0)
            for i in range(1, 151):
                action = jog(i, 1)
                self.assertEqual(action.kind, "lift")
                backend.servo(backend.solve(action.target), lambda: True)
                measured = frame["ToolVectorActual"]
                np.testing.assert_allclose(measured[:2], initial_tcp[:2], atol=.1)
                self.assertLess(rotation_angle(rpy_matrix(measured[3:]) @ rpy_matrix(initial_tcp[3:]).T), .1)
            self.assertLess(measured[2], initial_tcp[2] - 60.)
            self.assertEqual(jog(151, 0).kind, "release")
            jog(152, 0)
            for i in range(153, 303):
                action = jog(i, -1)
                backend.servo(backend.solve(action.target), lambda: True)
            np.testing.assert_allclose(frame["ToolVectorActual"][:3], initial_tcp[:3], atol=.15)
            measure(*start)
            backend.get_tcp()
            self.assertEqual((cfg.j1_jog_speed_deg_s, cfg.rotation_only_joint_speed_deg_s, cfg.max_joint_speed_deg_s), (8., 8., 6.))
            for _ in range(375):
                backend.servo(backend.base_target(-8.), lambda: True, base_jog=True)
            np.testing.assert_allclose(frame["QActual"], start - [90.,0,0,0,0,0], atol=1e-8)
            tcp = backend.get_tcp()  # re-clutch 90 degrees away from the old box
            self.assertLess(tcp[0], 0)
            goal = tcp + [0,0,1,0,0,0]
            for _ in range(30):
                backend.servo(backend.solve(goal), lambda: True)
            np.testing.assert_allclose(frame["ToolVectorActual"][:3], goal[:3], atol=.03)
            with self.assertRaisesRegex(HandTargetRejected, "Z="):
                outside = tcp.copy()
                outside[2] = cfg.workspace_max[-1] + 1
                backend.solve(outside)
            self.assertTrue(backend.servo(backend.base_target(6.), lambda: True))
            measure(359.49, *start[1:])
            backend.get_tcp()
            with self.assertRaisesRegex(BaseJogLimit, "关节行程端"):
                backend.base_target(6.)
            self.assertLess(backend.base_target(-6.)[0], 359.49)

    def test_rz_projection_respects_radius_height_and_clutch_distance(self):
        cfg = load_config(DEFAULT_CONFIG)
        r, z = cfg.workspace_min
        anchor = np.array([r + 1., 0., z + 2.])
        length = cfg.max_translation_mm
        for offset in ([-length*.6, length*.8, 0.], [0.,0.,-length], [-length,0.,0.]):
            xyz, axes = cfg.clip_hand_xyz(anchor + offset, anchor)
            self.assertTrue(axes)
            cfg.check_workspace(xyz)
            self.assertLessEqual(np.linalg.norm(xyz - anchor), length + 1e-8)
            midpoint = cfg.intermediate_xyz(anchor, xyz, .5)
            cfg.check_workspace(midpoint)

    def test_smooth_90mm_hand_travel_and_continuous_low_wrist_gain(self):
        cfg = load_config(DEFAULT_CONFIG, live=True)
        # Replay the original 2:1 motion profile independently of the live settings.
        cfg.translation_scale, cfg.rotation_only_scale = 2., .5
        cfg.pose_filter = cfg.adaptive_tracking = False
        tcp = np.array([440.,0,338.,0,0,0])
        for fixed in (False, True):
            planner = TeleopPlanner(cfg, strict=True, rotation_only=fixed)
            planner.update(sample(0, stream=cfg.calibration_stream_id), lambda: tcp)
            planner.update(sample(1, trigger=True, stream=cfg.calibration_stream_id), lambda: tcp)
            for i in range(1, 26):
                snap = sample(i+1, angle=i*5., trigger=True, stream=cfg.calibration_stream_id)
                snap["frame"]["hands"]["right"]["pose"]["position"][0] = i*.00362
                action = planner.update(snap, lambda: tcp)
                self.assertEqual(action.kind, "pose")
                expected = cfg.basis @ rpy_matrix([0,i * (2.5 if fixed else 5.),0]) @ cfg.basis.T
                np.testing.assert_allclose(rpy_matrix(action.target[3:]), expected, atol=1e-8)
                if fixed:
                    np.testing.assert_array_equal(action.target[:3], tcp[:3])
                elif i == 1:
                    self.assertAlmostEqual(np.linalg.norm(action.target[:3]-tcp[:3]), 3.62*2)
                else:
                    self.assertLessEqual(np.linalg.norm(action.target[:3]-tcp[:3]), cfg.max_translation_mm + 1e-6)
        # The IK error must keep its sign when the target leads by over 180°.
        for sign in (1., -1.):
            previous = None
            for angle in (0,40,140,179,180,181,220,250,220,180,150,10,0):
                previous = wrist_error_vector(rpy_matrix([0.,0.,angle*sign]), previous)
                self.assertAlmostEqual(math.degrees(previous[2]), angle*sign, places=6)
            for angle in (60,120,180,240,300,359):
                previous = wrist_error_vector(rpy_matrix([0.,0.,angle*sign]), previous)
            with self.assertRaises(HandTargetRejected):
                wrist_error_vector(np.eye(3), previous)
            with self.assertRaises(HandTargetRejected):
                wrist_error_vector(rpy_matrix([1.,0.,0.]), previous)

    def test_long_vertical_hand_travel_keeps_single_frame_jump_guard(self):
        cfg = load_config(DEFAULT_CONFIG, live=True)
        # Replay the original 2:1 motion profile independently of the live settings.
        cfg.translation_scale, cfg.rotation_only_scale = 2., .5
        cfg.pose_filter = cfg.adaptive_tracking = False
        planner = TeleopPlanner(cfg, strict=True)
        tcp = np.array([142., -422., 340., 0., 0., 0.])
        def move(seq, hand_y):
            snapshot = sample(seq, trigger=seq > 0, stream=cfg.calibration_stream_id)
            snapshot["frame"]["hands"]["right"]["pose"]["position"][1] = hand_y
            return planner.update(snapshot, lambda: tcp)
        move(0, 1.)
        move(1, 1.)
        for seq, y, expected in ((2, .955, 250.), (3, .91, 160.), (4, .85, 160.), (5, .86, 180.)):
            goal = move(seq, y)
            self.assertEqual(goal.kind, "pose")
            np.testing.assert_allclose(goal.target, [142.,-422.,expected,0.,0.,0.], atol=1e-8)
        self.assertEqual(move(6, 1.02).kind, "reclutch")

    def test_default_live_blocked_and_preview_write_blocked(self):
        with self.assertRaises(ValueError):
            load_config(self.config_path, live=True)
        backend = NovaBackend.__new__(NovaBackend)
        backend.live = False
        backend.robot = Mock()
        for command in ("EnableRobot()", "ServoJ(0)", "SetHoldRegs(0)", "Pause()"):
            with self.assertRaises(ValueError):
                backend.command(29999, command)
        backend.robot.command.assert_not_called()

    def test_servo_limit_and_final_input_check(self):
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = self.config
        backend.live = True
        backend.tool = 0
        backend.sent_motion = False
        backend.last_joint = np.zeros(6)
        backend.check_ready = Mock(return_value={"QActual": np.zeros(6)})
        backend.robot = Mock()
        backend.kinematics = Mock()
        backend.kinematics.forward.return_value = (np.zeros(3), np.eye(3))
        self.assertFalse(backend.servo(np.ones(6), lambda: False))
        self.assertFalse(backend.sent_motion)
        backend.robot.ServoJ.assert_not_called()
        self.assertTrue(backend.servo(np.ones(6), lambda: True))
        expected_step = self.config.max_joint_speed_deg_s * .03
        np.testing.assert_allclose(backend.last_joint, np.full(6, expected_step))
        self.assertTrue(backend.sent_motion)
        backend.robot.ServoJ.assert_called_once_with(*backend.last_joint, t=.03)

    def test_adaptive_filter_distinguishes_stationary_translation_and_wrist(self):
        from nova2_teleop import HandPoseFilter
        f = HandPoseFilter(np.zeros(3), np.eye(3), 0, adaptive=True)
        for i in range(1, 12):
            dx, dr = f.update(np.zeros(3), rpy_matrix([0., i * 4., 0.]), 30*i)
            np.testing.assert_array_equal(dx, np.zeros(3))
        self.assertEqual(f.activity[0], 0.)
        self.assertGreater(f.activity[1], .9)

    def test_adaptive_servo_accelerates_and_discards_old_direction(self):
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = self.config
        backend.config.max_joint_speed_deg_s = 6.
        backend.live = True
        backend.last_joint = np.zeros(6)
        backend.config.adaptive_max_joint_speed_deg_s = 20.
        backend.previous_step = np.zeros(6)
        backend.robot = Mock()
        backend.kinematics = Mock()
        backend.kinematics.forward.return_value = (np.zeros(3), np.eye(3))
        backend.check_ready = lambda: {"QActual": backend.last_joint.copy()}
        for _ in range(6):
            previous_step = backend.previous_step.copy()
            backend.servo(np.full(6, 5.), lambda: True, hand_activity=1.)
            self.assertTrue(np.all(np.abs(backend.previous_step - previous_step) <= .108000001))
        self.assertTrue(np.all(backend.previous_step > .36))
        self.assertTrue(np.all(backend.previous_step <= .60))
        backend.servo(-np.ones(6), lambda: True, hand_activity=1.)
        self.assertTrue(np.all(backend.previous_step <= 0.))
        backend.check_ready = lambda: {"QActual": backend.last_joint - .92}
        backend.servo(np.full(6, 10.), lambda: True, hand_activity=1.)
        self.assertEqual(backend.last_speed_limit, 6.)
        self.assertTrue(np.all(backend.previous_step <= .080000001))
        before = backend.last_joint.copy()
        self.assertFalse(backend.servo(-np.ones(6), lambda: False, hand_activity=1.))
        np.testing.assert_array_equal(before, backend.last_joint)

    def test_velocity_following_catches_up_and_brakes_near_target(self):
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = self.config
        backend.last_joint = backend.last_wrist_error = None
        actual = np.zeros(6)
        tcp = np.array([300., 0., 250., 0., 0., 0.])
        backend.check_ready = lambda: {"QActual": actual, "ToolVectorActual": tcp}
        backend.verify_model = Mock()
        backend.kinematics = Mock()
        backend.kinematics.inverse.return_value = np.ones(6)
        target = tcp + [60., 0., 0., 0., 0., 20.]
        backend.solve(target)
        self.assertAlmostEqual(backend.local_ik_step_mm, 2.)
        backend.solve(target, hand_velocity=np.zeros(3))
        self.assertAlmostEqual(backend.local_ik_step_mm, 9.)
        target = tcp + [5., 0., 0., 0., 0., 20.]
        backend.solve(target, hand_velocity=np.zeros(3))
        self.assertAlmostEqual(backend.local_ik_step_mm, 1.125)
        backend.solve(target, hand_velocity=np.array([30., 0., 0.]))
        self.assertGreater(backend.local_ik_step_mm, 1.125)
        wrist_target = tcp + [0., 0., 0., 0., 0., 20.]
        backend.solve(wrist_target, rotation_only=True, hand_velocity=np.array([30., 0., 0.]))
        self.assertEqual(backend.local_ik_step_mm, 0.)

    def test_legacy_servo_jerk_ramp_and_speed_ceiling(self):
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = self.config
        backend.config.velocity_following = True
        backend.config.adaptive_max_joint_speed_deg_s = 20.
        backend.live = True
        backend.last_joint = np.zeros(6)
        backend.previous_step = backend.previous_acceleration = np.zeros(6)
        backend.robot = Mock()
        backend.kinematics = Mock()
        backend.kinematics.forward.return_value = (np.zeros(3), np.eye(3))
        backend.check_ready = lambda: {"QActual": backend.last_joint.copy()}
        for _ in range(6):
            previous = backend.previous_acceleration.copy()
            backend.servo(np.full(6, 10.), lambda: True, hand_activity=1.)
            self.assertLessEqual(np.max(np.abs(backend.previous_acceleration - previous)), 36.000001)
        self.assertEqual(backend.last_speed_limit, 20.)
        backend.servo(-np.ones(6), lambda: True, hand_activity=1.)
        self.assertEqual(backend.last_speed_limit, 20.)
        self.assertTrue(np.all(backend.previous_step <= 0.))
        self.assertIn("reversal_or_target_bound", backend.last_motion_limits)

    def test_v4_shared_dashboard_and_stop(self):
        sock = Mock()
        sock.recv.side_effect = [b"0,{5},RobotMode();", b"0,{0},ModbusCreate(127.0.0.1,60000,1,1);",
                                b"0,{1,1,260},GetHoldRegs(0,512,3,U16);", b"0,{},Stop();"]
        connect = Mock(return_value=sock)
        dash = TeleopDashboard("robot", connect=connect)
        self.addCleanup(dash.close)
        dash.require_idle()
        backend = NovaBackend.__new__(NovaBackend)
        backend.robot, backend.live, backend.sent_motion = dash, True, True
        self.assertEqual(backend.command(29999, "ModbusCreate(127.0.0.1,60000,1,1)"), "0")
        self.assertEqual(backend.command(29999, "GetHoldRegs(0,512,3,U16)"), "1,1,260")
        with self.assertRaises(ValueError):
            backend.command(30003, "Stop()")
        with self.assertRaises(ValueError):
            dash.EnableRobot()
        backend.feedback = Mock()
        backend.feedback.latest.side_effect = [
            {"TimeStamp": stamp, "RobotMode": 5, "RunningStatus": 0, "RunQueuedCmd": 0,
             "QDActual": np.zeros(6)} for stamp in (1000, 1000, 1100, 1200)]
        with patch("nova2_teleop.time.sleep"):
            backend.stop_and_observe("右手扳机释放")
            backend.stop_and_observe("退出")
        connect.assert_called_once_with(("robot", 29999), timeout=1.5)
        self.assertEqual(sock.sendall.call_count, 4)
        self.assertEqual(backend.feedback.latest.call_count, 4)

    def test_new_quest_session_supports_preview_without_using_old_basis(self):
        self.config.calibration_stream_id = "previous"
        self.config.calibration_reference_space = "local-floor"
        self.config.basis = np.eye(3)
        preview = TeleopPlanner(self.config)
        preview.update(sample(1), self.tcp)
        self.assertEqual(preview.update(sample(2, trigger=True), self.tcp).kind, "engage")
        target = preview.update(sample(3, x=.04, trigger=True), self.tcp).target
        np.testing.assert_allclose(target[:3], [300, 10, 200], atol=1e-8)
        self.assertEqual(self.update(1).kind, "lost")

    def test_delayed_stop_ack_is_accepted_but_servo_timeout_closes_the_session(self):
        # The same simulated 800 ms reply latency used to time out both commands.
        for command in ("Stop()", "ServoJ(1,2,3,4,5,6)"):
            with self.subTest(command=command):
                sock = Mock()
                def recv(_count):
                    if sock.settimeout.call_args.args[0] < .8:
                        raise TimeoutError("timed out")
                    return f"0,{{}},{command};".encode()
                sock.recv.side_effect = recv
                dash = TeleopDashboard("unused", connect=Mock(return_value=sock))
                if command == "Stop()":
                    self.assertEqual(dash.Stop(), "0,{},Stop();")
                else:
                    with self.assertRaisesRegex(TimeoutError, r"ServoJ\(\) 等待应答超时"):
                        dash.sendRecvMsg(command)
                    self.assertFalse(dash.connected)
                sock.sendall.assert_called_once_with(command.encode())
                dash.close()

    def test_lost_stop_ack_reports_feedback_and_latches_exit(self):
        for moving in (False, True):
            with self.subTest(moving=moving):
                backend = NovaBackend.__new__(NovaBackend)
                backend.robot, backend.feedback = Mock(), Mock()
                backend.live = backend.sent_motion = True
                backend.robot.Stop.side_effect = TimeoutError("timed out")
                now = [0.]
                def advance(seconds):
                    now[0] += seconds
                def feedback():
                    return {"TimeStamp": int(1000*now[0]), "RobotMode": 7 if moving else 5,
                            "RunQueuedCmd": 0, "RunningStatus": int(moving),
                            "QDActual": np.full(6, float(moving))}
                backend.feedback.latest.side_effect = feedback
                detail = "30004 未确认停稳" if moving else "30004 已观察到连续停稳"
                with (patch("nova2_teleop.time.monotonic", side_effect=lambda: now[0]),
                      patch("nova2_teleop.time.sleep", side_effect=advance), patch("builtins.print"),
                      self.assertRaisesRegex(ValueError, f"右手扳机释放.*Stop.*timed out.*{detail}")):
                    backend.stop_and_observe("右手扳机释放")
                backend.stop_and_observe("退出")
                backend.robot.Stop.assert_called_once()
                backend.robot.ServoJ.assert_not_called()

    def test_tracking_gap_requires_neutral_before_a_new_live_command(self):
        self.config.calibration_stream_id = "tracked"
        self.config.calibration_reference_space = "local-floor"
        for during_solve in (False, True):
            with self.subTest(during_solve=during_solve):
                receiver, backend = Mock(), Mock()
                backend.live, backend.sent_motion = True, False
                backend.get_tcp = self.tcp
                backend.check_ready.return_value = {"ToolVectorActual": self.tcp.return_value}
                backend.solve.return_value = np.zeros(6)
                def frame(seq, pressed):
                    return sample(seq, trigger=pressed, stream="tracked")
                frames = [frame(0, False), frame(1, True), frame(2, True), frame(2, True)]
                if during_solve:
                    frames.append(frame(3, True))
                receiver.latest.side_effect = frames + [
                    None, frame(4, True), frame(5, True), frame(6, False),
                    frame(7, True), frame(8, True), frame(8, True), KeyboardInterrupt()]
                events = []
                def servo(_ik, active, *, rotation_only):
                    if not active():
                        return False
                    events.append("servo")
                    backend.sent_motion = True
                    return True
                def stop(reason):
                    events.append("stop")
                    backend.sent_motion = False
                backend.servo.side_effect = servo
                backend.stop_and_observe.side_effect = stop
                with patch("nova2_teleop.time.sleep"), patch("builtins.print"), self.assertRaises(KeyboardInterrupt):
                    run_loop(receiver, TeleopPlanner(self.config, strict=True), backend)
                self.assertEqual(events, ["servo", "stop", "servo", "stop"])
                self.assertEqual(backend.get_tcp.call_count, 2)
                backend.get_tcp.reset_mock()

    def test_original_error_survives_stop_timeout_and_feedback_failure(self):
        receiver = Mock()
        receiver.latest.side_effect = ConnectionError("WebXR 接收中断")
        backend = NovaBackend.__new__(NovaBackend)
        backend.live = backend.sent_motion = True
        backend.check_ready = Mock()
        backend.robot, backend.feedback = Mock(), Mock()
        backend.robot.Stop.side_effect = TimeoutError("timed out")
        backend.feedback.latest.side_effect = ConnectionError("反馈中断")
        with (patch("builtins.print"), self.assertRaisesRegex(ValueError,
              "WebXR 接收中断.*29999 Stop.*timed out.*30004 未确认停稳.*反馈中断")):
            run_loop(receiver, self.planner, backend)
        backend.robot.Stop.assert_called_once()
        backend.robot.ServoJ.assert_not_called()

    def test_live_loop_stops_after_trigger_release_or_tracking_loss(self):
        self.config.calibration_stream_id = "tracked"
        self.config.calibration_reference_space = "local-floor"
        for ended in ("release", "disconnect", "reset"):
            with self.subTest(ended=ended):
                planner = TeleopPlanner(self.config, strict=True)
                receiver, backend = Mock(), Mock()
                backend.live, backend.sent_motion = True, False
                backend.get_tcp = self.tcp
                backend.check_ready.return_value = {"ToolVectorActual": self.tcp.return_value}
                held = sample(2, x=.004, trigger=True, stream="tracked")
                end = {"release": sample(3, stream="tracked"), "disconnect": None,
                       "reset": sample(0, trigger=True, stream="new")}[ended]
                receiver.latest.side_effect = [
                    sample(0, stream="tracked"), sample(1, trigger=True, stream="tracked"),
                    held, held, end, KeyboardInterrupt(),
                ]
                def servo(_ik, active, *, rotation_only):
                    self.assertTrue(active())
                    backend.sent_motion = True
                    return True
                backend.servo.side_effect = servo
                stops = []
                def observe(reason):
                    if backend.sent_motion:
                        stops.append(ended)
                        backend.sent_motion = False
                backend.stop_and_observe.side_effect = observe
                backend.solve.return_value = np.zeros(6)
                with (patch("nova2_teleop.time.sleep"), patch("builtins.print"),
                      self.assertRaises(ValueError if ended == "reset" else KeyboardInterrupt)):
                    run_loop(receiver, planner, backend)
                backend.servo.assert_called_once()
                self.assertEqual(stops, [ended])

    def test_qp_rejection_stops_and_requires_a_new_clutch(self):
        self.config.calibration_stream_id = "tracked"
        self.config.calibration_reference_space = "local-floor"
        self.config.tracking_controller = "qp"
        self.config.adaptive_tracking = self.config.pose_filter = True
        planner = TeleopPlanner(self.config, strict=True)
        receiver, backend = Mock(), Mock()
        backend.live, backend.sent_motion = True, False
        backend.get_tcp = self.tcp
        backend.check_ready.return_value = {"ToolVectorActual": self.tcp.return_value}
        held = sample(2, x=.004, trigger=True, stream="tracked")
        receiver.latest.side_effect = [
            sample(0, stream="tracked"), sample(1, trigger=True, stream="tracked"),
            held, held, sample(3, trigger=True, stream="tracked"),
            sample(4, trigger=True, stream="tracked"), sample(5, stream="tracked"),
            sample(6, trigger=True, stream="tracked"), KeyboardInterrupt(),
        ]
        backend.solve_tracking_qp.side_effect = [np.zeros(6), HandTargetRejected("QP 无可行解")]

        def send(goal, still_active, *, deadline):
            self.assertTrue(still_active())
            backend.sent_motion = True
            return True

        def stop(reason):
            self.assertIn("QP 无可行解", reason)
            backend.sent_motion = False

        backend.send_tracking_qp.side_effect = send
        backend.stop_and_observe.side_effect = stop
        with (patch("nova2_teleop.time.sleep"), patch("builtins.print"),
              self.assertRaises(KeyboardInterrupt)):
            run_loop(receiver, planner, backend)
        backend.send_tracking_qp.assert_called_once()
        backend.stop_and_observe.assert_called_once()
        backend.servo.assert_not_called()
        self.assertEqual(self.tcp.call_count, 2)

    def test_live_start_aligns_to_active_session_before_tracking(self):
        self.config.calibration_stream_id = "old"
        self.config.calibration_reference_space = "local-floor"
        receiver = Mock()
        notify = Mock()
        receiver.latest.return_value = sample(1, stream="old")
        with patch("nova2_teleop_calibrate.capture_sweep") as sweep:
            self.assertIs(prepare_live_tracking(self.config, receiver, notify), self.config)
            sweep.assert_not_called()
            receiver.latest.return_value = sample(2, stream="new")
            sweep.return_value = ((np.eye(3), [.25], [1.], .004), ("new", "local-floor"))
            config = prepare_live_tracking(self.config, receiver, notify)
            sweep.assert_called_once_with(receiver, 120, notify)
            self.assertEqual(config.calibration_stream_id, "new")
            self.assertEqual(self.config.calibration_stream_id, "old")
            np.testing.assert_equal(config.basis, np.eye(3))
            planner = TeleopPlanner(config, strict=True)
            self.assertEqual(planner.update(sample(3, trigger=True, stream="new"), self.tcp).kind, "idle")
            self.tcp.assert_not_called()
            sweep.side_effect = TimeoutError("no sweep")
            with self.assertRaises(TimeoutError):
                prepare_live_tracking(self.config, receiver, notify)

    def test_live_wait_explains_hand_tracking_and_only_accepts_the_touch_controller(self):
        self.config.calibration_stream_id = "tracked"
        self.config.calibration_reference_space = "local-floor"
        bare = sample(1, stream="tracked")
        bare["frame"]["hands"]["right"]["profiles"] = ["meta-fixed-hand", "generic-hand-select"]
        receiver = Mock()
        receiver.latest.side_effect = [bare, sample(2, stream="tracked")]
        with patch("builtins.print") as output, patch("nova2_teleop_calibrate.time.sleep"):
            self.assertIs(prepare_live_tracking(self.config, receiver, Mock()), self.config)
        self.assertEqual(receiver.latest.call_count, 2)
        self.assertTrue(any("裸手追踪" in call.args[0] for call in output.call_args_list))

    def test_robot_preview_only_reads_v4_feedback(self):
        from contextlib import ExitStack
        frame = {"RobotMode": 4, "EnableStatus": 0, "SafetyState": 0x7f,
                 "ToolValue": np.zeros(6), "User": 0, "Tool": 0,
                 "QActual": np.array([89.81364, 7.51858, 100.69269, 340.08603, 345.0162, 89.99734]),
                 "ToolVectorActual": np.array([201.30019,-371.64697,411.49896,104.9838,1.70529,89.81433])}
        with ExitStack() as stack:
            feedback = stack.enter_context(patch("robot.backend.RobotFeedback"))
            feedback.return_value.__enter__.return_value.latest.return_value = frame
            dashboard = stack.enter_context(patch("robot.backend.TeleopDashboard"))
            backend = NovaBackend("unused", stack, self.config, live=False)
            q = backend.solve(backend.get_tcp() + [0,0,2,0,0,0])
            self.assertLess(max(abs(q - frame["QActual"])), 2)
            dashboard.assert_not_called()

    def test_stalled_or_reversed_v4_clock_cannot_supply_fresh_feedback(self):
        feedback = RobotFeedback("unused")
        stamps = iter([1000, 1001, 1001, 999])
        observed = []
        def read(_):
            observed.append(feedback.last[0] if feedback.last is not None else None)
            return {"TimeStamp": next(stamps)}
        with (patch("nova2_teleop.socket.create_connection"),
              patch("robot.feedback.receive_frame"),
              patch("robot.feedback.parse_frame", side_effect=read)):
            feedback.receive()
        self.assertEqual(observed[:2], [None, None])
        self.assertIsNotNone(observed[2])
        self.assertEqual(observed[2], observed[3])
        with self.assertRaisesRegex(ConnectionError, "回退"):
            feedback.latest()

    def test_local_kinematics_against_readonly_nova_pose(self):
        # Read-only sample from the Nova 2 on 2026-11-30, User 0 / Tool 0.
        q = [89.81364, 7.51858, 100.69269, 340.08603, 345.0162, 89.99734]
        tcp = np.array([201.30019, -371.64697, 411.49896, 104.9838, 1.70529, 89.81433])
        model = Nova2Kinematics(np.zeros(6), [360,180,156,360,360,360])
        position, rotation = model.forward(q)
        self.assertLess(np.linalg.norm(position-tcp[:3]), .1)
        self.assertLess(rotation_angle(rotation@rpy_matrix(tcp[3:]).T), .02)
        for delta in (np.zeros(6), [2,0,0,0,0,0], [0,2,0,0,0,0],
                      [0,0,2,0,0,0], [0,0,0,0,0,1]):
            target = tcp + delta
            ik = model.inverse(target, q)
            solved_position, solved_rotation = model.forward(ik)
            self.assertLess(np.linalg.norm(solved_position-target[:3]), .03)
            self.assertLess(rotation_angle(solved_rotation@rpy_matrix(target[3:]).T), .03)
            self.assertLess(np.max(np.abs(ik-q)), 10)

    def test_reported_wrist_pose_tracks_a_reachable_large_joint_delta_in_steps(self):
        q = np.array([83.088197, 17.124155, 101.634846, 346.762009, 349.416826, 68.003978])
        tcp = np.array([155.469609, -412.707830, 335.046131, 100.252134, 6.121523, 87.055126])
        goal = tcp + [0, 0, 0, 6, 0, 0]
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = self.config
        backend.config.workspace_min = np.array([145.5, -422.7, 325.])
        backend.config.workspace_max = np.array([165.5, -402.7, 345.])
        backend.live = True
        backend.kinematics = Nova2Kinematics(np.zeros(6), LIMITS)
        self.assertGreater(abs(backend.kinematics.inverse(goal, q)[3] - q[3]), 10)
        frame = {"QActual": q.copy(), "ToolVectorActual": tcp.copy()}
        backend.check_ready = Mock(return_value=frame)
        backend.last_joint = q.copy()
        backend.robot = Mock()
        def apply_fake_servo(*joints, t):
            joints = np.array(joints)
            self.assertLessEqual(max(abs(joints - frame["QActual"])), 3*t + 1e-10)
            position, rotation = backend.kinematics.forward(joints)
            backend.config.check_workspace(position)
            frame.update(QActual=joints, ToolVectorActual=np.r_[position, matrix_rpy(rotation, tcp[3:])])
        backend.robot.ServoJ.side_effect = apply_fake_servo
        for _ in range(200):
            local = backend.solve(goal)
            self.assertLessEqual(max(abs(local - frame["QActual"])), 10)
            self.assertTrue(backend.servo(local, lambda: True))
            pos, rot = backend.kinematics.forward(frame["QActual"])
            if (np.linalg.norm(pos - goal[:3]) < .02
                    and rotation_angle(rot @ rpy_matrix(goal[3:]).T) < .02):
                break
        else:
            self.fail("the simulated plant did not reach the hand target")
        backend.robot.reset_mock()
        with self.assertRaises(HandTargetRejected):
            backend.solve(tcp + [0, 0, 12, 0, 0, 0])
        backend.robot.ServoJ.assert_not_called()

    def test_fixed_position_quarter_turn_from_reported_posture(self):
        q = np.array([84.121185, 16.910650, 95.029869, 351.466278, 327.098602, 87.584435])
        self.check_tool_axis_quarter_turn(q)

    def test_fixed_position_quarter_turn_with_j4_at_reported_limit(self):
        q = np.array([86.088837, 18.363180, 85.080429, 359.809265, 306.943878, 97.819931])
        final = self.check_tool_axis_quarter_turn(q)
        self.assertAlmostEqual(final[3], q[3], delta=.02)
        self.assertAlmostEqual(final[5] - q[5], 90., delta=.02)

    def check_tool_axis_quarter_turn(self, q):
        backend = NovaBackend.__new__(NovaBackend)
        backend.config, backend.live = self.config, True
        backend.config.rotation_only_joint_speed_deg_s = 6.
        model = backend.kinematics = Nova2Kinematics(np.zeros(6), LIMITS)
        p, r = model.forward(q)
        tcp = np.r_[p, matrix_rpy(r, [122., -9., 85.])]
        frame = {"QActual": q, "ToolVectorActual": tcp}
        backend.check_ready = Mock(return_value=frame)
        backend.last_joint = q.copy()
        backend.robot = Mock()
        def apply_servo(*joints, t):
            joints = np.asarray(joints)
            self.assertLessEqual(max(abs(joints - frame["QActual"])), 6*t + 1e-10)
            actual_p, actual_r = model.forward(joints)
            self.assertLess(np.linalg.norm(actual_p-p), .02)
            frame.update(QActual=joints, ToolVectorActual=np.r_[actual_p, matrix_rpy(actual_r, tcp[3:])])
        backend.robot.ServoJ.side_effect = apply_servo
        target_r = r @ rpy_matrix([0., 0., 90.])
        goal = np.r_[p, matrix_rpy(target_r, tcp[3:])]
        for tick in range(510):
            step = backend.solve(goal, rotation_only=True)
            if tick == 0:
                self.assertAlmostEqual(rotation_angle(model.forward(step)[1] @ r.T), 3., delta=.02)
            backend.servo(step, lambda: True, rotation_only=True)
            if rotation_angle(rpy_matrix(frame["ToolVectorActual"][3:]) @ target_r.T) <= .02:
                break
        else:
            self.fail("rotation-only tracking did not complete the reachable quarter turn")
        return frame["QActual"]

    def test_rejected_hand_target_stops_and_requires_release_and_new_anchor(self):
        receiver, backend = Mock(), Mock()
        backend.live, backend.sent_motion = True, False
        backend.get_tcp = self.tcp
        backend.check_ready.return_value = {"ToolVectorActual": self.tcp.return_value}
        self.config.calibration_stream_id = "tracked"
        self.config.calibration_reference_space = "local-floor"
        held = [False, True, True, True, True, True, False, True, True]
        frames = iter(enumerate(held))
        def next_frame():
            item = next(frames, None)
            if item is None:
                raise KeyboardInterrupt
            seq, trigger = item
            return sample(seq, trigger=trigger, stream="tracked")
        receiver.latest.side_effect = next_frame
        backend.solve.side_effect = [np.ones(6), HandTargetRejected("无局部解"), np.full(6, 2.)]
        events = []
        def servo(ik, still_active, *, rotation_only):
            events.append(("servo", ik[0]))
            backend.sent_motion = True
            return True
        def observe(reason):
            if backend.sent_motion:
                events.append(("stop", None))
                backend.sent_motion = False
        backend.servo.side_effect = servo
        backend.stop_and_observe.side_effect = observe
        with patch("nova2_teleop.time.sleep"), patch("builtins.print"), self.assertRaises(KeyboardInterrupt):
            run_loop(receiver, self.planner, backend)
        self.assertEqual(self.tcp.call_count, 2)
        self.assertEqual(events, [("servo", 1.), ("stop", None), ("servo", 2.), ("stop", None)])

    def test_direction_calibration_and_invalid_measurements(self):
        known = rpy_matrix([25, -10, 95])
        origin = np.array([.4, 1.2, -.8])
        points = np.vstack([origin, origin + .2 * known])
        basis, lengths, errors = fit_basis(points)
        np.testing.assert_allclose(basis, known, atol=1e-8)
        np.testing.assert_allclose(lengths, [.2, .2, .2])
        self.assertLess(max(errors), .001)
        mirrored = points[[0, 2, 1, 3]]
        with self.assertRaises(ValueError):
            fit_basis(mirrored)
        points[3] = points[2]
        with self.assertRaises(ValueError):
            fit_basis(points)

    def test_horizontal_two_point_calibration(self):
        yaw = math.radians(36)
        y_axis = np.array([math.cos(yaw), 0., math.sin(yaw)])
        up = np.array([0., 1., 0.])
        origin = np.array([.1, 1.3, -.4])
        basis, lengths, errors = fit_horizontal_basis([origin, origin+.2*y_axis])
        np.testing.assert_allclose(basis @ y_axis, [0,1,0], atol=1e-8)
        np.testing.assert_allclose(basis @ up, [0,0,1], atol=1e-8)
        self.assertAlmostEqual(np.linalg.det(basis), 1.0)
        with self.assertRaises(ValueError):
            fit_horizontal_basis([origin, origin+.2*up])

    def test_horizontal_sweep_without_stationary_samples(self):
        rng = np.random.default_rng(14)
        axis = np.array([.6, 0., .8])
        path = np.array([.1, .9, -.3]) + np.linspace(0, .26, 60)[:, None]*axis
        path += rng.normal(0, .004, path.shape)
        basis, lengths, errors, rms = fit_horizontal_sweep(path)
        np.testing.assert_allclose(basis @ axis, [0, 1, 0], atol=.015)
        self.assertGreater(lengths[0], .20)
        self.assertLess(rms, .01)
        for invalid in (path[:6], np.zeros_like(path), np.vstack([path, path[::-1]]),
                        path + np.linspace(0, .2, len(path))[:, None]*[0,1,0]):
            with self.assertRaises(ValueError):
                fit_horizontal_sweep(invalid)

    def test_calibration_bound_to_tracking_session(self):
        self.config.calibration_stream_id = "calibrated-session"
        self.config.calibration_reference_space = "local-floor"
        self.assertEqual(self.update(0, stream="different-session").kind, "lost")
        self.update(1, stream="calibrated-session")
        self.assertEqual(self.update(2, stream="calibrated-session", trigger=True).kind, "engage")
        self.assertEqual(self.update(3, stream="different-session", trigger=True).kind, "lost")


if __name__ == "__main__":
    unittest.main()
