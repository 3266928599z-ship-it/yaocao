import itertools
from time import monotonic, perf_counter
import unittest
from unittest.mock import Mock, patch

import numpy as np

from nova2_feedback_v4 import FEEDBACK_DTYPE, FRAME_SIGNATURE, FRAME_SIZE, parse_frame
from nova2_kinematics import Nova2Kinematics, rotation_vector
from nova2_teleop import DEFAULT_CONFIG, load_config, HandTargetRejected, LIMITS, NovaBackend, PERIOD_S
from nova2_tracking_qp import discrete_braking_speed, TrackingQPError, TrackingQPTimeout, solve_box, tracking_step, translation_reference


class TrackingQPTests(unittest.TestCase):
    def test_station_default_and_catchup(self):
        config = load_config(DEFAULT_CONFIG, live=True)
        self.assertEqual((config.tracking_controller, config.qp_speed_deg_s), ("qp", 30.))
        far = np.array([80., 0., 0.])
        rate, direction, budget = translation_reference(np.zeros(3), far)
        self.assertEqual(budget, 1.)
        self.assertGreater(rate @ direction, 0.)
        self.assertEqual(translation_reference(np.zeros(3), far / 40.)[2], 0.)
        rate, direction, budget = translation_reference(np.array([-50., 0., 0.]), far)
        self.assertLess(rate[0], 0.)
        self.assertEqual(budget, 0.)

    def test_recovery_bounds_and_hard_limits(self):
        speed, info = tracking_step(
            np.eye(6), np.full(6, 200.), np.zeros(6), np.zeros(6),
            np.zeros(6), np.zeros(6), np.asarray(LIMITS), period=.03, max_speed=30.,
            requested_speed=30., max_accel=120., jerk_scale=1200., rotation_only=False,
            deadline=perf_counter()+1., direction=np.ones(3),
            previous_envelope=(-np.full(6, 1.), np.full(6, 1.)))
        np.testing.assert_allclose(info["preferred_upper_deg_s"], 2.8)
        self.assertLessEqual(np.max(np.abs(speed)), 2.8 + 1e-8)

    def test_box_solution_matches_exhaustive_active_sets(self):
        rng = np.random.default_rng(2)
        for _ in range(20):
            matrix = rng.normal(size=(3, 3))
            h = matrix.T @ matrix + .1 * np.eye(3)
            g = rng.normal(size=3)
            lo, hi = rng.uniform(-2., 1., size=(2, 3))
            lo, hi = np.minimum(lo, hi), np.maximum(lo, hi)
            solution, _ = solve_box(h, g, lo, hi, perf_counter() + 1.)
            best = np.inf
            for active in itertools.product((-1, 0, 1), repeat=3):
                active = np.asarray(active)
                free = active == 0
                candidate = np.where(active == -1, lo, np.where(active == 1, hi, 0.))
                candidate[free] = np.linalg.solve(h[np.ix_(free, free)], -(g + h @ candidate)[free])
                if np.all(candidate >= lo) and np.all(candidate <= hi):
                    best = min(best, .5 * candidate @ h @ candidate + g @ candidate)
            self.assertAlmostEqual(.5 * solution @ h @ solution + g @ solution, best)

    def test_jacobian_matches_tool_pose_finite_difference(self):
        robot = Nova2Kinematics([25, -10, 55, 2, 8, 4], LIMITS)
        joints = np.array([33, -25, -70, 40, 85, 20], dtype=float)
        p, r, j = robot.forward_with_jacobian(joints)
        for axis in range(6):
            nearby = joints.copy()
            nearby[axis] += 1e-4
            next_p, next_r = robot.forward(nearby)
            difference = np.r_[next_p - p, rotation_vector(next_r @ r.T)] / np.deg2rad(1e-4)
            np.testing.assert_allclose(difference, j[:, axis], atol=1e-3)

    def test_feedback_and_acceleration_bounds_are_directional(self):
        def step(gap, previous, deadline):
            return tracking_step(np.eye(6), np.full(6, 100.), np.full(6, previous),
                                 np.zeros(6), np.full(6, gap), np.zeros(6), np.asarray(LIMITS),
                                 period=.03, max_speed=20., requested_speed=20., max_accel=120.,
                                 jerk_scale=1200., rotation_only=False, deadline=deadline)
        velocity, info = step(.85, 0., perf_counter() + 1.)
        self.assertLessEqual(max(velocity), .10 / .03 + 1e-8)
        self.assertLess(info["velocity_lower_deg_s"][0], -3.)
        with self.assertRaisesRegex(TrackingQPError, "无可行交集") as rejected:
            step(.99, 20., perf_counter() + 1.)
        self.assertEqual(rejected.exception.diagnostics["conflicting_joints"], list(range(1, 7)))
        self.assertEqual(rejected.exception.diagnostics["conflicting_directions"], ["positive"] * 6)
        with self.assertRaisesRegex(TrackingQPError, "超时"):
            step(0., 0., perf_counter() - 1.)

    def test_braking_speed_includes_current_tick_and_all_future_steps(self):
        clearance = np.r_[0., .108, .324, .648, np.linspace(0., 2., 101)]
        velocity = discrete_braking_speed(clearance, .03, 3.6)
        travel = np.maximum(velocity[:, None] - 3.6 * np.arange(10), 0.).sum(axis=1) * .03
        np.testing.assert_allclose(travel, clearance, atol=1e-12)

    def test_frozen_feedback_allows_acceleration_limited_stop_and_reversal(self):
        measured = np.zeros(6)
        command = measured.copy()
        previous = np.zeros(6)
        jacobian = np.eye(6) * 1000.
        for desired in [1000.] * 14 + [-1000.] * 30:
            speed, _ = tracking_step(
                jacobian, np.full(6, desired), previous, np.zeros(6), command, measured,
                np.asarray(LIMITS), period=.03, max_speed=30., requested_speed=30.,
                max_accel=120., jerk_scale=1200., rotation_only=False, deadline=perf_counter() + 1.)
            self.assertLessEqual(np.max(np.abs(speed - previous)), 3.6 + 1e-9)
            command += speed * .03
            self.assertLessEqual(np.max(np.abs(command - measured)), .95 + 1e-9)
            previous = speed
        np.testing.assert_allclose(command, -.95, atol=1e-9)
        np.testing.assert_allclose(previous, 0., atol=1e-9)

    def test_braking_reserves_joint_travel_near_the_limit(self):
        limits = np.asarray(LIMITS)
        command = limits - .08
        _, info = tracking_step(
            np.eye(6), np.full(6, 1000.), np.zeros(6), np.zeros(6), command, command,
            limits, period=.03, max_speed=30., requested_speed=30., max_accel=120.,
            jerk_scale=1200., rotation_only=False, deadline=perf_counter() + 1.)
        np.testing.assert_allclose(info["braking_upper_deg_s"], .08 / .03)

    def test_qp_send_checks_release_fresh_feedback_and_deadline(self):
        backend = NovaBackend.__new__(NovaBackend)
        packet = np.zeros(1, dtype=FEEDBACK_DTYPE)
        packet["MessageSize"] = FRAME_SIZE
        packet["TestValue"] = FRAME_SIGNATURE
        packet["TimeStamp"] = 1796871424000
        frame = parse_frame(packet.tobytes())
        backend.check_ready = Mock(return_value=frame)
        backend.robot = Mock()
        backend.sent_motion = False
        backend.last_joint = backend.previous_step = np.zeros(6)
        backend.qp_diagnostics = {"requested_speed_deg_s": 6.}
        goal = np.full(6, .06)
        self.assertFalse(backend.send_tracking_qp(goal, lambda: False, deadline=monotonic() + 1.))
        with self.assertRaises(HandTargetRejected):
            backend.send_tracking_qp(goal, lambda: True, deadline=monotonic() - 1.)
        self.assertLessEqual(backend.qp_diagnostics["send_deadline_remaining_ms"], 0.)
        self.assertIn("pre_send_check", backend.qp_diagnostics["stage_ms"])
        with self.assertRaises(HandTargetRejected):
            backend.send_tracking_qp(goal + 1., lambda: True, deadline=monotonic() + 1.)
        backend.robot.ServoJ.assert_not_called()
        self.assertTrue(backend.send_tracking_qp(goal, lambda: True, deadline=monotonic() + 1.))
        backend.robot.ServoJ.assert_called_once_with(*goal, t=PERIOD_S)
        self.assertTrue(backend.sent_motion)
        self.assertIs(type(backend.qp_diagnostics["send_feedback_stamp"]), int)
        self.assertEqual(backend.qp_diagnostics["send_feedback_stamp"], int(frame["TimeStamp"]))

    def test_simple_wrist_removes_feedforward_and_boost_only_for_pinned_pose(self):
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = load_config(DEFAULT_CONFIG, live=True)
        frame = np.zeros(1, dtype=FEEDBACK_DTYPE)[0]
        pose = np.array([400., 0., 350., 0., 0., 0.])
        frame["ToolVectorActual"] = pose
        backend.check_ready = Mock(return_value=frame)
        backend.kinematics = Mock()
        backend.kinematics.forward.return_value = (pose[:3], np.eye(3))
        backend.kinematics.forward_with_jacobian.return_value = (pose[:3], np.eye(3), np.eye(6))
        backend.live = False
        backend.get_tcp()
        hand = Mock(linear_velocity=np.zeros(3), angular_velocity=np.ones(3), activity=(1., 1.))
        with patch("robot.backend.tracking_step", return_value=(np.zeros(6), {})) as solve:
            for pinned in (True, False):
                backend.solve_tracking_qp(pose, hand, rotation_only=pinned, clipped="")
                twist = solve.call_args.args[1]
                budget = solve.call_args.kwargs["requested_speed"]
                if pinned:
                    np.testing.assert_allclose(twist, 0.)
                    self.assertEqual(budget, backend.config.rotation_only_joint_speed_deg_s)
                else:
                    self.assertGreater(np.linalg.norm(twist[3:]), 0.)
                    self.assertEqual(budget, backend.config.qp_speed_deg_s)

    def test_isolated_timeout_brakes_once_then_recovers_or_rejects(self):
        backend = NovaBackend.__new__(NovaBackend)
        backend.config = load_config(DEFAULT_CONFIG, live=True)
        pose = np.array([400., 0., 350., 0., 0., 0.])
        frame = np.zeros(1, dtype=FEEDBACK_DTYPE)[0]
        frame["ToolVectorActual"] = pose
        backend.check_ready = Mock(return_value=frame)
        backend.kinematics = Mock()
        backend.kinematics.forward.return_value = (pose[:3], np.eye(3))
        backend.kinematics.forward_with_jacobian.return_value = (pose[:3], np.eye(3), np.eye(6))
        backend.robot = Mock()
        backend.live = False
        backend.get_tcp()
        backend.previous_step[:] = .2
        hand = Mock(linear_velocity=np.zeros(3), angular_velocity=np.zeros(3), activity=(1., 1.))

        def solve():
            return backend.solve_tracking_qp(pose, hand, rotation_only=True, clipped="")

        with patch("robot.backend.tracking_step", side_effect=TrackingQPTimeout("超时")):
            goal = solve()
            np.testing.assert_allclose(goal, .092)
            self.assertFalse(backend.send_tracking_qp(goal, lambda: False, deadline=monotonic()+1.))
            with self.assertRaises(HandTargetRejected):
                backend.send_tracking_qp(goal, lambda: True, deadline=monotonic()-1.)
            backend.robot.ServoJ.assert_not_called()
            goal = solve()
            self.assertTrue(backend.send_tracking_qp(goal, lambda: True, deadline=monotonic()+1.))
            np.testing.assert_allclose(backend.previous_step, goal)
            np.testing.assert_allclose(backend.previous_acceleration, -120.)
            with self.assertRaises(HandTargetRejected):
                solve()
            backend.robot.ServoJ.assert_called_once()
        with patch("robot.backend.QP_BUDGET_S", 1.):
            for tick in range(4):
                recovered = solve()
                self.assertAlmostEqual(backend.qp_diagnostics["requested_speed_deg_s"], 8.)
                self.assertEqual(backend.qp_diagnostics["recovery_ticks_remaining"], max(0, 3 - tick))
                if tick == 0:
                    self.assertFalse(backend.send_tracking_qp(recovered, lambda: False, deadline=monotonic()+1.))
                    self.assertEqual(backend.qp_recovery_ticks, 3)
                self.assertTrue(backend.send_tracking_qp(recovered, lambda: True, deadline=monotonic()+1.))
                frame["QActual"] = recovered
            self.assertEqual(backend.qp_recovery_ticks, 0)
        with patch("robot.backend.tracking_step", side_effect=TrackingQPError("无效解")):
            with self.assertRaisesRegex(HandTargetRejected, "无效解"):
                solve()
        with patch("robot.backend.tracking_step", side_effect=TrackingQPTimeout("超时")):
            brake = solve()
            frame["ToolVectorActual"][0] += 3.
            with self.assertRaisesRegex(HandTargetRejected, "定点转腕"):
                backend.send_tracking_qp(brake, lambda: True, deadline=monotonic()+1.)
            self.assertEqual(backend.robot.ServoJ.call_count, 5)
