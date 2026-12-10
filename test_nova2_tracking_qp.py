import itertools
from time import monotonic, perf_counter
import unittest
from unittest.mock import Mock

import numpy as np

from nova2_kinematics import Nova2Kinematics, rotation_vector
from nova2_teleop import DEFAULT_CONFIG, load_config, HandTargetRejected, LIMITS, NovaBackend, PERIOD_S
from nova2_tracking_qp import TrackingQPError, solve_box, tracking_step, translation_reference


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
        self.assertLessEqual(max(velocity), np.sqrt(3.6**2 + 2.*120.*.10) - 3.6 + 1e-8)
        self.assertLess(info["velocity_lower_deg_s"][0], -3.)
        with self.assertRaisesRegex(TrackingQPError, "无可行交集"):
            step(.99, 20., perf_counter() + 1.)
        with self.assertRaisesRegex(TrackingQPError, "超时"):
            step(0., 0., perf_counter() - 1.)

    def test_qp_send_checks_release_fresh_feedback_and_deadline(self):
        backend = NovaBackend.__new__(NovaBackend)
        backend.check_ready = Mock(return_value={"QActual": np.zeros(6)})
        backend.robot = Mock()
        backend.sent_motion = False
        backend.last_joint = backend.previous_step = np.zeros(6)
        backend.qp_diagnostics = {"requested_speed_deg_s": 6.}
        goal = np.full(6, .06)
        self.assertFalse(backend.send_tracking_qp(goal, lambda: False, deadline=monotonic() + 1.))
        with self.assertRaises(HandTargetRejected):
            backend.send_tracking_qp(goal, lambda: True, deadline=monotonic() - 1.)
        with self.assertRaises(HandTargetRejected):
            backend.send_tracking_qp(goal + 1., lambda: True, deadline=monotonic() + 1.)
        backend.robot.ServoJ.assert_not_called()
        self.assertTrue(backend.send_tracking_qp(goal, lambda: True, deadline=monotonic() + 1.))
        backend.robot.ServoJ.assert_called_once_with(*goal, t=PERIOD_S)
        self.assertTrue(backend.sent_motion)
