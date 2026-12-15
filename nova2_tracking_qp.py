"""Six-axis box-constrained differential IK for the 30 ms ServoJ loop."""

from time import perf_counter

import numpy as np


class TrackingQPError(ValueError):
    def __init__(self, message, *, diagnostics=None):
        super().__init__(message)
        self.diagnostics = diagnostics or {}


class TrackingQPTimeout(TrackingQPError):
    pass


def solve_box(hessian, gradient, lower, upper, deadline):
    """Primal active-set solve of 0.5*x'H*x + g'x with box bounds."""
    if np.any(lower > upper):
        raise TrackingQPError("速度、加速度与反馈余量约束无可行交集")
    x = np.clip(np.zeros_like(lower), lower, upper)
    fixed = lower == upper
    active = np.where(x <= lower, -1, np.where(x >= upper, 1, 0))
    for iteration in range(1, 49):
        if perf_counter() >= deadline:
            raise TrackingQPTimeout("QP 求解超时")
        free = active == 0
        residual = hessian @ x + gradient
        if np.any(free):
            direction = np.zeros_like(x)
            direction[free] = np.linalg.solve(hessian[np.ix_(free, free)], -residual[free])
            fractions = np.full_like(x, np.inf)
            positive, negative = direction > 1e-10, direction < -1e-10
            fractions[positive] = (upper[positive] - x[positive]) / direction[positive]
            fractions[negative] = (lower[negative] - x[negative]) / direction[negative]
            hit = np.argmin(fractions)
            fraction = min(1., fractions[hit])
            x = np.clip(x + fraction * direction, lower, upper)
            if fraction < 1.:
                active[hit] = 1 if positive[hit] else -1
                continue
            residual = hessian @ x + gradient
        violation = np.where(fixed, 0., np.maximum(0., active * residual))
        release = np.argmax(violation)
        if violation[release] <= 1e-8:
            if not np.isfinite(x).all():
                raise TrackingQPError("QP 求解结果无效")
            if perf_counter() >= deadline:
                raise TrackingQPTimeout("QP 求解超时")
            return x, iteration
        active[release] = 0
    raise TrackingQPError("QP 达到迭代上限")


def bounded_vector(vector, maximum):
    return vector * min(1., maximum / max(np.linalg.norm(vector), 1e-12))


def translation_reference(linear, error):
    """Follow the hand direction while moving, then converge to its endpoint."""
    hand_speed = np.linalg.norm(linear)
    distance = np.linalg.norm(error)
    moving = np.clip((hand_speed - 5.) / 15., 0., 1.)
    hand_direction = linear / max(hand_speed, 1e-9)
    along = np.dot(error, hand_direction)
    # On reversal fade out the stale forward correction; retain lateral
    # correction so the endpoint is recovered when the hand comes to rest.
    correction = error - moving * min(0., along) * hand_direction
    remaining = (1. - moving) * distance + moving * max(0., along)
    catchup = np.clip((remaining - 5.) / 45., 0., 1.)
    direction = moving * hand_direction + (1. - moving) * error / max(distance, 1e-9)
    return linear + 2.5 * correction, direction, catchup


def discrete_braking_speed(clearance, period, speed_step):
    # Over n ticks, including the command being chosen, distance is
    # period * (n * speed - speed_step * n * (n - 1) / 2).
    travel_per_tick = np.maximum(0., clearance) / period
    steps = np.floor(np.sqrt(.25 + 2. * travel_per_tick / speed_step) + .5)
    return travel_per_tick / steps + .5 * speed_step * (steps - 1.)


def tracking_step(jacobian, twist, previous, acceleration, command, measured,
                  joint_limits, *, period, max_speed, requested_speed, max_accel, jerk_scale,
                  rotation_only, deadline, measured_velocity=None, direction=None,
                  previous_envelope=None, reserve_braking=True, jerk_weight=1.):
    """Return a velocity in deg/s. The input Jacobian uses radians."""
    if not all(np.isfinite(value).all() for value in
               (jacobian, twist, previous, acceleration, command, measured)):
        raise TrackingQPError("QP 输入含非有限值")
    gap = command - measured
    if np.any(np.abs(gap) > 1.):
        raise TrackingQPError("上一指令与实测关节相差超过 1°")
    speed_step = max_accel * period
    accel_lo = previous - speed_step
    accel_hi = previous + speed_step
    if reserve_braking:
        # Reserve the entire stop against the latest feedback position.
        # Any subsequent feedback movement is accounted for on the next tick.
        feedback_lo = discrete_braking_speed(.95 + gap, period, speed_step)
        feedback_hi = discrete_braking_speed(.95 - gap, period, speed_step)
        brake_lo = -np.minimum(feedback_lo, discrete_braking_speed(joint_limits + command, period, speed_step))
        brake_hi = np.minimum(feedback_hi, discrete_braking_speed(joint_limits - command, period, speed_step))
    else:
        # Preserve the original envelope for the qp-baseline comparison.
        def braking_speed(clearance):
            return np.sqrt(speed_step ** 2 + 2. * max_accel * np.maximum(0., clearance)) - speed_step

        following = np.zeros(6) if measured_velocity is None else np.where(
            measured_velocity * gap > 0., np.clip(measured_velocity, -max_speed, max_speed) * .65, 0.)
        feedback_lo = braking_speed(.95 + gap) + np.maximum(0., -following)
        feedback_hi = braking_speed(.95 - gap) + np.maximum(0., following)
        brake_lo = -np.minimum(feedback_lo, braking_speed(joint_limits + command))
        brake_hi = np.minimum(feedback_hi, braking_speed(joint_limits - command))
    preferred_lo = np.maximum(-requested_speed, brake_lo)
    preferred_hi = np.minimum(requested_speed, brake_hi)
    if previous_envelope is not None:
        recovery_step = .5 * max_accel * period
        preferred_lo = np.maximum(preferred_lo, previous_envelope[0] - recovery_step)
        preferred_hi = np.minimum(preferred_hi, previous_envelope[1] + recovery_step)
    lower = np.maximum.reduce([np.full(6, -max_speed), accel_lo,
                              np.minimum(preferred_lo, accel_hi),
                              (-joint_limits - command) / period, (-1. - gap) / period])
    upper = np.minimum.reduce([np.full(6, max_speed), accel_hi,
                              np.maximum(preferred_hi, accel_lo),
                              (joint_limits - command) / period, (1. - gap) / period])
    if reserve_braking:
        lower = np.maximum(lower, brake_lo)
        upper = np.minimum(upper, brake_hi)
    conflict = lower > upper + 1e-9
    if np.any(conflict):
        raise TrackingQPError("速度、加速度与反馈余量约束无可行交集", diagnostics={
            "conflicting_joints": (np.flatnonzero(conflict) + 1).tolist(),
            "conflicting_directions": np.select(
                [previous[conflict] > 0., previous[conflict] < 0.], ["positive", "negative"],
                default="undetermined").tolist(),
            "feedback_gap_deg": gap.tolist(),
            "velocity_lower_deg_s": lower.tolist(),
            "velocity_upper_deg_s": upper.tolist(),
            "braking_lower_deg_s": brake_lo.tolist(),
            "braking_upper_deg_s": brake_hi.tolist(),
        })
    # An exact stop can give equal bounds that differ only by rounding.
    lower = np.minimum(lower, upper)
    weight = np.array([8. if rotation_only else 1.] * 3 + [1.] * 3)
    scale = weight / np.array([100.] * 3 + [np.deg2rad(60.)] * 3)
    task = jacobian * (np.pi / 180.) * scale[:, None]
    target = twist * scale
    if direction is not None and not rotation_only:
        length = np.linalg.norm(direction)
        if length > 1e-6:
            axis = direction / length
            # Double lateral residual weight; fade the preference when its
            # direction is ambiguous during the transition to standstill.
            lateral = np.eye(3) - np.outer(axis, axis)
            transform = np.eye(3) + min(1., length) * lateral
            task[:3] = transform @ task[:3]
            target[:3] = transform @ target[:3]
    # Penalize acceleration and jerk in normalized units; damping also keeps
    # the problem positive definite near singular configurations.
    smooth = .05 / (max_accel * period) ** 2
    jerk = .015 * jerk_weight / (jerk_scale * period ** 2) ** 2
    hessian = task.T @ task + (smooth + jerk + .0001) * np.eye(6)
    gradient = -task.T @ target - smooth * previous - jerk * (previous + period * acceleration)
    velocity, iterations = solve_box(hessian, gradient, lower, upper, deadline)
    diagnostics = {
        "iterations": iterations,
        "preferred_lower_deg_s": preferred_lo.tolist(),
        "preferred_upper_deg_s": preferred_hi.tolist(),
        "velocity_deg_s": velocity.tolist(),
        "desired_twist_mm_rad_s": twist.tolist(),
        "feedback_gap_deg": gap.tolist(),
        "braking_lower_deg_s": brake_lo.tolist(),
        "braking_upper_deg_s": brake_hi.tolist(),
        "velocity_lower_deg_s": lower.tolist(),
        "velocity_upper_deg_s": upper.tolist(),
        "active_lower_joints": (np.flatnonzero(np.isclose(velocity, lower, atol=1e-6)) + 1).tolist(),
        "active_upper_joints": (np.flatnonzero(np.isclose(velocity, upper, atol=1e-6)) + 1).tolist(),
        "feedback_braking_joints": (np.flatnonzero(
            (feedback_lo < requested_speed - 1e-8) | (feedback_hi < requested_speed - 1e-8)) + 1).tolist(),
    }
    return velocity, diagnostics
