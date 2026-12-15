from nova2_kinematics import rotation_vector
import math
import numpy as np
from core.config import (
    HandTargetRejected,
    MAX_INPUT_AGE_S,
)


def quaternion_matrix(q):
    x, y, z, w = np.asarray(q, dtype=float) / np.linalg.norm(q)
    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)],
    ])


def matrix_rpy(matrix, near):
    """Fixed-axis XYZ Euler angles, choosing the representation near the anchor."""
    horizontal = math.hypot(matrix[0, 0], matrix[1, 0])
    pitch = math.atan2(-matrix[2, 0], horizontal)
    if horizontal < 1e-10:
        # At +/-90 degrees only yaw - sign(pitch)*roll is observable.
        roll = math.radians(near[0])
        yaw = math.atan2(-matrix[0, 1], matrix[1, 1]) + math.copysign(1., pitch) * roll
    else:
        roll = math.atan2(matrix[2, 1], matrix[2, 2])
        yaw = math.atan2(matrix[1, 0], matrix[0, 0])
    primary = np.rad2deg([roll, pitch, yaw])
    alternate = primary + np.array([180., 180. - 2*primary[1], 180.])
    candidates = [a + 360 * np.round((near - a) / 360) for a in (primary, alternate)]
    return min(candidates, key=lambda a: np.linalg.norm(a - near))


class HandPoseFilter:
    """Time-based first-order low-pass in metres and on SO(3)."""
    TIME_CONSTANT_S = 0.05

    def __init__(self, position, rotation, time_ms, adaptive=False):
        self.adaptive = adaptive
        self.raw_position = position.copy()
        self.raw_rotation = rotation.copy()
        self.linear_velocity = np.zeros(3)
        self.angular_velocity = np.zeros(3)
        self.activity = np.zeros(2)
        self.position = position.copy()
        self.rotation = rotation.copy()
        self.time_ms = time_ms

    def update(self, position, rotation, time_ms):
        dt = (time_ms - self.time_ms) / 1000.
        if not 0 < dt <= MAX_INPUT_AGE_S:
            raise HandTargetRejected("手柄采样时间不连续，请松开扳机重新对齐。")
        alpha = -math.expm1(-dt / self.TIME_CONSTANT_S)
        rotation_alpha = alpha
        if self.adaptive:
            weight = -math.expm1(-dt / .08)
            self.linear_velocity += weight * ((position - self.raw_position) / dt - self.linear_velocity)
            angular = rotation_vector(rotation @ self.raw_rotation.T) / dt
            self.angular_velocity += weight * (angular - self.angular_velocity)
            self.raw_position, self.raw_rotation = position.copy(), rotation.copy()
            self.activity = np.clip([np.linalg.norm(self.linear_velocity) / .25,
                                     np.linalg.norm(self.angular_velocity) / math.radians(100)], 0., 1.)
            tau = .075 - .055 * self.activity
            alpha, rotation_alpha = -np.expm1(-dt / tau)
        previous_position = self.position
        previous_rotation = self.rotation
        self.position = previous_position + alpha * (position - previous_position)
        self.rotation = scaled_rotation(rotation @ previous_rotation.T, rotation_alpha) @ previous_rotation
        self.time_ms = time_ms
        return self.position - previous_position, self.rotation @ previous_rotation.T


def scaled_rotation(relative_rotation, fraction):
    """Preserve the relative rotation axis and scale its angle."""
    if fraction == 1.:
        return relative_rotation
    return rotation_from_vector(rotation_vector(relative_rotation) * fraction)


def rotation_from_vector(rotvec):
    angle = np.linalg.norm(rotvec)
    if angle <= 1e-10:
        return np.eye(3)
    x, y, z = rotvec / angle
    skew = np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]])
    return np.eye(3) + math.sin(angle)*skew + (1-math.cos(angle))*(skew @ skew)


def wrist_error_vector(relative, previous):
    """Lift the measured-to-target rotation continuously across a half turn."""
    try:
        vec = rotation_vector(relative)
    except ValueError:  # At exactly pi the skew vanishes; the +1 eigenaxis remains.
        if previous is None or np.linalg.norm(previous) < 1e-6:
            raise HandTargetRejected("相反朝向缺少连续的转动方向。")
        _, eigenvectors = np.linalg.eigh((relative + relative.T) * .5)
        vec = math.pi * eigenvectors[:, -1]
    angle = np.linalg.norm(vec)
    if previous is None:
        return vec
    if angle < 1e-8:
        if np.linalg.norm(previous) < math.pi:
            return vec
    else:
        axis = vec / angle
        turns = round((np.dot(previous, axis) - angle) / math.tau)
        directed = angle + turns * math.tau
        candidate = directed * axis
        if abs(directed) < math.tau - 1e-8:
            if np.linalg.norm(candidate - previous) > math.pi:
                raise HandTargetRejected("实测与目标的转动方向失去连续性。")
            return candidate
    raise HandTargetRejected("手腕目标比实际朝向超前一整圈，已停止跟随。")
