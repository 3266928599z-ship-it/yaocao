"""Local Nova 2 forward/inverse kinematics using the official six-axis URDF.

Source: https://github.com/Dobot-Arm/DOBOT_6Axis_ROS2_V4
cra_description/urdf/nova2_robot.xacro, joint1 through joint6.
Distances are millimetres, public joint/pose angles are degrees.
The base frame is base_link; the optional world/dummy visual offset is omitted.
"""

import math
import numpy as np


class IKConvergenceError(ValueError):
    """No joint solution was found inside the seed branch and joint bounds."""


ORIGIN_XYZ_MM = np.array([
    [0., 0., 223.4],
    [0., 0., 0.],
    [-280., 0., 0.],
    [-225.01, 0., 117.5],
    [0., -120., 0.],
    [0., 88.004, 0.],
])
ORIGIN_RPY_RAD = np.array([
    [0., 0., 0.],
    [1.5708, 1.5708, 0.],
    [0., 0., 0.],
    [0., 0., -1.5708],
    [1.5708, 0., 0.],
    [-1.5708, 0., 0.],
])


def rpy_matrix(degrees):
    x, y, z = np.deg2rad(degrees)
    sx, sy, sz = np.sin([x, y, z])
    cx, cy, cz = np.cos([x, y, z])
    return np.array([
        [cz*cy, cz*sy*sx - sz*cx, cz*sy*cx + sz*sx],
        [sz*cy, sz*sy*sx + cz*cx, sz*sy*cx - cz*sx],
        [-sy, cy*sx, cy*cx],
    ])


def rotation_angle(matrix):
    return math.degrees(math.acos(float(np.clip((np.trace(matrix)-1)/2, -1, 1))))


def rotation_vector(matrix):
    skew = np.array([matrix[2,1]-matrix[1,2],
                     matrix[0,2]-matrix[2,0],
                     matrix[1,0]-matrix[0,1]]) / 2
    sine = np.linalg.norm(skew)
    angle = math.atan2(sine, float(np.clip((np.trace(matrix)-1)/2, -1, 1)))
    if sine < 1e-8:
        if angle > 1:
            raise ValueError("姿态与当前种子相差过大，无法进行局部逆解。")
        return skew
    return skew * (angle/sine)


ORIGIN_ROTATIONS = tuple(rpy_matrix(np.rad2deg(rpy)) for rpy in ORIGIN_RPY_RAD)


class Nova2Kinematics:
    def __init__(self, tool_pose, joint_limits):
        self.tool = np.asarray(tool_pose, dtype=float).copy()
        self.limits_rad = np.deg2rad(np.asarray(joint_limits, dtype=float))
        if self.tool.shape != (6,) or not np.isfinite(self.tool).all():
            raise ValueError("工具坐标参数无效。")
        self.tool_rotation = rpy_matrix(self.tool[3:])

    def _chain(self, q_rad):
        position = np.zeros(3)
        rotation = np.eye(3)
        points, axes = [], []
        for offset, fixed_rotation, angle in zip(ORIGIN_XYZ_MM, ORIGIN_ROTATIONS, q_rad):
            position = position + rotation @ offset
            rotation = rotation @ fixed_rotation
            points.append(position.copy())
            axes.append(rotation[:,2].copy())
            c, s = math.cos(angle), math.sin(angle)
            rotation = rotation @ np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        tcp = position + rotation @ self.tool[:3]
        tcp_rotation = rotation @ self.tool_rotation
        jacobian = np.vstack([
            np.cross(np.asarray(axes), tcp-np.asarray(points)).T,
            np.asarray(axes).T,
        ])
        return tcp, tcp_rotation, jacobian

    def forward(self, joints_deg):
        position, rotation, _ = self._chain(np.deg2rad(joints_deg))
        return position, rotation

    def forward_with_jacobian(self, joints_deg):
        """TCP pose and spatial Jacobian in mm/rad and rad/rad."""
        return self._chain(np.deg2rad(joints_deg))

    def inverse(self, pose, seed_deg, max_iterations=80, *, joint_bounds_deg=None):
        """Solve a nearby pose, staying on the seed's joint branch."""
        target = np.asarray(pose, dtype=float)
        seed = np.deg2rad(np.asarray(seed_deg, dtype=float))
        if (target.shape != (6,) or seed.shape != (6,)
                or not np.isfinite(target).all() or not np.isfinite(seed).all()):
            raise ValueError("逆解目标或关节种子无效。")
        limits = self.limits_rad
        if joint_bounds_deg is not None:
            bounds = np.deg2rad(np.asarray(joint_bounds_deg, dtype=float))
            if bounds.shape != (6,) or not np.isfinite(bounds).all() or np.any(bounds <= 0):
                raise ValueError("逆解关节范围无效。")
            limits = np.minimum(limits, bounds)
        target_rotation = rpy_matrix(target[3:])
        # 100 mm of translation and one radian of rotation have equal weights.
        weight = np.array([.01, .01, .01, 1., 1., 1.])
        q = seed.copy()
        for _ in range(max_iterations):
            position, rotation, jacobian = self._chain(q)
            dp = target[:3] - position
            dr = rotation_vector(target_rotation @ rotation.T)
            if np.linalg.norm(dp) <= .02 and np.linalg.norm(dr) <= math.radians(.02):
                return np.rad2deg(q)
            error = np.r_[dp, dr] * weight
            weighted_j = jacobian * weight[:,None]
            # At a stop, solve again using the axes that can still turn. Merely
            # clipping J4 can discard a feasible rotation about the J6 axis.
            free = np.ones(6, dtype=bool)
            step = np.zeros(6)
            while np.any(free):
                u, singular, vt = np.linalg.svd(weighted_j[:, free], full_matrices=False)
                damping = 0.002
                step[free] = vt.T @ ((singular/(singular*singular+damping*damping)) * (u.T @ error))
                blocked = free & (((q >= limits - 1e-10) & (step > 0)) |
                                  ((q <= -limits + 1e-10) & (step < 0)))
                if not np.any(blocked):
                    break
                step[blocked] = 0.
                free[blocked] = False
            step *= min(1., math.radians(5)/max(np.max(np.abs(step)), 1e-12))
            candidate = np.clip(q+step, -limits, limits)
            if np.max(np.abs(candidate-q)) < 1e-9:
                break
            q = candidate
        raise IKConvergenceError("本地 Nova 2 逆解未收敛或处于行程边界。")
