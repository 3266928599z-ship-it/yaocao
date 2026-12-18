#!/usr/bin/env python3
"""Quest WebXR right-hand teleoperation for DOBOT Nova 2 (V4).

Default mode is a local Cartesian target preview. Robot-preview additionally
reads V4 feedback and computes local IK without opening the command port.
Live operation requires a measured base transform and workspace configuration.
"""

import argparse
import asyncio
from contextlib import ExitStack, asynccontextmanager
from dataclasses import dataclass, replace
import json
import math
from pathlib import Path
import socket
import ssl
import threading
import time
import capture
from urllib.parse import urlsplit

import numpy as np
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException

from nova2_gripper import GripperCalibrationError, tool_session
from nova2_kinematics import IKConvergenceError, Nova2Kinematics, rpy_matrix, rotation_angle, rotation_vector
from nova2_tracking_qp import TrackingQPError, TrackingQPTimeout, discrete_braking_speed, bounded_vector, tracking_step, translation_reference
from nova2_feedback_v4 import ROBOT_IP, FEEDBACK_PORT, receive_frame, parse_frame, safety_bits
from nova2_ros2_ws.nova2_v4_dashboard import Dashboard, DashboardRejected
from quest_webxr_server import validate_frame


LIMITS = (360, 180, 156, 360, 360, 360)
ROOT = Path(__file__).resolve().parent
PERIOD_S = 0.03
QP_BUDGET_S = .005
QP_PIN_TOLERANCE_MM = 2.
ADAPTIVE_ACCEL_DEG_S2 = 120.
TRACKING_JERK_DEG_S3 = 1200.
TRACKING_LOOKAHEAD_S = .09
TRACKING_TCP_SPEED_MM_S = 100.
TRIAL_WRIST_SPEED_DEG_S = 30.
MAX_INPUT_AGE_S = 0.20
MAX_FEEDBACK_AGE_S = 0.15
DEFAULT_CONFIG = ROOT / "nova2_teleop_config.json"
MAX_LOCAL_IK_DEG = 10.0
JOINT_RESERVE_DEG = .5
STICK_DEADZONE = .20
LIFT_SPEED_MM_S = 15.
LIFT_LEAD_MM = 2.
# Preview convention: Quest forward -> robot +X, right -> -Y, up -> +Z.
PREVIEW_BASIS = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])


class HandTargetRejected(ValueError):
    """A new clutch anchor is allowed after a rejected hand target and confirmed stop."""


class LocalIKBlocked(HandTargetRejected):
    """This direction is blocked on the measured joint branch."""


class TrackingSpaceChanged(ValueError):
    """The previous hand-to-base transform can no longer be used."""


class BaseJogLimit(ValueError):
    """The next J1 step would cross a joint or Cartesian boundary."""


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


@dataclass
class Config:
    basis: np.ndarray
    translation_scale: float
    max_translation_mm: float
    max_rotation_deg: float
    workspace_min: np.ndarray | None
    workspace_max: np.ndarray | None
    tool_index: int | None
    max_joint_speed_deg_s: float
    servo_validated: bool
    calibrated: bool
    calibration_stream_id: str | None
    calibration_reference_space: str | None
    rotation_scale: float = 1.
    rotation_only_joint_speed_deg_s: float = 3.
    rotation_only_scale: float = 1.
    workspace_axes: str = "XYZ"
    continuous_wrist: bool = False
    max_hand_frame_jump_mm: float | None = None

    adaptive_tracking: bool = False
    adaptive_max_joint_speed_deg_s: float = 9.
    velocity_following: bool = False
    trial_wrist_speed: bool = False
    pose_filter: bool = False
    tracking_controller: str = "current"
    qp_speed_deg_s: float = 20.

    def workspace_coordinates(self, xyz):
        if self.workspace_axes == "RZ":
            return np.array([math.hypot(xyz[0], xyz[1]), xyz[2]])
        return np.asarray(xyz)

    def clip_hand_xyz(self, xyz, anchor):
        if self.workspace_min is None:
            return xyz, ""
        lo, hi = self.workspace_min, self.workspace_max
        margin = np.minimum(1., (hi - lo) / 4.)
        origin = self.workspace_coordinates(anchor)
        values = self.workspace_coordinates(xyz)
        bounded = np.clip(values, np.minimum(lo + margin, origin), np.maximum(hi - margin, origin))
        axes = "/".join(a for a, v, b in zip(self.workspace_axes, values, bounded) if v != b)
        if not axes:
            return xyz, ""
        if self.workspace_axes == "XYZ":
            return bounded, axes
        # Preserve azimuth when projecting onto the radial boundary. A target
        # on the axis itself has no azimuth, so use the clutch anchor's bearing.
        bearing = xyz[:2] if values[0] > 0. else anchor[:2]
        theta = math.atan2(bearing[1], bearing[0])
        # Projection out of the inner hole can lengthen the chord. Limit its
        # angle so the result also stays within the per-clutch displacement.
        if origin[0] > 0 and bounded[0] > 0:
            headroom = self.max_translation_mm**2 - np.dot(bounded - origin, bounded - origin)
            sine_half = math.sqrt(max(0., headroom) / (4 * origin[0] * bounded[0]))
            max_angle = 2 * math.asin(min(1., sine_half))
            start_angle = math.atan2(anchor[1], anchor[0])
            delta_angle = math.remainder(theta - start_angle, math.tau)
            theta = start_angle + np.clip(delta_angle, -max_angle, max_angle)
        return np.array([bounded[0] * math.cos(theta), bounded[0] * math.sin(theta), bounded[1]]), axes

    def intermediate_xyz(self, start, end, fraction):
        if self.workspace_axes == "XYZ":
            return start + fraction * (end - start)
        r0, z0 = self.workspace_coordinates(start)
        r1, z1 = self.workspace_coordinates(end)
        r = r0 + fraction * (r1 - r0)
        theta0 = math.atan2(start[1], start[0])
        turn = math.remainder(math.atan2(end[1], end[0]) - theta0, math.tau)
        theta = theta0 + fraction * turn
        return np.array([r * math.cos(theta), r * math.sin(theta), z0 + fraction * (z1 - z0)])

    def check_workspace(self, xyz, *, hand_target=False):
        if not np.isfinite(xyz).all():
            raise ValueError("TCP 坐标包含非有限值。")
        if self.workspace_min is None:
            return
        values = self.workspace_coordinates(xyz)
        exceeded = [f"{a}={v:.3f} mm，范围 [{lo:g}, {hi:g}]"
                    for a, v, lo, hi in zip(self.workspace_axes, values, self.workspace_min, self.workspace_max)
                    if v < lo - 1e-8 or v > hi + 1e-8]
        if exceeded:
            error = HandTargetRejected if hand_target else ValueError
            raise error("TCP 超出工作空间：" + "，".join(exceeded))


def load_config(path, live=False):
    data = json.loads(Path(path).read_text())
    measured = data["quest_to_base_rotation"]
    basis = PREVIEW_BASIS.copy() if measured is None else np.asarray(measured, dtype=float)
    if (basis.shape != (3, 3) or not np.isfinite(basis).all()
            or not np.allclose(basis @ basis.T, np.eye(3), atol=1e-5)
            or not np.isclose(np.linalg.det(basis), 1, atol=1e-5)):
        raise ValueError("quest_to_base_rotation 必须为右手系的 3×3 旋转矩阵。")
    lower = data["workspace_min_mm"]
    upper = data["workspace_max_mm"]
    axes = data.get("workspace_axes", "XYZ")
    if axes not in ("XYZ", "RZ"):
        raise ValueError("工作空间坐标须为 XYZ 或 RZ（水平半径、高度）。")
    continuous_wrist = data.get("continuous_wrist", False)
    if type(continuous_wrist) is not bool:
        raise ValueError("continuous_wrist 必须是布尔值。")
    if (lower is None) != (upper is None):
        raise ValueError("工作空间需同时提供最小及最大 XYZ。")
    if lower is not None:
        lower, upper = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
        if (lower.shape != (len(axes),) or upper.shape != (len(axes),)
                or not np.isfinite(lower).all() or not np.isfinite(upper).all()
                or np.any(lower >= upper) or (axes == "RZ" and lower[0] < 0)):
            raise ValueError("工作空间上下界无效。")
    values = [float(data[name]) for name in (
        "translation_scale", "max_translation_mm", "max_rotation_deg", "max_joint_speed_deg_s"
    )]
    if not all(math.isfinite(v) and v > 0 for v in values):
        raise ValueError("比例、位移、姿态和关节速度限值必须为正的有限数。")
    if values[0] > 10 or values[1] > 180 or values[2] > 120 or values[3] > 10:
        raise ValueError("平移比例或单次运动上限超出范围（10 倍、180 mm、120°、10°/s）。")
    frame_jump = data.get("max_hand_frame_jump_mm")
    if frame_jump is not None and (type(frame_jump) not in (int, float) or not math.isfinite(frame_jump) or frame_jump <= 0):
        raise ValueError("相邻手柄采样位移限值必须为正的有限数。")
    rotation_scale = float(data.get("rotation_scale", 1.))
    if not 0 < rotation_scale <= 8:
        raise ValueError("普通转腕比例 rotation_scale 需大于 0 且不超过 8。")
    rotation_only_scale = float(data.get("rotation_only_scale", min(1., rotation_scale)))
    if not 0 < rotation_only_scale <= 8:
        raise ValueError("定点转腕比例 rotation_only_scale 需大于 0 且不超过 8。")
    rotation_speed = float(data.get("rotation_only_joint_speed_deg_s", values[3]))
    if not 0 < rotation_speed <= 10:
        raise ValueError("定点转腕关节限速需大于 0 且不超过 10°/s。")
    tool = data["tool_index"]
    if tool is not None and (type(tool) is not int or not 0 <= tool <= 9):
        raise ValueError("tool_index 必须是当前已标定工具的索引。")
    adaptive = data.get("adaptive_tracking", False)
    velocity_following = data.get("velocity_following", False)
    if type(adaptive) is not bool or type(velocity_following) is not bool:
        raise ValueError("adaptive_tracking 和 velocity_following 须为布尔值。")
    base_speed = max(values[3], rotation_speed)
    adaptive_max = data.get("adaptive_max_joint_speed_deg_s", max(9., base_speed))
    if (type(adaptive_max) not in (float, int) or not math.isfinite(adaptive_max)
            or not base_speed <= adaptive_max <= 20.):
        raise ValueError("自适应关节限速须介于两种基础限速的较大值和 20°/s 之间。")
    config = Config(basis, *values[:3], lower, upper, tool, values[3],
                    data.get("servo_validated") is True, measured is not None,
                    data.get("calibration_stream_id"), data.get("calibration_reference_space"),
                    rotation_scale=rotation_scale, rotation_only_joint_speed_deg_s=rotation_speed,
                    rotation_only_scale=rotation_only_scale, workspace_axes=axes, continuous_wrist=continuous_wrist,
                    max_hand_frame_jump_mm=frame_jump, adaptive_tracking=adaptive, pose_filter=adaptive,
                    adaptive_max_joint_speed_deg_s=adaptive_max, velocity_following=velocity_following)
    config.tracking_controller = data.get("tracking_controller", "current")
    if config.tracking_controller not in ("current", "qp", "qp-baseline"):
        raise ValueError("tracking_controller 须为 current、qp 或 qp-baseline。")
    config.qp_speed_deg_s = data.get("qp_speed_deg_s", adaptive_max)
    if (type(config.qp_speed_deg_s) not in (float, int)
            or not base_speed <= config.qp_speed_deg_s <= 30.):
        raise ValueError("QP 限速须介于基础限速和 30°/s 之间。")
    if live:
        missing = []
        if (not config.calibrated or not config.calibration_stream_id
                or not isinstance(config.calibration_stream_id, str)
                or config.calibration_reference_space not in ("local", "local-floor")):
            missing.append("当前 Quest 的方向标定（--sweep --save）")
        if lower is None:
            missing.append(f"已核准的基座工作区 workspace_min_mm、workspace_max_mm（{axes}，毫米）")
        if tool is None:
            missing.append("已核准的控制器工具号 tool_index")
        if not config.servo_validated:
            missing.append("松扳机及追踪丢失后的实机停稳验证 servo_validated")
        if missing:
            raise ValueError("启动前检查，尚缺以下配置\n  - " + "\n  - ".join(missing))
    return config


def check_hand_input(snapshot, strict=False):
    """Return the usable right input, or the reason it cannot drive tracking."""
    if not isinstance(snapshot, dict) or not snapshot.get("connected"):
        return None, "等待 Quest 数据，请在头显浏览器点「进入透视 AR」。"
    received = snapshot.get("received_monotonic")
    if received is not None:
        age = time.monotonic() - received
    else:
        if strict:
            return None, "手柄数据缺少接收时间。"
        age = snapshot.get("age_s")
    if age is None or not 0 <= age <= MAX_INPUT_AGE_S:
        return None, "手柄数据过期，请保持 AR 页面在前台。"
    frame = snapshot.get("frame")
    if not validate_frame(frame):
        return None, "Quest 已连接，等待有效的 WebXR 追踪帧。"
    hand = frame["hands"]["right"]
    if hand is None:
        return None, "头显在传帧，右手柄尚未被追踪。请拿起右手柄并移入头显视野。"
    if strict and not any(p.startswith(("meta-quest-touch", "oculus-touch")) for p in hand["profiles"]):
        if "meta-fixed-hand" in hand["profiles"] or "generic-hand-select" in hand["profiles"]:
            return None, "当前是裸手追踪。请拿起右侧 Touch 手柄，轻晃唤醒，松开扳机和 A/B。"
        return None, f"右手输入尚未识别为 Touch 手柄（{', '.join(hand['profiles']) or '未知设备'}）。"
    if len(hand["buttons"]) < 6:
        return None, "右手柄按钮数据不完整。"
    if hand.get("emulated_position") is True or (strict and (
            hand.get("emulated_position") is not False or frame.get("head_emulated_position") is not False)):
        return None, "请让头显和右手柄恢复实际位置追踪。"
    if hand.get("mapping") not in ((None, "xr-standard") if not strict else ("xr-standard",)):
        return None, "右手柄未提供 xr-standard 按键映射。"
    if strict and snapshot.get("stream_id") is None:
        return None, "WebXR 暂未提供追踪会话标识。"
    return hand, ""


def fresh_hand(snapshot, strict=False):
    return check_hand_input(snapshot, strict)[0]


def stick_command(hand):
    """Return the selected jog axis and signed rate fraction. Ignore diagonals."""
    axes = hand["axes"]
    if hand.get("mapping") != "xr-standard" or len(axes) < 4 or not all(-1 <= a <= 1 for a in axes[2:4]):
        return None, 0.
    x, y = axes[2:4]
    largest = max(abs(x), abs(y))
    if largest <= STICK_DEADZONE:
        return "center", 0.
    if min(abs(x), abs(y)) >= .8 * largest:
        return "diagonal", 0.
    axis, value = ("base", x) if abs(x) > abs(y) else ("lift", y)
    return axis, -math.copysign((largest - STICK_DEADZONE) / (1. - STICK_DEADZONE), value)


def base_buttons_free(hand):
    buttons = hand["buttons"]
    return (not buttons[0]["pressed"] and buttons[0]["value"] <= .3
            and not any(buttons[i]["pressed"] for i in (1, 4, 5)))


def trigger_active(button, *, following):
    return button["pressed"] and (button["value"] > .3 if following else button["value"] >= .6)


def trigger_release_reason(button):
    return f"右扳机结束跟踪（pressed={button['pressed']}，value={button['value']:.2f}）"


@dataclass
class Action:
    kind: str
    target: np.ndarray | None = None
    opening: int | None = None
    reason: str = ""
    j1_speed: float = 0.  # signed degrees/second
    z_speed: float = 0.   # signed mm/second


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


class TeleopPlanner:
    """Map a clutched Quest pose to a relative Cartesian target in the base frame."""
    def __init__(self, config, strict=False, *, rotation_only=False):
        self.config, self.strict = config, strict
        self.force_rotation_only = rotation_only
        self.control_epoch = None
        self.stream = None
        self.last_seq = None
        self.neutral_seen = False
        self.stick_ready = False
        self.jog_axis = None
        self.jog_direction = 0
        self.lift_pose = None
        self.anchor = None
        self.rotation_only = False
        self.previous_ab = (False, False)
        self.preview_fallback = False

    @property
    def engaged(self):
        return self.anchor is not None or self.jog_axis is not None

    def reset(self, reason, kind="lost"):
        self.anchor = None
        self.neutral_seen = False
        self.stick_ready = False
        self.jog_axis = None
        self.lift_pose = None
        self.previous_ab = (False, False)
        return Action(kind, reason=reason)

    def lift_step(self, fraction, feedback):
        # Integrate Z only. Keep XY and orientation from the measured jog start.
        pose = self.lift_pose
        measured = pose[2] if feedback is None else feedback["ToolVectorActual"][2]
        speed = fraction * LIFT_SPEED_MM_S
        next_z = np.clip(pose[2] + speed * PERIOD_S, measured - LIFT_LEAD_MM, measured + LIFT_LEAD_MM)
        if self.config.workspace_min is not None:
            lo, hi = self.config.workspace_min[-1], self.config.workspace_max[-1]
            inset = min(1., (hi - lo) / 4.)
            if (speed < 0 and measured <= lo + inset + .03) or (speed > 0 and measured >= hi - inset - .03):
                return self.reset(f"已到升降边界，Z {measured:.1f} mm。回中后可反向拨动。", "reclutch")
            next_z = np.clip(next_z, min(measured, lo + inset), max(measured, hi - inset))
        pose[2] = next_z
        return Action("lift", target=pose.copy(), z_speed=speed)

    def update(self, snapshot, get_tcp, *, feedback=None):
        epoch = (snapshot or {}).get("control_epoch")
        interrupted = self.control_epoch is not None and epoch != self.control_epoch
        self.control_epoch = epoch
        if interrupted and self.engaged:
            return self.reset("手柄操作已中断，请松开按键并将摇杆回中。", "release")
        hand, reason = check_hand_input(snapshot, self.strict)
        if hand is None:
            return self.reset(f"{reason} 恢复后先松开扳机及 A/B，并将摇杆回中。")
        frame = snapshot["frame"]
        seq = frame["seq"]
        stale_basis = self.config.calibration_stream_id is not None and (
            snapshot.get("stream_id") != self.config.calibration_stream_id
            or frame["reference_space"] != self.config.calibration_reference_space
        )
        if stale_basis and self.strict:
            return self.reset("Quest 追踪坐标系会话已更换，请重新标定方向。")
        if stale_basis and not self.preview_fallback:
            print("预览使用假定方向：前移 → +X，右移 → −Y，上移 → +Z。已保存的方向属于另一追踪会话。", flush=True)
        self.preview_fallback = stale_basis
        basis = PREVIEW_BASIS if stale_basis else self.config.basis
        stream = (snapshot.get("stream_id"), frame["reference_space"])
        if stream != self.stream or (self.last_seq is not None and seq < self.last_seq):
            was_engaged = self.engaged
            action = self.reset("追踪会话已变化，请松开扳机。")
            self.stream = stream
            self.last_seq = None
            if was_engaged:
                return action
        if seq == self.last_seq:
            return Action("idle")
        self.last_seq = seq
        buttons = hand["buttons"]
        trigger = trigger_active(buttons[0], following=self.anchor is not None)
        released = buttons[0]["value"] <= 0.3 and not buttons[0]["pressed"]
        ab = (buttons[4]["pressed"], buttons[5]["pressed"])
        a_edge = ab[0] and not self.previous_ab[0] and not ab[1]
        b_edge = ab[1] and not self.previous_ab[1] and not ab[0]
        self.previous_ab = ab
        axis, fraction = (None, 0.) if self.force_rotation_only else stick_command(hand)
        centered = axis in (None, "center")
        free = base_buttons_free(hand)
        if axis is None or not free:
            self.stick_ready = False
        elif axis == "center":
            self.stick_ready = True
        if not self.neutral_seen:
            if released and not any(ab) and centered:
                self.neutral_seen = True
            return Action("idle", reason="先释放扳机与 A/B，并将摇杆回中。")
        if self.jog_axis is not None and (not free or axis != self.jog_axis or fraction * self.jog_direction <= 0):
            return self.reset("摇杆点动结束，松开按键并将摇杆回中。", kind="release")
        if self.stick_ready and axis in ("base", "lift") and self.anchor is None:
            if self.jog_axis is None:
                tcp = get_tcp()  # Capture the idle joints and TCP before either jog.
                self.jog_axis = axis
                self.jog_direction = math.copysign(1., fraction)
                if axis == "lift":
                    self.lift_pose = np.array(tcp, dtype=float, copy=True)
                    feedback = None  # Captured after the loop's feedback sample.
            if axis == "lift":
                return self.lift_step(fraction, feedback)
            return Action("base", j1_speed=fraction * self.config.max_joint_speed_deg_s)
        position = np.asarray(hand["pose"]["position"], dtype=float)
        rotation = quaternion_matrix(hand["pose"]["orientation"])
        if not trigger:
            was_engaged = self.engaged
            self.anchor = None
            if was_engaged:
                self.neutral_seen = released and not any(ab)
                return Action("release", reason=trigger_release_reason(buttons[0]))
            if released and centered and (a_edge or b_edge):
                return Action("gripper", opening=1000 if b_edge else 0)
            return Action("idle")
        if self.anchor is None:
            tcp = np.asarray(get_tcp(), dtype=float)
            self.config.check_workspace(tcp[:3])
            self.anchor = (rotation, tcp)
            if self.config.pose_filter:
                self.filter = HandPoseFilter(position, rotation, frame["time_ms"], self.config.adaptive_tracking)
            self.previous_hand_position = position
            self.previous_hand_rotation = rotation
            self.command_xyz = tcp[:3].copy()
            self.command_rotation = rpy_matrix(tcp[3:])
            self.clutch_xyz = tcp[:3].copy()
            self.rotation_only = self.force_rotation_only or (buttons[1]["pressed"] and buttons[1]["value"] >= .6)
            return Action("engage", reason="定点转腕，TCP 的 XYZ 目标已锁定。" if self.rotation_only else "平移与转腕跟随。")
        r0, tcp0 = self.anchor
        hand_step = np.zeros(3) if self.rotation_only else basis @ (position - self.previous_hand_position) * 1000
        continuous = self.config.continuous_wrist
        rotation_ref = self.previous_hand_rotation if continuous else r0
        delta_rotation = basis @ rotation @ rotation_ref.T @ basis.T
        angle = rotation_angle(delta_rotation)
        hand_limit = self.config.max_hand_frame_jump_mm
        if hand_limit is None:
            hand_limit = self.config.max_translation_mm / min(self.config.translation_scale, 1.)
        frame_delta = np.linalg.norm(hand_step)
        self.previous_hand_position = position
        if frame_delta > hand_limit + 1e-9:
            return self.reset(f"相邻手柄采样位置跳变 {frame_delta:.1f} mm，请松开扳机重新对齐。", kind="reclutch")
        gain = self.config.rotation_only_scale if self.rotation_only else self.config.rotation_scale
        if continuous and (angle * gain >= 179.99 or angle > self.config.max_rotation_deg):
            return self.reset(f"相邻手柄采样朝向跳变 {angle:.1f}°，请松开扳机重新对齐。", kind="reclutch")
        if not continuous and angle > self.config.max_rotation_deg + 1e-9:
            return self.reset(f"手腕转角 {angle:.1f}/{self.config.max_rotation_deg:g}°，请松开扳机重新对齐。", kind="reclutch")
        if self.config.pose_filter:
            try:
                translation_step, rotation_step = self.filter.update(position, rotation, frame["time_ms"])
            except HandTargetRejected as exc:
                return self.reset(str(exc), kind="reclutch")
            if not self.rotation_only:
                hand_step = basis @ translation_step * 1000
            relative = rotation_step if continuous else self.filter.rotation @ r0.T
            delta_rotation = basis @ relative @ basis.T
            angle = rotation_angle(delta_rotation)
        limits = []
        # Discard displacement clipped at the workspace/clutch boundary so a
        # reversal starts moving the target back on the very next sample.
        offset = self.command_xyz - self.clutch_xyz + hand_step * self.config.translation_scale
        distance = np.linalg.norm(offset)
        if distance > self.config.max_translation_mm:
            offset *= self.config.max_translation_mm / distance
            limits.append("已到单次平移上限")
        if not continuous and angle * gain > self.config.max_rotation_deg:
            gain = self.config.max_rotation_deg / angle
            limits.append("已到单次转腕上限")
        orientation_ref = self.command_rotation if continuous else rpy_matrix(tcp0[3:])
        tool_rotation = scaled_rotation(delta_rotation, gain) @ orientation_ref
        self.previous_hand_rotation = rotation
        target = np.r_[self.clutch_xyz + offset, matrix_rpy(tool_rotation, tcp0[3:])]
        if continuous:
            self.command_rotation = rpy_matrix(target[3:])
        target[:3], clipped = self.config.clip_hand_xyz(target[:3], self.clutch_xyz)
        self.command_xyz = target[:3].copy()
        if clipped:
            limits.append("工作区限幅 " + clipped)
        return Action("pose", target=target, reason="，".join(limits))


@asynccontextmanager
async def webxr_channel(url, channel, tls):
    parts = urlsplit(url)
    uri = f"wss://{parts.netloc}/ws/{channel}?{parts.query}"
    endpoint = f"{parts.netloc}/ws/{channel}"
    for attempt in range(2):
        try:
            ws = await connect(uri, origin=f"https://{parts.netloc}", ssl=tls, proxy=None,
                               open_timeout=4, close_timeout=.5, max_queue=2)
            break
        except (asyncio.TimeoutError, TimeoutError) as exc:
            if attempt:
                raise ConnectionError(f"WebXR {endpoint} 连续两次握手超时。请检查电脑上的接收服务。") from exc
            print(f"WebXR {endpoint} 首次握手超时，重新连接一次。", flush=True)
            await asyncio.sleep(.2)
        except (OSError, WebSocketException) as exc:
            raise ConnectionError(f"WebXR {endpoint} 建立连接失败：{exc}") from exc
    try:
        yield ws
    finally:
        await ws.close()


class InputReceiver:
    """Keep only the latest monitor frame so delayed commands aren't queued."""
    def __init__(self, url, cert):
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.query or not parts.hostname:
            raise ValueError("请使用 HTTPS 电脑监视器完整网址。")
        self.url = url
        self.context = ssl.create_default_context(cafile=str(cert))
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self.receive, daemon=True)
        self.last = None
        self.error = None
        self.hud = None
        self.previous_sample = None

    def accept_snapshot(self, snapshot):
        at = time.monotonic()
        hand = fresh_hand(snapshot, strict=True)
        previous = self.previous_sample
        self.previous_sample = None
        if hand is not None:
            frame = snapshot["frame"]
            stream = (snapshot.get("stream_id"), frame["reference_space"], snapshot.get("control_epoch"))
            position = np.asarray(hand["pose"]["position"])
            if previous is not None and previous[0] == stream and frame["seq"] > previous[1]:
                dt = (frame["time_ms"] - previous[2]) / 1000.
                if 0 < dt <= MAX_INPUT_AGE_S:
                    snapshot["hand_velocity_m_s"] = ((position - previous[3]) / dt).tolist()
            self.previous_sample = (stream, frame["seq"], frame["time_ms"], position)
        self.last = (at, snapshot)
        if capture.active:
            capture.emit("quest", frame=snapshot.get("frame"))

    async def read_snapshots(self):
        async with webxr_channel(self.url, "teleop", self.context) as ws:
            # The service sends a snapshot even if the headset is asleep.
            try:
                first = await asyncio.wait_for(ws.recv(), 3)
            except asyncio.TimeoutError as exc:
                raise ConnectionError("WebXR /ws/teleop 握手成功，未收到服务的首个状态包。") from exc
            self.accept_snapshot(json.loads(first))
            self.ready.set()
            while not self.stop.is_set():
                try:
                    message = await asyncio.wait_for(ws.recv(), .1)
                except asyncio.TimeoutError:
                    continue
                self.accept_snapshot(json.loads(message))
                hud = self.hud
                if hud is not None:
                    stream, text, issued = hud
                    if time.monotonic() - issued < 1:
                        await ws.send(json.dumps({"stream_id": stream, "hud": text}))

    def receive(self):
        try:
            asyncio.run(self.read_snapshots())
        except (OSError, ValueError, WebSocketException) as exc:
            self.error = exc
        finally:
            self.ready.set()

    def latest(self):
        if self.error:
            raise ConnectionError(f"WebXR 接收中断：{self.error}")
        if self.last is None:
            return None
        at, value = self.last
        if time.monotonic() - at > MAX_INPUT_AGE_S:
            return None
        if value.get("received_monotonic") is None and value.get("age_s") is not None:
            value = dict(value, age_s=value["age_s"] + time.monotonic() - at)
        return value

    def __enter__(self):
        self.thread.start()
        try:
            self.ready.wait()
            if self.error is not None:
                raise ConnectionError(f"WebXR 接收启动失败：{self.error}") from self.error
        except BaseException:
            self.stop.set()
            self.thread.join(timeout=1)
            raise
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=2)


class RobotFeedback:
    """Publish only advancing samples from the V4 feedback socket."""
    def __init__(self, ip):
        self.ip = ip
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.receive, daemon=True)
        self.last = None
        self.error = None

    def receive(self):
        try:
            with socket.create_connection((self.ip, FEEDBACK_PORT), timeout=2) as conn:
                conn.settimeout(0.5)
                previous = None
                while not self.stop.is_set():
                    frame = parse_frame(receive_frame(conn))
                    stamp = int(frame["TimeStamp"])
                    if previous is not None:
                        if stamp < previous:
                            raise ValueError("V4 反馈时间戳回退。")
                        if stamp > previous:
                            self.last = (time.monotonic(), frame)
                            if capture.active:
                                capture.emit("state", device=stamp, q=frame["QActual"], dq=frame["QDActual"],
                                             tcp=frame["ToolVectorActual"], mode=int(frame["RobotMode"]))
                        elif self.last is not None:
                            # Observe flag changes even on duplicates, but do not renew freshness.
                            self.last = (self.last[0], frame)
                    previous = stamp
        except (OSError, ValueError) as exc:
            self.error = exc

    def latest(self):
        if self.error is not None:
            raise ConnectionError(f"机械臂反馈中断：{self.error}")
        last = self.last
        if last is None or time.monotonic() - last[0] > MAX_FEEDBACK_AGE_S:
            raise ValueError("机械臂反馈未就绪或过期。")
        return last[1]

    def __enter__(self):
        self.thread.start()
        deadline = time.monotonic() + 3
        while self.last is None and self.error is None and time.monotonic() < deadline:
            time.sleep(0.02)
        try:
            self.latest()
        except (OSError, ValueError):
            self.stop.set()
            self.thread.join(timeout=1)
            raise
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=1)


def numbers(values):
    return ",".join(f"{x:.6f}" for x in values)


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


class TeleopDashboard(Dashboard):
    """Share the single V4 command socket with the PGC position adapter."""
    # Stop is sent immediately. Only its matching reply gets a longer window.
    stop_reply_timeout_s = 2.

    def allows_command(self, command):
        return (super().allows_command(command)
                or command == "ModbusCreate(127.0.0.1,60000,1,1)"
                or command.startswith(("ModbusClose(", "GetHoldRegs(", "SetHoldRegs(")))


class NovaBackend:
    """Local kinematics on V4 feedback, plus operator-started live control."""
    def __init__(self, ip, stack, config, live):
        self.ip = ip
        self.config, self.live = config, live
        self.feedback = stack.enter_context(RobotFeedback(ip))
        self.robot = None
        self.sent_motion = False
        self.last_joint = None
        self.last_wrist_error = None
        self.tool = config.tool_index
        frame = self.feedback.latest()
        if self.tool is None:
            self.tool = int(frame["Tool"])
        self.kinematics = Nova2Kinematics(frame["ToolValue"], LIMITS)
        self.check_ready(idle=live)
        self.verify_model(frame)
        if live:
            self.robot = TeleopDashboard(ip)
            stack.callback(self.robot.close)
            self.robot.require_idle()

    def snapshot(self):
        # The shared gripper adapter consumes these six status fields.
        frame = self.check_ready(idle=True)
        return {key: frame[field] for key, field in (
            ("robot_mode", "RobotMode"), ("error_status", "ErrorStatus"),
            ("running_status", "RunningStatus"), ("drag_status", "DragStatus"),
            ("jog_status", "JogStatusCR"), ("run_queued_cmd", "RunQueuedCmd"))}

    def command(self, port, command):
        if not self.live or port != 29999:
            raise ValueError("仅实机模式允许访问 V4 Dashboard 29999。")
        reply = self.robot.sendRecvMsg(command)
        return reply.split("{", 1)[1].split("}", 1)[0].strip()

    def check_ready(self, idle=False):
        frame = self.feedback.latest()
        bits = safety_bits(frame["SafetyState"])
        flags = ("ErrorStatus", "DragStatus", "JogStatusCR", "CollisionState")
        if self.live and (int(frame["RobotMode"]) not in ((5,) if idle else (5, 7))
                          or not frame["EnableStatus"] or any(frame[f] for f in flags)
                          or any(bits[k] for k in ("estop_reported", "system_estop_reported",
                                                   "user_estop_reported", "protective_stop_reported"))
                          or (idle and (frame["RunningStatus"] or frame["RunQueuedCmd"]))):
            raise ValueError("机械臂未处于允许本次遥操的状态。")
        if int(frame["User"]) != 0 or int(frame["Tool"]) != self.tool:
            raise ValueError("请核对当前控制器的 User=0 及已标定 TCP 工具索引。")
        if not np.allclose(frame["ToolValue"], self.kinematics.tool, atol=1e-4):
            raise ValueError("当前工具坐标参数已变化，请重新核对。")
        self.config.check_workspace(frame["ToolVectorActual"][:3])
        return frame

    def verify_model(self, frame):
        actual = frame["ToolVectorActual"]
        position, rotation = self.kinematics.forward(frame["QActual"])
        position_error = float(np.linalg.norm(position - actual[:3]))
        angle_error = rotation_angle(rotation @ rpy_matrix(actual[3:]).T)
        if position_error > 1 or angle_error > 1:
            raise ValueError(f"本地模型与实测 TCP 不一致：{position_error:.3f} mm，{angle_error:.3f}°。")
        return position_error, angle_error

    def get_tcp(self):
        frame = self.check_ready(idle=self.live)
        tcp = frame["ToolVectorActual"].copy()
        self.verify_model(frame)
        # This controller's feedback quaternion was verified as WXYZ.
        if self.live:
            q = np.asarray(frame["ActualQuaternion"], dtype=float)
            if not np.isfinite(q).all() or not 0.95 <= np.linalg.norm(q) <= 1.05:
                raise ValueError("TCP 姿态反馈无效。")
            r = rpy_matrix(tcp[3:])
            if rotation_angle(r @ quaternion_matrix(q[[1,2,3,0]]).T) > 3:
                raise ValueError("姿态四元数与 Rx/Ry/Rz 约定不一致，需核实固件。")
        self.config.check_workspace(tcp[:3])
        self.previous_step = np.zeros(6)
        self.previous_acceleration = np.zeros(6)
        self.last_joint = frame["QActual"].copy()
        self.last_wrist_error = None
        self.qp_envelope = None
        self.last_qp_was_brake = False
        self.qp_previous_feedback = None
        return tcp

    def solve(self, pose, *, rotation_only=False, hand_velocity=None):
        frame = self.check_ready()
        actual = frame["QActual"]
        self.verify_model(frame)
        self.config.check_workspace(pose[:3], hand_target=True)
        current = frame["ToolVectorActual"]
        distance = np.linalg.norm(pose[:3] - current[:3])
        current_rot = rpy_matrix(current[3:])
        relative = rpy_matrix(pose[3:]) @ current_rot.T
        if self.config.continuous_wrist:
            error = wrist_error_vector(relative, self.last_wrist_error)
            self.last_wrist_error = error
        else:
            if rotation_angle(relative) >= 179.99:
                raise HandTargetRejected("目标与实测朝向接近相反，转动方向有歧义。")
            error = rotation_vector(relative)
        angle = math.degrees(np.linalg.norm(error))
        position_fraction = min(1., 2. / max(distance, 1e-12))
        angle_fraction = min(1., 3. / max(angle, 1e-12))
        self.local_ik_step_mm = None
        self.local_ik_backtracks = None
        if hand_velocity is not None and not rotation_only:
            direction = (pose[:3] - current[:3]) / max(distance, 1e-12)
            # Feed forward motion toward the current target. When the hand
            # stops, the position error still produces a bounded approach.
            feedforward = max(0., float(np.dot(hand_velocity, direction)))
            tcp_speed = min(TRACKING_TCP_SPEED_MM_S, 2.5 * distance + feedforward)
            gap = 0. if self.last_joint is None else np.max(np.abs(self.last_joint - actual))
            headroom = np.clip((.9 - gap) / .35, 0., 1.)
            if self.config.workspace_min is not None:
                xyz = self.config.workspace_coordinates(current[:3])
                clearance = np.minimum(xyz - self.config.workspace_min, self.config.workspace_max - xyz)
                headroom = min(headroom, np.clip(np.min(clearance) / 15., 0., 1.))
            budget = TRACKING_LOOKAHEAD_S * tcp_speed
            budget = min(budget, 2. + max(0., budget - 2.) * headroom)
            path_length = distance
            if self.config.workspace_axes == "RZ":
                start_rz = self.config.workspace_coordinates(current[:3])
                end_rz = self.config.workspace_coordinates(pose[:3])
                turn = math.atan2(pose[1], pose[0]) - math.atan2(current[1], current[0])
                arc = max(start_rz[0], end_rz[0]) * math.remainder(turn, math.tau)
                path_length = math.hypot(*np.subtract(end_rz, start_rz), arc)
            position_fraction = min(1., budget / max(path_length, 1e-12))
        elif hand_velocity is None:
            position_fraction = angle_fraction = min(position_fraction, angle_fraction)
        # The reserve is directional: allow a joint already inside it to retreat.
        boundary = np.maximum(np.abs(actual), np.asarray(LIMITS) - JOINT_RESERVE_DEG)
        for attempt in range(4):
            full_target = position_fraction == angle_fraction == 1.
            if full_target:
                local_pose = pose.copy()
            else:
                local_rot = rotation_from_vector(error * angle_fraction) @ current_rot
                xyz = self.config.intermediate_xyz(current[:3], pose[:3], position_fraction)
                local_pose = np.r_[xyz, matrix_rpy(local_rot, current[3:])]
            if rotation_only:
                local_pose[:3] = pose[:3]
            try:
                local = self.kinematics.inverse(local_pose, actual, max_iterations=18, joint_bounds_deg=boundary)
            except IKConvergenceError:
                position_fraction *= .5
                angle_fraction *= .5
                continue
            if not np.isfinite(local).all() or np.any(np.abs(local) > np.asarray(LIMITS) + 1e-9):
                raise ValueError(f"逆解关节无效或超出机械行程：[{numbers(local)}]。")
            step = np.max(np.abs(local - actual))
            if (step <= MAX_LOCAL_IK_DEG and (full_target or step > 1e-7)
                    and np.all(np.abs(local) <= boundary + 1e-9)):
                self.local_ik_step_mm = float(np.linalg.norm(local_pose[:3] - current[:3]))
                self.local_ik_backtracks = attempt
                return local
            position_fraction *= .5
            angle_fraction *= .5
        remaining = np.asarray(LIMITS) - np.abs(actual)
        axis = int(np.argmin(remaining))
        raise LocalIKBlocked(f"当前方向未找到可执行的局部步长。最近行程端为 J{axis+1}，"
                             f"实测 {actual[axis]:.2f}°，余量 {remaining[axis]:.2f}°。")

    def check_timeout_brake(self, goal, frame, pin_target):
        actual = frame["QActual"]
        command = self.last_joint
        velocity = (goal - command) / PERIOD_S
        gap = command - actual
        limits = np.asarray(LIMITS)
        direction = np.sign(velocity)
        clearance = np.minimum(.95 - direction * gap, limits - direction * command)
        cap = discrete_braking_speed(clearance, PERIOD_S, ADAPTIVE_ACCEL_DEG_S2 * PERIOD_S)
        if (not np.isfinite(goal).all() or np.any(np.abs(gap) > 1.)
                or np.any(np.abs(goal - actual) > 1.) or np.any(np.abs(goal) > limits)
                or np.any(np.abs(velocity) > np.minimum(cap, self.config.qp_speed_deg_s) + 1e-9)):
            raise HandTargetRejected("超时减速候选超出关节或反馈制动余量")
        position, _ = self.kinematics.forward(goal)
        self.config.check_workspace(position)
        if pin_target is not None:
            origin, _ = self.kinematics.forward(actual)
            predicted = frame["ToolVectorActual"][:3] + position - origin
            if not np.linalg.norm(predicted - pin_target) <= QP_PIN_TOLERANCE_MM:
                raise HandTargetRejected("超时减速候选超出定点转腕容差")

    def solve_tracking_qp(self, pose, pose_filter, *, rotation_only, clipped):
        started = time.perf_counter()
        stages = {}
        brake = None
        stage, stage_start = "feedback_check", started
        self.qp_diagnostics = {"status": "started", "stage_ms": stages,
                               "budget_ms": QP_BUDGET_S * 1000.}
        self.local_ik_step_mm = self.local_ik_backtracks = None
        try:
            frame = self.check_ready()
            self.verify_model(frame)
            self.config.check_workspace(pose[:3], hand_target=True)
            actual = frame["QActual"]
            current = frame["ToolVectorActual"]
            command = self.last_joint
            stamp = int(frame["TimeStamp"])
            self.qp_diagnostics["solve_feedback_stamp"] = stamp
            enhanced = self.config.tracking_controller == "qp"
            measured_velocity = None
            if not enhanced and self.qp_previous_feedback is not None:
                previous_stamp, previous_actual = self.qp_previous_feedback
                dt = (stamp - previous_stamp) / 1000.
                if 0.005 <= dt <= 0.060:
                    measured_velocity = (actual - previous_actual) / dt
            if not enhanced:
                self.qp_previous_feedback = stamp, actual.copy()
            at = time.perf_counter()
            stages[stage] = (at - stage_start) * 1000.
            stage, stage_start = "kinematics_jacobian", at
            position, _, jacobian = self.kinematics.forward_with_jacobian(actual)
            at = time.perf_counter()
            stages[stage] = (at - stage_start) * 1000.
            stage, stage_start = "tracking_reference", at
            relative = rpy_matrix(pose[3:]) @ rpy_matrix(current[3:]).T
            if self.config.continuous_wrist:
                angle_error = wrist_error_vector(relative, self.last_wrist_error)
                self.last_wrist_error = angle_error
            else:
                angle_error = rotation_vector(relative)
            basis = self.config.basis
            linear = basis @ pose_filter.linear_velocity * (1000. * self.config.translation_scale)
            rotation_scale = self.config.rotation_only_scale if rotation_only else self.config.rotation_scale
            angular = basis @ pose_filter.angular_velocity * rotation_scale
            # Fade out tracker noise at hand rest. Cut feedforward on any
            # sample where the planner discarded displacement on that channel.
            linear *= np.clip((np.linalg.norm(linear) - 5.) / 10., 0., 1.)
            angular *= np.clip((np.linalg.norm(angular) - .035) / .07, 0., 1.)
            if rotation_only or "平移上限" in clipped or "工作区限幅" in clipped:
                linear[:] = 0.
            if "转腕上限" in clipped:
                angular[:] = 0.
            error = pose[:3] - current[:3]
            direction = None
            catchup = 0.
            if enhanced and not rotation_only:
                xyz_rate, direction, catchup = translation_reference(linear, error)
            else:
                xyz_rate = linear + (8. if rotation_only else 2.5) * error
            if enhanced:
                angular_remaining = np.linalg.norm(angle_error)
                if np.dot(angle_error, angular) < 0. and np.linalg.norm(angular) > .1:
                    angular_remaining = 0.
                catchup = max(catchup, np.clip((math.degrees(angular_remaining) - 2.) / 25., 0., 1.))
            xyz_rate = bounded_vector(xyz_rate, TRACKING_TCP_SPEED_MM_S)

            if self.config.workspace_min is not None:
                # Reserve room to brake in the direction of the boundary.
                xyz = self.config.workspace_coordinates(position)
                if self.config.workspace_axes == "RZ":
                    radial = np.r_[position[:2] / max(xyz[0], 1e-9), 0.]
                    axes = np.array([radial, [0., 0., 1.]])
                else:
                    axes = np.eye(3)
                rate = axes @ xyz_rate
                low = np.minimum(0., (self.config.workspace_min - xyz + .5) / .12)
                high = np.maximum(0., (self.config.workspace_max - xyz - .5) / .12)
                xyz_rate += axes.T @ (np.clip(rate, low, high) - rate)
            twist = np.r_[xyz_rate, bounded_vector(angular + 3. * angle_error, math.radians(90.))]
            base = (self.config.rotation_only_joint_speed_deg_s if rotation_only
                    else self.config.max_joint_speed_deg_s)
            ceiling = self.config.qp_speed_deg_s if enhanced else self.config.adaptive_max_joint_speed_deg_s
            activity = pose_filter.activity[1] if rotation_only else max(pose_filter.activity)
            requested = base + (ceiling - base) * max(activity, catchup)
            at = time.perf_counter()
            stages[stage] = (at - stage_start) * 1000.
            stage, stage_start = "qp_solve", at
            if enhanced and not self.last_qp_was_brake:
                delta = ADAPTIVE_ACCEL_DEG_S2 * PERIOD_S ** 2
                brake = command + (self.previous_step - np.clip(self.previous_step, -delta, delta))
            if enhanced and self.last_qp_was_brake:
                requested = min(requested, base)
            speed, diagnostics = tracking_step(
                jacobian, twist, self.previous_step / PERIOD_S, self.previous_acceleration,
                command, actual, np.asarray(LIMITS), period=PERIOD_S, max_speed=ceiling,
                requested_speed=requested, max_accel=ADAPTIVE_ACCEL_DEG_S2,
                jerk_scale=TRACKING_JERK_DEG_S3, rotation_only=rotation_only,
                deadline=started + QP_BUDGET_S, measured_velocity=measured_velocity, direction=direction,
                previous_envelope=self.qp_envelope if enhanced else None, reserve_braking=enhanced)
            at = time.perf_counter()
            stages[stage] = (at - stage_start) * 1000.
            stage, stage_start = "candidate_tcp_check", at
            self.qp_diagnostics.update(diagnostics, requested_speed_deg_s=float(requested),
                                       catchup_fraction=float(catchup), hard_limit_deg_s=ceiling)
            goal = command + speed * PERIOD_S
            candidate, _ = self.kinematics.forward(goal)
            self.config.check_workspace(candidate)
            if rotation_only:
                predicted = current[:3] + candidate - position
                self.qp_diagnostics["predicted_pin_error_mm"] = float(np.linalg.norm(predicted - pose[:3]))
                if np.linalg.norm(predicted - pose[:3]) > QP_PIN_TOLERANCE_MM:
                    raise TrackingQPError("定点转腕候选位置漂移超过 2 mm")
            if time.perf_counter() - started >= QP_BUDGET_S:
                raise TrackingQPTimeout("QP 控制计算超时")
            self.qp_diagnostics["status"] = "solved"
            return goal
        except (ValueError, np.linalg.LinAlgError) as exc:
            if isinstance(exc, TrackingQPTimeout) and brake is not None:
                pin = pose[:3].tolist() if rotation_only else None
                try:
                    self.check_timeout_brake(brake, frame, pin)
                except ValueError as invalid:
                    self.qp_diagnostics.update(status="rejected", reason=str(invalid))
                    raise HandTargetRejected(str(invalid)) from invalid
                # Discard diagnostics of the unsent normal candidate.
                self.qp_diagnostics = {"status": "timeout_brake", "reason": str(exc),
                                       "stage_ms": stages, "budget_ms": QP_BUDGET_S * 1000.,
                                       "solve_feedback_stamp": stamp, "pin_target": pin,
                                       "requested_speed_deg_s": float(np.max(np.abs(brake-command)) / PERIOD_S)}
                return brake
            if isinstance(exc, TrackingQPError):
                self.qp_diagnostics.update(exc.diagnostics)
            self.qp_diagnostics.update(status="rejected", reason=str(exc))
            raise HandTargetRejected(f"QP 跟随停止：{exc}") from exc
        finally:
            at = time.perf_counter()
            stages[stage] = (at - stage_start) * 1000.
            self.qp_diagnostics["compute_ms"] = (at - started) * 1000.

    def send_tracking_qp(self, goal, still_active, *, deadline):
        started = time.perf_counter()
        try:
            frame = self.check_ready()
            self.qp_diagnostics["send_feedback_stamp"] = int(frame["TimeStamp"])
            braking = self.qp_diagnostics.get("status") == "timeout_brake"
            if braking:
                try:
                    self.check_timeout_brake(goal, frame, self.qp_diagnostics["pin_target"])
                except ValueError as exc:
                    self.qp_diagnostics.update(status="rejected", reason=str(exc))
                    raise HandTargetRejected(str(exc)) from exc
            if not still_active():
                return False
            excess_gap = np.any(np.abs(goal - frame["QActual"]) > 1. + 1e-9)
            excess_joint = np.any(np.abs(goal) > np.asarray(LIMITS) + 1e-9)
        finally:
            self.qp_diagnostics.setdefault("stage_ms", {})["pre_send_check"] = (time.perf_counter() - started) * 1000.
        movement = goal - self.last_joint
        remaining = deadline - time.monotonic()
        self.qp_diagnostics["send_deadline_remaining_ms"] = remaining * 1000.
        if excess_gap or excess_joint or remaining <= 0.:
            reason = ("发送前反馈差超过 1°" if excess_gap else
                      "发送前目标超出关节行程" if excess_joint else "超出本周期发送截止")
            self.qp_diagnostics.update(status="rejected", reason=reason)
            raise HandTargetRejected(reason)
        self.sent_motion = True
        sent_ns = time.monotonic_ns()
        self.robot.ServoJ(*goal, t=PERIOD_S)
        if capture.active:
            capture.emit("action", t=sent_ns, q=goal.copy(), dq=movement / PERIOD_S,
                         ack_ns=time.monotonic_ns())
        self.last_qp_was_brake = braking
        if braking:
            self.qp_envelope = None
        if "preferred_lower_deg_s" in self.qp_diagnostics:
            self.qp_envelope = (np.asarray(self.qp_diagnostics["preferred_lower_deg_s"]),
                                np.asarray(self.qp_diagnostics["preferred_upper_deg_s"]))
        self.qp_diagnostics["sent_velocity_deg_s"] = (movement / PERIOD_S).tolist()
        self.last_speed_limit = self.qp_diagnostics["requested_speed_deg_s"]
        self.last_motion_limits = ["timeout_brake" if braking else "qp"]
        self.previous_acceleration = (movement - self.previous_step) / PERIOD_S ** 2
        self.previous_step = movement
        self.last_joint = goal
        return True

    def base_target(self, speed):
        frame = self.check_ready()
        self.verify_model(frame)
        actual = frame["QActual"]
        if not math.isfinite(speed) or abs(speed) > self.config.max_joint_speed_deg_s:
            raise ValueError("J1 摇杆速度无效。")
        start = self.last_joint if self.live else actual
        goal = start.copy()
        goal[0] += speed * PERIOD_S
        limit = max(abs(actual[0]), LIMITS[0] - JOINT_RESERVE_DEG)
        if abs(goal[0]) > limit or abs(goal[0]) > LIMITS[0]:
            raise BaseJogLimit(f"J1 接近关节行程端，实测 {actual[0]:.2f}°。")
        if self.config.workspace_min is not None:
            measured = self.config.workspace_coordinates(frame["ToolVectorActual"][:3])
            model_xyz, _ = self.kinematics.forward(actual)
            goal_xyz, _ = self.kinematics.forward(goal)
            # Check both the model and displacement from measured TCP. Near a
            # face allow retreat but do not consume the last 1 mm of clearance.
            lo, hi = self.config.workspace_min, self.config.workspace_max
            margin = np.minimum(1., (hi - lo) / 4.)
            goal_values = self.config.workspace_coordinates(goal_xyz)
            projected = measured + (goal_values - self.config.workspace_coordinates(model_xyz))
            if (np.any(goal_values < lo - 1e-8) or np.any(goal_values > hi + 1e-8)
                    or np.any(projected < np.minimum(measured, lo + margin) - 1e-8)
                    or np.any(projected > np.maximum(measured, hi - margin) + 1e-8)):
                raise BaseJogLimit(f"J1 点动到达 TCP 工作区边界，实测 J1 {actual[0]:.2f}°。")
        return goal

    def servo(self, ik, still_active, *, rotation_only=False, hand_activity=None):
        frame = self.check_ready()
        actual = frame["QActual"]
        if self.last_joint is None:
            self.last_joint = actual.copy()
        if np.max(np.abs(self.last_joint - actual)) > 1:
            raise ValueError("实测关节与上一跟踪目标偏差过大。")
        delta = ik - self.last_joint
        speed = self.config.rotation_only_joint_speed_deg_s if rotation_only else self.config.max_joint_speed_deg_s
        limiting = []
        if hand_activity is not None:
            # Reserve feedback headroom and reduce boost near the joint and TCP boundaries.
            gap = np.max(np.abs(self.last_joint - actual))
            headroom = np.clip((.9 - gap) / .35, 0., 1.)
            joint_margin = np.min(np.asarray(LIMITS) - np.abs(actual))
            room = np.clip((joint_margin - JOINT_RESERVE_DEG) / 5., 0., 1.)
            if self.config.workspace_min is not None:
                xyz = self.config.workspace_coordinates(frame["ToolVectorActual"][:3])
                clearance = np.minimum(xyz - self.config.workspace_min, self.config.workspace_max - xyz)
                room = min(room, np.clip(np.min(clearance) / 15., 0., 1.))
            ceiling = (TRIAL_WRIST_SPEED_DEG_S if rotation_only and self.config.trial_wrist_speed
                       else self.config.adaptive_max_joint_speed_deg_s)
            speed += (ceiling - speed) * hand_activity * min(headroom, room)
            if headroom < 1.:
                limiting.append("feedback_headroom")
            if room < 1.:
                limiting.append("workspace_or_joint_margin")
        step = speed * PERIOD_S
        largest_delta = max(np.max(np.abs(delta)), 1e-12)
        movement = delta * min(1., step / largest_delta)
        if step < largest_delta:
            limiting.append("joint_speed_budget")
        if hand_activity is not None:
            # Replan only the next tick of a 60 ms local interpolation.
            desired = delta * min(.5, step / largest_delta)
            blended = .5 * self.previous_step + .5 * desired
            change = ADAPTIVE_ACCEL_DEG_S2 * PERIOD_S ** 2
            smoothed = np.clip(blended, self.previous_step - change, self.previous_step + change)
            if np.any(smoothed != blended):
                limiting.append("acceleration")
            if self.config.velocity_following:
                jerk_step = TRACKING_JERK_DEG_S3 * PERIOD_S ** 3
                accel_step = np.clip(self.previous_acceleration * PERIOD_S ** 2, -change, change)
                next_step = self.previous_step + np.clip(smoothed - self.previous_step,
                                                         accel_step - jerk_step, accel_step + jerk_step)
                if np.any(np.abs(next_step - smoothed) > 1e-10):
                    limiting.append("jerk")
                smoothed = next_step
            movement = np.clip(smoothed, np.minimum(0., movement), np.maximum(0., movement))
            if np.any(movement != smoothed):
                limiting.append("reversal_or_target_bound")
            guarded = np.clip(self.last_joint + movement, actual - 1., actual + 1.) - self.last_joint
            if np.any(np.abs(guarded - movement) > 1e-10):
                limiting.append("feedback_guard")
            movement = guarded
        goal = self.last_joint + movement
        if np.any(np.abs(goal) > LIMITS):
            raise ValueError("限速后的关节目标越界。")
        position, _ = self.kinematics.forward(goal)
        self.config.check_workspace(position)
        if not self.live:
            return False
        self.check_ready()
        if not still_active():
            return False
        # Mark motion as possible before sending, including lost acknowledgements.
        self.sent_motion = True
        sent_ns = time.monotonic_ns()
        self.robot.ServoJ(*goal, t=PERIOD_S)
        if capture.active:
            capture.emit("action", t=sent_ns, q=goal.copy(), dq=movement / PERIOD_S,
                         ack_ns=time.monotonic_ns())
        self.last_speed_limit = speed
        self.last_motion_limits = limiting
        if hand_activity is not None and self.config.velocity_following:
            self.previous_acceleration = (movement - self.previous_step) / PERIOD_S ** 2
        self.previous_step = movement.copy()
        self.last_joint = goal
        return True

    def wait_for_standstill(self):
        stable = None
        frame = None
        deadline = time.monotonic() + 2
        while time.monotonic() < deadline:
            frame = self.feedback.latest()
            mode = int(frame["RobotMode"])
            running, queued = int(frame["RunningStatus"]), int(frame["RunQueuedCmd"])
            speed = np.max(np.abs(frame["QDActual"]))
            if mode in (4, 5, 9) and not running and not queued and speed <= .2:
                stamp = int(frame["TimeStamp"])
                if stable is None:
                    stable = stamp
                elif stamp - stable >= 200:
                    return
            else:
                stable = None
            time.sleep(PERIOD_S)
        if frame is None:
            raise ValueError("2 秒内未取得反馈帧。")
        raise ValueError(f"2 秒内未取得连续停稳反馈，末帧模式 {mode}，运行 {running}，"
                         f"排队 {queued}，最大关节速度 {speed:.3f}°/s。")

    def stop_and_observe(self, reason):
        if not self.live or not self.sent_motion:
            return
        # Attempt once per active motion, including a lost ServoJ acknowledgement.
        self.sent_motion = False
        command_error = None
        try:
            self.robot.Stop()
        except (OSError, ValueError, DashboardRejected) as exc:
            command_error = f"29999 Stop() 未获确认（{exc}）"
            print(f"触发停止：{reason}。{command_error}。请现场确认，若仍在动请立即急停。正在读取 30004 反馈。", flush=True)
        try:
            self.wait_for_standstill()
        except (OSError, ValueError) as exc:
            status = command_error or "29999 Stop() 已应答"
            raise ValueError(f"触发原因：{reason}。{status}，30004 未确认停稳（{exc}）。请使用现场停止措施。") from exc
        if command_error:
            raise ValueError(f"触发原因：{reason}。{command_error}。30004 已观察到连续停稳，本次遥操已结束。")
        self.last_joint = None
        self.previous_step = np.zeros(6)
        self.previous_acceleration = np.zeros(6)
        self.last_wrist_error = None
        self.qp_envelope = None
        self.last_qp_was_brake = False
        self.qp_previous_feedback = None
        print(f"触发停止：{reason}。29999 Stop() 已应答，30004 已观察到连续停稳。", flush=True)


def print_action(action, ik=None, *, origin=None, feedback=None):
    if action.kind == "pose":
        text = "TCP 目标 mm/deg " + numbers(action.target)
        if action.reason:
            text += "  " + action.reason
        if ik is not None:
            text += "  局部 IK deg " + numbers(ik)
        if origin is not None:
            origin_rot_t = rpy_matrix(origin[3:]).T
            target_angle = rotation_angle(rpy_matrix(action.target[3:]) @ origin_rot_t)
            text += "  目标 ΔXYZ mm " + numbers(action.target[:3] - origin[:3])
            text += f"  目标转角 {target_angle:.1f}°"
            if feedback is not None:
                measured = feedback["ToolVectorActual"]
                actual_angle = rotation_angle(rpy_matrix(measured[3:]) @ origin_rot_t)
                text += "  实测 ΔXYZ mm " + numbers(measured[:3] - origin[:3])
                text += f"  实测转角 {actual_angle:.1f}°"
    elif action.kind == "base":
        text = f"摇杆点动 J1，请求速度 {action.j1_speed:+.2f}°/s"
        if ik is not None:
            text += f"，本步目标 {ik[0]:.3f}°"
        if feedback is not None:
            text += f"，实测 J1 {feedback['QActual'][0]:.3f}°"
    elif action.kind == "lift":
        text = f"定姿升降 {action.z_speed:+.1f} mm/s，目标 Z {action.target[2]:.1f} mm"
        if feedback is not None:
            text += f"，实测 Z {feedback['ToolVectorActual'][2]:.1f} mm"
    elif action.kind == "gripper":
        text = action.reason or "夹爪点动请求：" + ("逐步张开" if action.opening else "逐步闭合")
    else:
        text = {"engage": "扳机按下：" + action.reason,
                "release": action.reason or "扳机释放：结束跟踪",
                "lost": action.reason}.get(action.kind, action.reason)
    print(text, flush=True)


def run_loop(receiver, planner, backend=None, diagnostics=None):
    live = backend is not None and backend.live
    print("等待右手柄；松开全部按键后按住扳机跟踪，松扳机后 A 闭合、B 张开。", flush=True)
    print("定点转腕：按住食指扳机即可，松开结束。" if planner.force_rotation_only else
          f"松开按键，右摇杆左拨 J1+、右拨 J1−，回中停止，满杆 {planner.config.max_joint_speed_deg_s:g}°/s。"
          f"向前推升高、向后拉降低，保持当前夹爪朝向，满杆 {LIFT_SPEED_MM_S:g} mm/s。"
          "定点转腕：先握住中指侧握键，再按住食指扳机。", flush=True)
    previous_kind = None
    previous_print = 0.
    was_engaged = False
    next_tick = time.monotonic()
    exit_reason = "遥操退出"
    snapshot = None
    confirmed_reason = ""

    def status(text):
        if live:
            if capture.active:
                text += " | " + capture.active.hud()
            receiver.hud = (planner.config.calibration_stream_id, text[:300], time.monotonic())

    def stop(reason):
        nonlocal confirmed_reason
        if not backend.sent_motion:
            status(reason)
            return
        capture.emit("stop", reason=reason)
        status("停止确认中：" + reason)
        if diagnostics:
            diagnostics.record(event="stop_requested", reason=reason)
        try:
            backend.stop_and_observe(reason)
        except Exception as exc:
            status(str(exc))
            capture.emit("fault", reason=str(exc))
            if diagnostics:
                diagnostics.record(event="stop_error", reason=str(exc))
            raise
        capture.emit("standstill", reason=reason)
        confirmed_reason = "已停稳。" + reason
        status(confirmed_reason)
        if diagnostics:
            diagnostics.record(event="standstill_confirmed", reason=reason)

    try:
        while True:
            now = time.monotonic()
            feedback = backend.check_ready() if backend and (live or diagnostics or planner.jog_axis == "lift") else None
            snapshot = receiver.latest()
            adopted_at = time.monotonic()
            tracked = live and fresh_hand(snapshot, strict=True) is not None
            if tracked:
                if (snapshot["stream_id"] != planner.config.calibration_stream_id
                        or snapshot["frame"]["reference_space"] != planner.config.calibration_reference_space):
                    raise TrackingSpaceChanged("Quest 追踪空间已重置，需要重新对齐。")
            get_tcp = backend.get_tcp if backend else lambda: preview_origin(planner.config)
            ik = None
            sent = None
            qp_tick = False
            qp_finished_at = None
            input_block_reason = None
            input_epoch_before = planner.control_epoch
            latest = snapshot
            try:
                action = planner.update(snapshot, get_tcp, feedback=feedback)
                if action.kind == "base" and backend:
                    ik = backend.base_target(action.j1_speed)
                if action.kind == "lift" and backend:
                    ik = backend.solve(action.target)
                if (action.kind == "pose" and backend
                        and planner.config.tracking_controller in ("qp", "qp-baseline")):
                    qp_tick = True
                    ik = backend.solve_tracking_qp(action.target, planner.filter,
                                                   rotation_only=planner.rotation_only, clipped=action.reason)
                elif action.kind == "pose" and backend:
                    solve_options = {"rotation_only": planner.rotation_only}
                    if planner.config.adaptive_tracking and planner.config.velocity_following:
                        solve_options["hand_velocity"] = (
                            planner.config.basis @ planner.filter.linear_velocity
                            * (1000. * planner.config.translation_scale))
                    ik = backend.solve(action.target, **solve_options)
            except LocalIKBlocked as exc:
                if planner.jog_axis == "lift":
                    action = planner.reset(f"{exc} 请将摇杆回中，再反向拨动或调整姿态。", "reclutch")
                else:
                    action = planner.reset(f"{exc} 松开扳机，重新按下后再移动。", "reclutch")
            except BaseJogLimit as exc:
                action = planner.reset(f"{exc} 将摇杆回中后可向反方向拨动。", kind="reclutch")
            except HandTargetRejected as exc:
                if qp_tick:
                    qp_finished_at = time.monotonic()
                instruction = "请将摇杆回中。" if planner.jog_axis else "请松开右扳机，再按住重新对齐。"
                action = planner.reset(f"{exc} {instruction}", kind="reclutch")
            if live and tracked and was_engaged and action.kind == "lost":
                raise ValueError(action.reason)
            if action.kind in ("release", "reclutch", "lost", "blocked") and live and backend.sent_motion:
                stop(action.reason or "右手扳机释放")
                if action.kind == "release":
                    planner.reset("机械臂已停稳，松开按键后继续。")
            was_engaged = planner.engaged
            if action.kind in ("pose", "base", "lift") and live:
                jogging = action.kind in ("base", "lift")
                original_epoch = snapshot.get("control_epoch")
                original_stream = snapshot["stream_id"]
                def still_active():
                    nonlocal latest
                    latest = receiver.latest()
                    hand = fresh_hand(latest, True)
                    if (hand is None or latest.get("control_epoch") != original_epoch or latest["stream_id"] != original_stream
                            or latest["frame"]["reference_space"] != snapshot["frame"]["reference_space"]
                            or latest["frame"]["seq"] < snapshot["frame"]["seq"]):
                        return False
                    if jogging:
                        axis, fraction = stick_command(hand)
                        return (base_buttons_free(hand) and axis == action.kind
                                and fraction * planner.jog_direction > 0)
                    return trigger_active(hand["buttons"][0], following=True)
                options = {"rotation_only": not jogging and planner.rotation_only}
                if not jogging and planner.config.adaptive_tracking:
                    activity = planner.filter.activity
                    options["hand_activity"] = float(activity[1] if planner.rotation_only else max(activity))
                try:
                    if qp_tick:
                        accepted = backend.send_tracking_qp(ik, still_active, deadline=now + PERIOD_S)
                        qp_finished_at = time.monotonic()
                    else:
                        accepted = backend.servo(ik, still_active, **options)
                except HandTargetRejected as exc:
                    if qp_tick:
                        qp_finished_at = time.monotonic()
                    action = planner.reset(f"{exc}。请松开扳机后重新对齐。", kind="reclutch")
                    stop(action.reason)
                    was_engaged = False
                    accepted = None
                if accepted is False:
                    hand, reason = check_hand_input(latest, True)
                    input_block_reason = reason or (
                        "手柄控制会话已中断" if latest.get("control_epoch") != original_epoch else None)
                    if hand is None:
                        action = planner.reset(f"求解期间右手柄追踪失效。{reason} 恢复后先松开扳机及 A/B。")
                    elif (latest["stream_id"] != original_stream
                          or latest["frame"]["reference_space"] != snapshot["frame"]["reference_space"]):
                        raise TrackingSpaceChanged("求解期间 Quest 追踪空间已重置，需要重新对齐。")
                    elif latest["frame"]["seq"] < snapshot["frame"]["seq"]:
                        action = planner.reset("求解期间手柄帧序号回退，松开按键并将摇杆回中。")
                    elif jogging:
                        action = planner.reset("摇杆或按键已变化，松开按键并将摇杆回中。", kind="release")
                    else:
                        action = planner.reset("求解期间" + trigger_release_reason(hand["buttons"][0]), kind="release")
                    input_block_reason = input_block_reason or action.reason
                    stop(action.reason)
                    was_engaged = False
                elif accepted:
                    sent = backend.last_joint
            elif action.kind == "gripper" and live:
                status("夹爪逐步张开中" if action.opening else "夹爪逐步闭合中")
                # Gripper and arm commands share one V4 Dashboard connection.
                backend.check_ready(idle=True)
                from_index, other_index = (5, 4) if action.opening == 1000 else (4, 5)
                original_epoch = snapshot.get("control_epoch")
                original_stream = snapshot["stream_id"]
                original_seq = snapshot["frame"]["seq"]
                def grip_held():
                    latest = receiver.latest()
                    hand = fresh_hand(latest, True)
                    return (hand is not None and latest.get("control_epoch") == original_epoch and latest["stream_id"] == original_stream
                            and latest["frame"]["reference_space"] == snapshot["frame"]["reference_space"]
                            and latest["frame"]["seq"] >= original_seq
                            and not hand["buttons"][0]["pressed"]
                            and hand["buttons"][0]["value"] <= 0.3
                            and (planner.force_rotation_only or stick_command(hand)[0] in (None, "center"))
                            and hand["buttons"][from_index]["pressed"]
                            and not hand["buttons"][other_index]["pressed"])
                try:
                    with tool_session(backend) as gripper:
                        result = gripper.move_while_held(opening=bool(action.opening), still_active=grip_held)
                except GripperCalibrationError as exc:
                    result = f"夹爪点动未启动。{exc}"
                action.reason = f"{result} 松开按键、摇杆回中后可继续遥操。"
                planner.reset(action.reason)
                confirmed_reason = action.reason
                status(action.reason)
            if action.kind in ("pose", "engage", "base", "lift"):
                confirmed_reason = ""
            if action.kind in ("pose", "engage"):
                status(action.reason or ("定点转腕中" if planner.rotation_only else "位姿跟随中"))
            elif action.kind in ("base", "lift"):
                status("底座点动中" if action.kind == "base" else "升降点动中")
            elif action.kind == "idle" and not planner.engaged:
                status(("已停稳，就绪" if confirmed_reason else "就绪") if planner.neutral_seen
                       else confirmed_reason or "等待释放按键、摇杆回中")
            elif action.kind in ("lost", "reclutch") and not was_engaged:
                status(confirmed_reason if action.kind == "reclutch" and confirmed_reason else action.reason)
            if capture.active:
                capture.emit("mode", mode=action.kind)
                capture.active.buttons(snapshot if tracked else None)
            if diagnostics:
                frame = (snapshot or {}).get("frame") or {}
                hand = (frame.get("hands") or {}).get("right") or {}
                latest_frame = (latest or {}).get("frame") or {}
                latest_hand = (latest_frame.get("hands") or {}).get("right") or {}
                buttons = latest_hand.get("buttons") or ()
                trigger = buttons[0] if buttons else {}
                if input_block_reason is None and input_epoch_before is not None and input_epoch_before != planner.control_epoch:
                    input_block_reason = "手柄控制会话已中断"
                if input_block_reason is None and action.kind == "lost":
                    input_block_reason = action.reason
                def values(arr):
                    return None if arr is None else np.asarray(arr).tolist()
                diagnostics.record(pose_filter=planner.config.pose_filter, seq=frame.get("seq"), stream=(snapshot or {}).get("stream_id"),
                    quest_time_ms=frame.get("time_ms"), quest_buffered_bytes=frame.get("buffered_bytes"),
                    received_monotonic=(snapshot or {}).get("received_monotonic"),
                    adopted_monotonic=adopted_at, hand_velocity_m_s=(snapshot or {}).get("hand_velocity_m_s"),
                    control_epoch=planner.control_epoch, trigger_seq=latest_frame.get("seq"),
                    trigger_pressed=trigger.get("pressed"), trigger_value=trigger.get("value"),
                    input_block_reason=input_block_reason,
                    reference_space=frame.get("reference_space"), rotation_only=planner.rotation_only,
                    action=action.kind, reason=action.reason, hand_pose=hand.get("pose"),
                    target_tcp=values(action.target), ik_deg=values(ik), sent_joint_deg=values(sent),
                    actual_tcp=values(feedback["ToolVectorActual"]) if feedback is not None else None,
                    joint_speed_limit_deg_s=backend.last_speed_limit if sent is not None else None,
                    motion_limits=backend.last_motion_limits if sent is not None else None,
                    local_ik_step_mm=backend.local_ik_step_mm if ik is not None and action.kind == "pose" else None,
                    local_ik_backtracks=backend.local_ik_backtracks if ik is not None and action.kind == "pose" else None,
                    actual_joint_deg=values(feedback["QActual"]) if feedback is not None else None,
                    feedback_stamp=int(feedback["TimeStamp"]) if feedback is not None else None,
                    tracking_qp=backend.qp_diagnostics if qp_tick else None,
                    control_compute_ms=(qp_finished_at - now) * 1000. if qp_finished_at is not None else None)
            if action.kind != "idle" and (action.kind != previous_kind
                                           or (action.kind in ("pose", "base", "lift") and now-previous_print >= 0.4)
                                           or action.kind == "gripper"):
                origin = planner.anchor[1] if action.kind == "pose" else None
                print_action(action, ik, origin=origin, feedback=feedback)
                previous_print = now
            if action.kind != "idle":
                previous_kind = action.kind
            next_tick = max(next_tick + PERIOD_S, time.monotonic())
            time.sleep(max(0., next_tick-time.monotonic()))
    except BaseException as exc:
        exit_reason = "操作者中断" if isinstance(exc, KeyboardInterrupt) else str(exc) or type(exc).__name__
        raise
    finally:
        if live and backend.sent_motion:
            stop(exit_reason)
        if capture.active:
            capture.emit("fault", reason=exit_reason)


def preview_origin(config):
    xyz = (np.zeros(3) if config.workspace_min is None else
           (config.workspace_min + config.workspace_max) / 2)
    if xyz.size == 2:
        xyz = np.array([xyz[0], 0., xyz[1]])
    return np.r_[xyz, np.zeros(3)]


def run_live_session(ip, receiver, config, notify, *, rotation_only, diagnostics=None):
    from nova2_teleop_calibrate import prepare_live_tracking
    while True:
        receiver.hud = None
        config = prepare_live_tracking(config, receiver, notify)
        print("右手柄与方向已就绪，正在核对 Nova 2 实机反馈与控制连接。", flush=True)
        planner = TeleopPlanner(config, strict=True, rotation_only=rotation_only)
        with ExitStack() as robot_stack:
            backend = NovaBackend(ip, robot_stack, config, live=True)
            if capture.active:
                with tool_session(backend) as tool:
                    limits = tool.limits()
                    if not limits or limits[1] <= limits[0]:
                        raise ValueError("采集需要夹爪标定")
                    _, grip, actual = tool.idle_state()
                    capture.emit("grip", actual=actual, target=actual, limits=limits, status=grip)
            buttons = ("按住食指扳机定点转腕。" if rotation_only else
                       "松开按键，右摇杆前推升、后拉降，左右转底座，回中停止。按食指扳机跟随位姿，中指侧键加食指扳机定点转腕。")
            notify("实机遥操就绪。松开扳机及 A/B。" + buttons)
            print("实机遥操就绪，松开全部按键后可以跟踪。", flush=True)
            try:
                return run_loop(receiver, planner, backend, diagnostics)
            except TrackingSpaceChanged as exc:
                print(str(exc), flush=True)
        # A failed stop propagates from run_loop. Only a confirmed stop (or
        # no prior motion) can reach here, with both robot sockets now closed.
        config = replace(config, calibration_stream_id=None)


def demo(config, *, rotation_only=False):
    planner = TeleopPlanner(config, rotation_only=rotation_only)
    for seq, (x, trigger, a, b, angle, stick) in enumerate((
        (0, False, False, False, 0, 0), (0, False, False, False, 0, -.6),
        (0, False, False, False, 0, 0), (0, False, False, False, 0, 0),
        (0, False, False, False, 0, 1), (0, False, False, False, 0, 0),
        (0, False, False, False, 0, 0), (0, True, False, False, 0, 0),
        (.005, True, False, False, 5, 0), (.010, True, False, False, 10, 0),
        (.010, False, False, False, 10, 0), (.010, False, True, False, 10, 0),
        (.010, False, False, False, 10, 0), (.010, False, False, True, 10, 0),
    )):
        pose = {"position": [x, 1., -.3],
                "orientation": [0., math.sin(math.radians(angle)/2), 0., math.cos(math.radians(angle)/2)]}
        buttons = [{"pressed": flag, "touched": flag, "value": float(flag)}
                   for flag in (trigger, False, False, False, a, b)]
        frame = {"seq": seq, "time_ms": seq*20, "reference_space": "local-floor",
                 "head": pose, "hands": {"left": None, "right": {
                     "pose": pose, "buttons": buttons, "axes": [0., 0., stick, 0.],
                     "mapping": "xr-standard", "profiles": ["demo"]}}}
        action = planner.update({"connected": True, "age_s": 0., "frame": frame}, lambda: preview_origin(config))
        if action.kind != "idle":
            print_action(action)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="当前电脑监视器的完整 HTTPS 网址")
    parser.add_argument("--ip", default=ROBOT_IP)
    parser.add_argument("--cert", type=Path, help="WebXR 服务的本机证书")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--mode", choices=("preview", "robot-preview", "live"), default="preview")
    parser.add_argument("--rotation-only", action="store_true", help="只跟随手腕转动，食指扳机锁定当前 TCP 位置")
    parser.add_argument("--tracking-controller", choices=("current", "qp", "qp-baseline"),
                        help="选择改进 QP、原 QP 或原插值控制器")
    parser.add_argument("--qp-speed", type=int, choices=(20, 25, 30), help="改进 QP 的关节限速档位（°/s）")
    parser.add_argument("--legacy-following", action="store_true", help="对照试验使用原固定局部步长和关节平滑")
    parser.add_argument("--trial-30dps", action="store_true", help="将实机定点转腕的自适应关节限速提升至 30°/s")
    parser.add_argument("--pose-filter", action="store_true", help="启用 50 ms 手柄位姿低通滤波")
    parser.add_argument("--demo", action="store_true", help="离线模拟右手柄数据")
    parser.add_argument("--log", type=Path, help="新建 JSONL 诊断文件")
    parser.add_argument("--calibrate-gripper-opening", type=int, metavar="CLOSED_RAW",
                        help="逐步试开夹爪并现场确认工作张开端，参数为已确认的原始闭合位置")
    parser.add_argument("--record-dir", type=Path)
    parser.add_argument("--task", default="T001")
    parser.add_argument("--operator", default="local")
    args = parser.parse_args()
    live = args.mode == "live"
    if args.trial_30dps and (not live or not args.rotation_only or args.legacy_following or args.demo
                             or args.calibrate_gripper_opening is not None):
        parser.error("--trial-30dps 须用于新版 --mode live --rotation-only。")
    try:
        if args.calibrate_gripper_opening is not None:
            if args.demo or args.mode != "preview" or args.url:
                parser.error("独立夹爪标定不能与 --demo、实机遥操模式或 --url 一起使用。")
            if not 0 <= args.calibrate_gripper_opening < 1000:
                parser.error("原始闭合位置须在 0–999 范围内。")
            config = load_config(args.config, live=True)
            print("独立夹爪标定。请退出遥操，确认机械臂停稳、夹爪空载。", flush=True)
            with ExitStack() as stack:
                backend = NovaBackend(args.ip, stack, config, live=True)
                with tool_session(backend) as gripper:
                    gripper.calibrate_opening(args.calibrate_gripper_opening)
            return 0
        config = load_config(args.config, live and not args.demo)
        if args.tracking_controller is not None:
            config.tracking_controller = args.tracking_controller
        elif args.legacy_following or args.trial_30dps:
            config.tracking_controller = "current"
        if args.qp_speed is not None:
            if config.tracking_controller != "qp":
                parser.error("--qp-speed 仅适用于改进 QP")
            config.qp_speed_deg_s = args.qp_speed
        if config.tracking_controller in ("qp", "qp-baseline") and (
                args.legacy_following or args.trial_30dps or not config.adaptive_tracking):
            parser.error("QP 需启用 adaptive_tracking，且不能与 --legacy-following 或 --trial-30dps 同用。")
        if args.legacy_following:
            config.velocity_following = False
        if args.trial_30dps and not (config.adaptive_tracking and config.velocity_following):
            parser.error("30°/s 试验需启用 adaptive_tracking 和 velocity_following。")
        config.trial_wrist_speed = args.trial_30dps
        config.pose_filter = args.pose_filter or config.adaptive_tracking
        tracking_limit = (config.qp_speed_deg_s if config.tracking_controller == "qp"
                          else config.adaptive_max_joint_speed_deg_s)
        if config.tracking_controller in ("qp", "qp-baseline"):
            print(f"已启用约束微分 IK（QP）：30 ms 周期，自适应位姿滤波，"
                  f"控制器 {config.tracking_controller}，关节硬限速 {tracking_limit:g}°/s。")
        elif config.adaptive_tracking:
            print(f"已启用自适应位姿跟随：滤波 20–75 ms，短时插值 60 ms，快速跟随上限 {config.adaptive_max_joint_speed_deg_s:g}°/s。")
            print(f"关节指令平滑加速度设定 {ADAPTIVE_ACCEL_DEG_S2:g}°/s²。")
            if config.velocity_following:
                print(f"平移速度前馈与误差跟随已启用，局部目标速度预算 {TRACKING_TCP_SPEED_MM_S:g} mm/s，"
                      f"指令 jerk 设定 {TRACKING_JERK_DEG_S3:g}°/s³。")
            if config.trial_wrist_speed:
                print(f"定点转腕试验档已启用，关节速度上限 {TRIAL_WRIST_SPEED_DEG_S:g}°/s。")
        elif args.pose_filter:
            print("已启用手柄位姿滤波，时间常数 50 ms。")
        if args.demo:
            demo(config, rotation_only=args.rotation_only)
            return 0
        if not args.url:
            parser.error("请用 --url 指定当前监视器网址，或用 --demo 离线检查。")
        parts = urlsplit(args.url)
        if parts.scheme != "https" or not parts.hostname or not parts.query:
            raise ValueError("请直接复制完整的 https:// 监视器网址，保留 ?k= 配对码。")
        if live:
            if args.rotation_only:
                print("本次为定点转腕。按下右食指扳机时锁定法兰中心位置。", flush=True)
            else:
                print(f"三轴平移映射：手柄移动 1 cm，TCP 目标移动 {config.translation_scale:g} cm。", flush=True)
                print(f"普通转腕：手腕 10° → TCP 目标 {10*config.rotation_scale:g}°。"
                      f"普通跟随基础限速及 J1 满杆限速 {config.max_joint_speed_deg_s:g}°/s。", flush=True)
            print(f"定点转腕：手腕 10° → TCP 目标 {10*config.rotation_only_scale:g}°，"
                  f"基础关节限速 {config.rotation_only_joint_speed_deg_s:g}°/s。", flush=True)
            if config.continuous_wrist:
                print("手腕按连续转动量跟随，可跨过 180°。", flush=True)
            else:
                print(f"单次手腕及目标转角上限 {config.max_rotation_deg:g}°。", flush=True)
            if config.workspace_axes == "RZ":
                print("J1 点动覆盖基座周围各方位。R 为法兰中心到基座竖轴的水平距离。", flush=True)
            print("本次 Tool 原点工作范围（基座坐标，mm）：" + "，".join(
                f"{axis} [{lo:g}, {hi:g}]" for axis, lo, hi in
                zip(config.workspace_axes, config.workspace_min, config.workspace_max)), flush=True)
            answer = input("确认上述范围内机械臂、工具与线缆有净空，TCP 及停止行为已核对，输入 LIVE 启动 > ")
            if answer != "LIVE":
                return 0
        cert = args.cert or ROOT / ".quest_webxr_tls" / (parts.hostname.replace(".", "_") + ".crt")
        with ExitStack() as stack:
            if live:
                print(f"正在连接 Quest 追踪服务 {parts.netloc}…", flush=True)
            diagnostics = None
            if args.log:
                from nova2_diagnostics import Diagnostics
                diagnostics = Diagnostics(args.log)
                stack.callback(diagnostics.close)
                diagnostics.record(
                    event="session", schema_version=1, mode=args.mode,
                    translation_scale=config.translation_scale, rotation_scale=config.rotation_scale,
                    rotation_only_scale=config.rotation_only_scale, force_rotation_only=args.rotation_only,
                    pose_filter=config.pose_filter, adaptive_tracking=config.adaptive_tracking,
                    adaptive_max_joint_speed_deg_s=tracking_limit,
                    adaptive_accel_deg_s2=ADAPTIVE_ACCEL_DEG_S2 if config.adaptive_tracking else None,
                    velocity_following=config.velocity_following, tracking_controller=config.tracking_controller,
                    tracking_jerk_deg_s3=TRACKING_JERK_DEG_S3 if config.velocity_following else None,
                    trial_wrist_speed_deg_s=TRIAL_WRIST_SPEED_DEG_S if config.trial_wrist_speed else None,
                    pose_filter_tau_ms=None if config.adaptive_tracking else 1000 * HandPoseFilter.TIME_CONSTANT_S,
                )
            if live and args.record_dir:
                capture.active = capture.Recorder(args.record_dir, args.task, args.operator)
                stack.callback(capture.active.close)
            receiver = stack.enter_context(InputReceiver(args.url, cert))
            if live:
                from nova2_teleop_calibrate import headset_instructions
                notify = stack.enter_context(headset_instructions(args.url, cert))
                try:
                    run_live_session(args.ip, receiver, config, notify, rotation_only=args.rotation_only, diagnostics=diagnostics)
                finally:
                    receiver.hud = None
                    try:
                        notify("实机遥操已退出，请在现场确认机械臂状态。")
                    except (OSError, WebSocketException):
                        pass
                return 0
            backend = None if args.mode == "preview" else NovaBackend(args.ip, stack, config, live=False)
            if not config.calibrated:
                print("使用预览坐标方向，尚未标定 Quest 与 Nova 2 底座的旋转关系。")
            print(f"运行模式：{args.mode}", flush=True)
            run_loop(receiver, TeleopPlanner(config, rotation_only=args.rotation_only), backend, diagnostics)
    except (KeyboardInterrupt, EOFError):
        print("\n遥操程序已退出。")
    except (OSError, ValueError, DashboardRejected, WebSocketException) as exc:
        print(f"遥操结束：{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
