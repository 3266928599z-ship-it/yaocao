from dataclasses import dataclass
from pathlib import Path
import json
import math
import numpy as np


LIMITS = (360, 180, 156, 360, 360, 360)
ROOT = Path(__file__).resolve().parents[1]
PERIOD_S = 0.03
J1_ACCEL_DEG_S2 = 30.
QP_BUDGET_S = .005
QP_RECOVERY_TICKS = 3
QP_PIN_TOLERANCE_MM = 2.
ADAPTIVE_ACCEL_DEG_S2 = 120.
TRACKING_JERK_DEG_S3 = 1200.
TRACKING_LOOKAHEAD_S = .09
TRACKING_TCP_SPEED_MM_S = 100.
MAX_INPUT_AGE_S = 0.20
MAX_FEEDBACK_AGE_S = 0.15
DEFAULT_CONFIG = ROOT / "nova2_teleop_config.json"
MAX_LOCAL_IK_DEG = 10.0
JOINT_RESERVE_DEG = .5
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
    j1_jog_speed_deg_s: float = 3.
    rotation_scale: float = 1.
    rotation_only_joint_speed_deg_s: float = 3.
    rotation_only_scale: float = 1.
    workspace_axes: str = "XYZ"
    continuous_wrist: bool = False
    max_hand_frame_jump_mm: float | None = None

    adaptive_tracking: bool = False
    adaptive_max_joint_speed_deg_s: float = 9.
    velocity_following: bool = False
    pose_filter: bool = False
    tracking_controller: str = "current"
    qp_speed_deg_s: float = 20.
    qp_jerk_weight: float = 1.5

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
    jog_speed = float(data.get("j1_jog_speed_deg_s", values[3]))
    if not 0 < jog_speed <= 10:
        raise ValueError("J1 满杆限速需大于 0 且不超过 10°/s。")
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
                    j1_jog_speed_deg_s=jog_speed, rotation_scale=rotation_scale, rotation_only_joint_speed_deg_s=rotation_speed,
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
