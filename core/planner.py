from dataclasses import dataclass
from nova2_kinematics import rotation_angle
from nova2_kinematics import rpy_matrix
import math
import numpy as np
import time
from core.config import (
    HandTargetRejected,
    J1_ACCEL_DEG_S2,
    LIFT_LEAD_MM,
    LIFT_SPEED_MM_S,
    PERIOD_S,
    PREVIEW_BASIS,
)
from core.pose_filter import (
    HandPoseFilter,
    matrix_rpy,
    quaternion_matrix,
    scaled_rotation,
)
from core.inputs import (
    base_buttons_free,
    stick_command,
    trigger_active,
    trigger_release_reason,
)
from core.receiver import (
    check_hand_input,
)


@dataclass
class Action:
    kind: str
    target: np.ndarray | None = None
    opening: int | None = None
    reason: str = ""
    j1_speed: float = 0.  # signed degrees/second
    j1_dt: float = PERIOD_S
    z_speed: float = 0.   # signed mm/second


class TeleopPlanner:
    """Map a clutched Quest pose to a relative Cartesian target in the base frame."""
    def __init__(self, config, strict=False, *, rotation_only=False, clock=None):
        self.clock = clock
        self.config, self.strict = config, strict
        self.force_rotation_only = rotation_only
        self.control_epoch = None
        self.stream = None
        self.last_seq = None
        self.neutral_seen = False
        self.stick_ready = False
        self.j1_velocity = 0.
        self.j1_tick = None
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
        self.j1_velocity = 0.
        self.j1_tick = None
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
        previous_epoch = self.control_epoch
        self.control_epoch = epoch
        hand, reason = check_hand_input(snapshot, self.strict)
        if interrupted and self.engaged:
            if hand is None:
                return self.reset(reason, "release")
            same_stream = self.stream == (snapshot.get("stream_id"), snapshot["frame"]["reference_space"])
            if same_stream and epoch == previous_epoch + 1:
                if self.anchor is not None and not trigger_active(hand["buttons"][0], following=True):
                    return self.reset(trigger_release_reason(hand["buttons"][0]), "release")
                if self.jog_axis and stick_command(hand)[0] == "center":
                    return self.reset("摇杆回中，点动结束。", "release")
            return self.reset("手柄操作已中断，请松开按键并将摇杆回中。", "release")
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
        if seq == self.last_seq and self.jog_axis != "base":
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
            requested = fraction * self.config.j1_jog_speed_deg_s
            now = self.clock() if self.clock else time.monotonic()
            dt = PERIOD_S if self.j1_tick is None else min(PERIOD_S, max(0., now - self.j1_tick))
            self.j1_tick = now
            change = J1_ACCEL_DEG_S2 * dt
            self.j1_velocity += float(np.clip(requested - self.j1_velocity, -change, change))
            return Action("base", j1_speed=requested, j1_dt=dt)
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
            self.rotation_only = self.force_rotation_only or (buttons[1]["pressed"] and buttons[1]["value"] >= .6)
            if self.config.pose_filter or self.rotation_only:
                self.filter = HandPoseFilter(position, rotation, frame["time_ms"], self.config.adaptive_tracking)
            self.previous_hand_position = position
            self.previous_hand_rotation = rotation
            self.command_xyz = tcp[:3].copy()
            self.command_rotation = rpy_matrix(tcp[3:])
            self.clutch_xyz = tcp[:3].copy()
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
