from nova2_feedback_v4 import safety_bits
from nova2_kinematics import IKConvergenceError
from nova2_kinematics import Nova2Kinematics
from nova2_kinematics import rotation_angle
from nova2_kinematics import rotation_vector
from nova2_kinematics import rpy_matrix
from nova2_ros2_ws.nova2_v4_dashboard import Dashboard
from nova2_ros2_ws.nova2_v4_dashboard import DashboardRejected
from nova2_tracking_qp import TrackingQPError
from nova2_tracking_qp import TrackingQPTimeout
from nova2_tracking_qp import bounded_vector
from nova2_tracking_qp import discrete_braking_speed
from nova2_tracking_qp import tracking_step
from nova2_tracking_qp import translation_reference
import math
import numpy as np
import time
from core.config import (
    ADAPTIVE_ACCEL_DEG_S2,
    BaseJogLimit,
    HandTargetRejected,
    JOINT_RESERVE_DEG,
    LIMITS,
    LocalIKBlocked,
    MAX_LOCAL_IK_DEG,
    PERIOD_S,
    QP_BUDGET_S,
    QP_PIN_TOLERANCE_MM,
    QP_RECOVERY_TICKS,
    TRACKING_JERK_DEG_S3,
    TRACKING_LOOKAHEAD_S,
    TRACKING_TCP_SPEED_MM_S,
)
from core.pose_filter import (
    matrix_rpy,
    quaternion_matrix,
    rotation_from_vector,
    wrist_error_vector,
)
from robot.feedback import (
    RobotFeedback,
)
from core.control_loop import (
    numbers,
)


class TeleopDashboard(Dashboard):
    """Share the single V4 command socket with the PGC position adapter."""
    # Drain the previous reply before Stop. Only Stop gets a longer reply window.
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
            self.robot.enable_async_ack()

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
        self.qp_recovery_ticks = 0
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
            enhanced = rotation_only or self.config.tracking_controller == "qp"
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
            if rotation_only:
                linear = np.zeros(3)
                angular = np.zeros(3)
            else:
                basis = self.config.basis
                linear = basis @ pose_filter.linear_velocity * (1000. * self.config.translation_scale)
                angular = basis @ pose_filter.angular_velocity * self.config.rotation_scale
                linear *= np.clip((np.linalg.norm(linear) - 5.) / 10., 0., 1.)
                angular *= np.clip((np.linalg.norm(angular) - .035) / .07, 0., 1.)
                if "平移上限" in clipped or "工作区限幅" in clipped:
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
            if enhanced and not rotation_only:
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
            requested = base
            if not rotation_only:
                requested += (ceiling - base) * max(max(pose_filter.activity), catchup)
            at = time.perf_counter()
            stages[stage] = (at - stage_start) * 1000.
            stage, stage_start = "qp_solve", at
            recovery = self.qp_recovery_ticks if enhanced else 0
            if enhanced and recovery != QP_RECOVERY_TICKS:
                delta = ADAPTIVE_ACCEL_DEG_S2 * PERIOD_S ** 2
                brake = command + (self.previous_step - np.clip(self.previous_step, -delta, delta))
            if recovery:
                recovery_fraction = (QP_RECOVERY_TICKS - recovery) / QP_RECOVERY_TICKS
                requested = base + recovery_fraction * (requested - base)
            speed, diagnostics = tracking_step(
                jacobian, twist, self.previous_step / PERIOD_S, self.previous_acceleration,
                command, actual, np.asarray(LIMITS), period=PERIOD_S, max_speed=ceiling,
                requested_speed=requested, max_accel=ADAPTIVE_ACCEL_DEG_S2,
                jerk_scale=TRACKING_JERK_DEG_S3, rotation_only=rotation_only,
                deadline=started + QP_BUDGET_S, measured_velocity=measured_velocity, direction=direction,
                previous_envelope=self.qp_envelope if enhanced else None, reserve_braking=enhanced,
                jerk_weight=self.config.qp_jerk_weight if enhanced else 1.)
            at = time.perf_counter()
            stages[stage] = (at - stage_start) * 1000.
            stage, stage_start = "candidate_tcp_check", at
            self.qp_diagnostics.update(diagnostics, requested_speed_deg_s=float(requested),
                                       catchup_fraction=float(catchup), hard_limit_deg_s=ceiling,
                                       recovery_ticks_remaining=recovery)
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
        remaining = deadline - time.monotonic()
        self.qp_diagnostics["send_deadline_remaining_ms"] = remaining * 1000.
        if excess_gap or excess_joint or remaining <= 0.:
            reason = ("发送前反馈差超过 1°" if excess_gap else
                      "发送前目标超出关节行程" if excess_joint else "超出本周期发送截止")
            self.qp_diagnostics.update(status="rejected", reason=reason)
            raise HandTargetRejected(reason)
        self._submit(goal)
        self._advance_qp(goal)
        return True

    def _advance_qp(self, goal):
        movement = goal - self.last_joint
        braking = self.qp_diagnostics.get("status") == "timeout_brake"
        if braking:
            self.qp_recovery_ticks = QP_RECOVERY_TICKS
            self.qp_envelope = None
        elif self.qp_diagnostics.get("recovery_ticks_remaining"):
            self.qp_recovery_ticks -= 1
        if "preferred_lower_deg_s" in self.qp_diagnostics:
            self.qp_envelope = (np.asarray(self.qp_diagnostics["preferred_lower_deg_s"]),
                                np.asarray(self.qp_diagnostics["preferred_upper_deg_s"]))
        self.qp_diagnostics["sent_velocity_deg_s"] = (movement / PERIOD_S).tolist()
        self.last_speed_limit = self.qp_diagnostics["requested_speed_deg_s"]
        self.last_motion_limits = ["timeout_brake" if braking else "qp"]
        self.previous_acceleration = (movement - self.previous_step) / PERIOD_S ** 2
        self.previous_step = movement
        self.last_joint = goal

    def base_target(self, speed, dt=PERIOD_S):
        frame = self.check_ready()
        self.verify_model(frame)
        actual = frame["QActual"]
        if not math.isfinite(speed) or abs(speed) > self.config.j1_jog_speed_deg_s:
            raise ValueError("J1 摇杆速度无效。")
        start = self.last_joint if self.live else actual
        goal = start.copy()
        if not 0. <= dt <= PERIOD_S:
            raise ValueError("J1 点动积分周期无效。")
        goal[0] += speed * dt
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

    def servo(self, ik, still_active, *, rotation_only=False, hand_activity=None, base_jog=False):
        frame = self.check_ready()
        actual = frame["QActual"]
        if self.last_joint is None:
            self.last_joint = actual.copy()
        if np.max(np.abs(self.last_joint - actual)) > 1:
            raise ValueError("实测关节与上一跟踪目标偏差过大。")
        delta = ik - self.last_joint
        speed = self.config.rotation_only_joint_speed_deg_s if rotation_only else self.config.max_joint_speed_deg_s
        if base_jog:
            speed = self.config.j1_jog_speed_deg_s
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
            ceiling = self.config.adaptive_max_joint_speed_deg_s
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
        self._submit(goal)
        self.last_speed_limit = speed
        self.last_motion_limits = limiting
        if hand_activity is not None and self.config.velocity_following:
            self.previous_acceleration = (movement - self.previous_step) / PERIOD_S ** 2
        self.previous_step = movement.copy()
        self.last_joint = goal
        return True

    def _submit(self, goal):
        if not np.isfinite(goal).all():
            raise HandTargetRejected("关节目标包含非有限值。")
        self.sent_motion = True
        self.last_servo_monotonic = time.monotonic()
        self.robot.ServoJ(*goal, t=PERIOD_S)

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
        if self.robot.pending is True:
            print("ServoJ 应答延迟，Stop 尚未发送。请立即现场确认，若仍在动请使用现场停止措施。", flush=True)
        try:
            self.robot.finish_ack()
        except (OSError, ValueError, DashboardRejected) as exc:
            command_error = f"上一条 ServoJ 应答异常（{exc}）"
        try:
            self.robot.Stop()
        except (OSError, ValueError, DashboardRejected) as exc:
            command_error = (command_error + "，" if command_error else "") + f"29999 Stop() 未获确认（{exc}）"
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
        self.qp_recovery_ticks = 0
        self.qp_previous_feedback = None
        print(f"触发停止：{reason}。29999 Stop() 已应答，30004 已观察到连续停稳。", flush=True)
