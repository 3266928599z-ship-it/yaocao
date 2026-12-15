from enum import Enum
from robot.jobs import GripperJob
from core.planner import Action
from nova2_gripper import GripperCalibrationError
from nova2_gripper import tool_session
from nova2_kinematics import rotation_angle
from nova2_kinematics import rpy_matrix
from nova2_ros2_ws.nova2_v4_dashboard import DashboardRejected
import numpy as np
import time
from core.config import (
    BaseJogLimit,
    HandTargetRejected,
    LIFT_SPEED_MM_S,
    LocalIKBlocked,
    PERIOD_S,
    TrackingSpaceChanged,
)
from core.inputs import (
    base_buttons_free,
    stick_command,
    trigger_active,
    trigger_release_reason,
)
from core.receiver import (
    check_hand_input,
    fresh_hand,
)


def numbers(values):
    return ",".join(f"{x:.6f}" for x in values)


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


class State(str, Enum):
    WAITING = "waiting"
    READY = "ready"
    TRACKING = "tracking"
    ROTATING = "rotating"
    JOGGING = "jogging"
    GRIPPING = "gripping"
    STOPPING = "stopping"
    FAULT = "fault"


def motion_state(planner, job):
    if job is not None:
        return State.GRIPPING
    if planner.jog_axis:
        return State.JOGGING
    if planner.anchor is not None:
        return State.ROTATING if planner.rotation_only else State.TRACKING
    return State.READY if planner.neutral_seen else State.WAITING


def run_loop(receiver, planner, backend=None, diagnostics=None):
    live = backend is not None and backend.live
    print("等待右手柄；松开全部按键后按住扳机跟踪，松扳机后 A 闭合、B 张开。", flush=True)
    print("定点转腕：按住食指扳机即可，松开结束。" if planner.force_rotation_only else
          f"松开按键，右摇杆左拨 J1+、右拨 J1−，回中停止，满杆 {planner.config.j1_jog_speed_deg_s:g}°/s。"
          f"向前推升高、向后拉降低，保持当前夹爪朝向，满杆 {LIFT_SPEED_MM_S:g} mm/s。"
          "定点转腕：先握住中指侧握键，再按住食指扳机。", flush=True)
    previous_kind = None
    previous_print = 0.
    was_engaged = False
    next_tick = time.monotonic()
    exit_reason = "遥操退出"
    snapshot = None
    job = previous_tick = None
    confirmed_reason = ""

    if diagnostics:
        diagnostics.record(event="alignment", basis=planner.config.basis.tolist(),
                           stream_id=planner.config.calibration_stream_id,
                           reference_space=planner.config.calibration_reference_space,
                           rotation_only=planner.force_rotation_only)

    def status(text):
        if live:
            receiver.hud = (planner.config.calibration_stream_id, text[:300], time.monotonic())

    def stop(reason):
        nonlocal confirmed_reason
        if not backend.sent_motion:
            status(reason)
            return
        stop_started = time.monotonic()
        status("停止确认中：" + reason)
        if diagnostics:
            diagnostics.record(event="stop_requested", state=State.STOPPING, reason=reason)
        try:
            backend.stop_and_observe(reason)
        except Exception as exc:
            status(str(exc))
            if diagnostics:
                diagnostics.record(event="stop_error", state=State.FAULT, reason=str(exc))
            raise
        confirmed_reason = "已停稳。" + reason
        status(confirmed_reason)
        if diagnostics:
            diagnostics.record(event="standstill_confirmed", stop_ms=1000 * (time.monotonic() - stop_started), reason=reason)

    try:
        while True:
            now = time.monotonic()
            cycle_ms = None if previous_tick is None else (now - previous_tick) * 1000
            previous_tick = now
            ack_ms = acknowledged_send = None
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
            latest = snapshot
            try:
                if job is not None:
                    # Do not evaluate arm commands while the tool owns the socket.
                    action = Action("idle")
                    if job.done:
                        job.close()
                        finished, job = job, None
                        result = finished.result()
                        confirmed_reason = f"{result} 松开按键、摇杆回中后可继续遥操。"
                        planner.reset(confirmed_reason)
                        print(confirmed_reason, flush=True)
                        status(confirmed_reason)
                        if diagnostics:
                            diagnostics.record(event="gripper_finished", reason=result)
                else:
                    if live and backend.sent_motion:
                        if backend.robot.pending is True:
                            raise HandTargetRejected("上一周期 ServoJ 应答未完成，停止并重新接管。")
                        ack_ms = backend.robot.finish_ack()
                        if ack_ms is not None:
                            acknowledged_send = backend.last_servo_monotonic
                    action = planner.update(snapshot, get_tcp, feedback=feedback)
                if action.kind == "base" and backend:
                    ik = backend.base_target(planner.j1_velocity, action.j1_dt)
                if action.kind == "lift" and backend:
                    ik = backend.solve(action.target)
                if (action.kind == "pose" and backend
                        and (planner.rotation_only or planner.config.tracking_controller in ("qp", "qp-baseline"))):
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
                if action.kind == "base":
                    options["base_jog"] = True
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
                if diagnostics:
                    diagnostics.record(event="gripper_requested", seq=original_seq, opening=action.opening)
                space = snapshot["frame"]["reference_space"]
                opening = bool(action.opening)
                def grip_held():
                    latest = receiver.latest()
                    hand = fresh_hand(latest, True)
                    return (hand is not None and latest.get("control_epoch") == original_epoch and latest["stream_id"] == original_stream
                            and latest["frame"]["reference_space"] == space
                            and latest["frame"]["seq"] >= original_seq
                            and not hand["buttons"][0]["pressed"]
                            and hand["buttons"][0]["value"] <= 0.3
                            and (planner.force_rotation_only or stick_command(hand)[0] in (None, "center"))
                            and hand["buttons"][from_index]["pressed"]
                            and not hand["buttons"][other_index]["pressed"])
                def move(active):
                    try:
                        with tool_session(backend) as gripper:
                            return gripper.move_while_held(opening=opening, still_active=lambda: active() and grip_held())
                    except GripperCalibrationError as exc:
                        return f"夹爪点动未启动。{exc}"
                    except (ValueError, DashboardRejected, OSError) as exc:
                        if diagnostics:
                            diagnostics.record(event="gripper_error", seq=original_seq, opening=opening, reason=str(exc))
                        raise
                planner.reset("夹爪操作中")
                job = GripperJob(move)
                action.reason = "夹爪点动中"
            if action.kind in ("pose", "engage", "base", "lift"):
                confirmed_reason = ""
            if action.kind in ("pose", "engage"):
                status(action.reason or ("定点转腕中" if planner.rotation_only else "位姿跟随中"))
            elif action.kind in ("base", "lift"):
                status("底座点动中" if action.kind == "base" else "升降点动中")
            elif job is not None:
                status("夹爪逐步张开中" if opening else "夹爪逐步闭合中")
            elif action.kind == "idle" and not planner.engaged:
                status(("已停稳，就绪" if confirmed_reason else "就绪") if planner.neutral_seen
                       else confirmed_reason or "等待释放按键、摇杆回中")
            elif action.kind in ("lost", "reclutch") and not was_engaged:
                status(confirmed_reason if action.kind == "reclutch" and confirmed_reason else action.reason)
            if diagnostics:
                frame = (snapshot or {}).get("frame") or {}
                hand = (frame.get("hands") or {}).get("right") or {}
                latest_frame = (latest or {}).get("frame") or {}
                latest_hand = (latest_frame.get("hands") or {}).get("right") or {}
                buttons = latest_hand.get("buttons") or ()
                trigger = buttons[0] if buttons else {}
                if action.kind == "release" and action.reason.startswith(("右扳机结束", "摇杆回中", "求解期间右扳机结束跟踪（pressed=False")):
                    input_block_reason = None
                elif input_block_reason is None and action.kind in ("lost", "release", "reclutch", "blocked"):
                    input_block_reason = action.reason
                def values(arr):
                    return None if arr is None else np.asarray(arr).tolist()
                tcp_error = None
                if action.target is not None and feedback is not None:
                    tcp_error = float(np.linalg.norm(action.target[:3] - feedback["ToolVectorActual"][:3]))
                diagnostics.record(state=motion_state(planner, job), cycle_ms=cycle_ms,
                    cycle_jitter_ms=abs(cycle_ms - PERIOD_S * 1000) if cycle_ms is not None else None,
                    overrun=time.monotonic() - now > PERIOD_S, ack_ms=ack_ms, tcp_error_mm=tcp_error,
                    ack_for_send_monotonic=acknowledged_send,
                    snapshot=snapshot, preview_fallback=planner.preview_fallback, jitter_ms=(snapshot or {}).get("jitter_ms"),
                    relative_delay_ms=(snapshot or {}).get("relative_delay_s", 0.) * 1000,
                    tool_value=values(feedback["ToolValue"]) if feedback is not None and (not isinstance(feedback, dict) or "ToolValue" in feedback) else None,
                    pose_filter=planner.config.pose_filter, seq=frame.get("seq"), stream=(snapshot or {}).get("stream_id"),
                    quest_time_ms=frame.get("time_ms"), quest_buffered_bytes=frame.get("buffered_bytes"),
                    received_monotonic=(snapshot or {}).get("received_monotonic"),
                    adopted_monotonic=adopted_at, hand_velocity_m_s=(snapshot or {}).get("hand_velocity_m_s"),
                    control_epoch=planner.control_epoch, trigger_seq=latest_frame.get("seq"),
                    trigger_pressed=trigger.get("pressed"), trigger_value=trigger.get("value"),
                    a_pressed=buttons[4].get("pressed") if len(buttons) > 4 else None,
                    b_pressed=buttons[5].get("pressed") if len(buttons) > 5 else None,
                    input_block_reason=input_block_reason,
                    reference_space=frame.get("reference_space"), rotation_only=planner.rotation_only,
                    action=action.kind, reason=action.reason, hand_pose=hand.get("pose"),
                    stick_x=(hand.get("axes") or [])[2] if len(hand.get("axes") or []) >= 3 else None,
                    input_age_ms=(adopted_at - snapshot["received_monotonic"]) * 1000.
                        if (snapshot or {}).get("received_monotonic") is not None else None,
                    j1_requested_deg_s=action.j1_speed if action.kind == "base" else None,
                    j1_filtered_deg_s=planner.j1_velocity if action.kind == "base" else None,
                    servo_send_monotonic=backend.last_servo_monotonic if sent is not None else None,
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
        if diagnostics and not isinstance(exc, KeyboardInterrupt):
            diagnostics.record(event="exit", state=State.WAITING if isinstance(exc, KeyboardInterrupt) else State.FAULT,
                               reason=str(exc), error_type=type(exc).__name__)
        exit_reason = "操作者中断" if isinstance(exc, KeyboardInterrupt) else str(exc) or type(exc).__name__
        raise
    finally:
        if job is not None:
            job.close()
        if live and backend.sent_motion:
            stop(exit_reason)


def preview_origin(config):
    xyz = (np.zeros(3) if config.workspace_min is None else
           (config.workspace_min + config.workspace_max) / 2)
    if xyz.size == 2:
        xyz = np.array([xyz[0], 0., xyz[1]])
    return np.r_[xyz, np.zeros(3)]
