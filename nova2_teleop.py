#!/usr/bin/env python3
"""Quest WebXR right-hand teleoperation for DOBOT Nova 2 (V4).

Default mode is a local Cartesian target preview. Robot-preview additionally
reads V4 feedback and computes local IK without opening the command port.
Live operation requires a measured base transform and workspace configuration.
"""


from contextlib import ExitStack
from dataclasses import replace
from nova2_feedback_v4 import ROBOT_IP
from nova2_feedback_v4 import parse_frame
from nova2_feedback_v4 import receive_frame
from nova2_gripper import gripper_menu
from nova2_gripper import tool_session
from nova2_kinematics import rpy_matrix
from nova2_ros2_ws.nova2_v4_dashboard import DashboardRejected
from pathlib import Path
from urllib.parse import urlsplit
from websockets.exceptions import WebSocketException
import argparse
import math
import socket
import ssl
import time
from core.config import (
    ADAPTIVE_ACCEL_DEG_S2,
    BaseJogLimit,
    Config,
    DEFAULT_CONFIG,
    HandTargetRejected,
    J1_ACCEL_DEG_S2,
    JOINT_RESERVE_DEG,
    LIFT_LEAD_MM,
    LIFT_SPEED_MM_S,
    LIMITS,
    LocalIKBlocked,
    MAX_FEEDBACK_AGE_S,
    MAX_INPUT_AGE_S,
    MAX_LOCAL_IK_DEG,
    PERIOD_S,
    PREVIEW_BASIS,
    QP_BUDGET_S,
    QP_PIN_TOLERANCE_MM,
    QP_RECOVERY_TICKS,
    ROOT,
    TRACKING_JERK_DEG_S3,
    TRACKING_LOOKAHEAD_S,
    TRACKING_TCP_SPEED_MM_S,
    TrackingSpaceChanged,
    load_config,
)
from core.pose_filter import (
    HandPoseFilter,
    matrix_rpy,
    quaternion_matrix,
    rotation_from_vector,
    scaled_rotation,
    wrist_error_vector,
)
from core.inputs import (
    base_buttons_free,
    stick_command,
    trigger_active,
    trigger_release_reason,
)
from core.receiver import (
    InputReceiver,
    check_hand_input,
    fresh_hand,
    webxr_channel,
)
from core.planner import (
    Action,
    TeleopPlanner,
)
from robot.feedback import (
    RobotFeedback,
)
from robot.backend import (
    NovaBackend,
    TeleopDashboard,
)
from core.control_loop import (
    numbers,
    preview_origin,
    print_action,
    run_loop,
)


def run_live_session(ip, receiver, config, notify, *, rotation_only, diagnostics=None):
    from nova2_teleop_calibrate import prepare_live_tracking
    while True:
        receiver.hud = None
        config = prepare_live_tracking(config, receiver, notify)
        print("右手柄与方向已就绪，正在核对 Nova 2 实机反馈与控制连接。", flush=True)
        planner = TeleopPlanner(config, strict=True, rotation_only=rotation_only)
        with ExitStack() as robot_stack:
            backend = NovaBackend(ip, robot_stack, config, live=True)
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
    parser.add_argument("--simple-wrist", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--qp-jerk-weight", type=float, choices=(1., 1.5, 2.),
                        help="改进 QP 的 jerk 代价倍率（默认 1.5）")
    parser.add_argument("--legacy-following", action="store_true", help="对照试验使用原固定局部步长和关节平滑")
    parser.add_argument("--pose-filter", action="store_true", help="启用 50 ms 手柄位姿低通滤波")
    parser.add_argument("--demo", action="store_true", help="离线模拟右手柄数据")
    parser.add_argument("--log", type=Path, help="新建 JSONL 诊断文件")
    gripper_options = parser.add_mutually_exclusive_group()
    gripper_options.add_argument("--gripper-maintenance", action="store_true",
                                 help="独立夹爪菜单：只读诊断及现场确认后的闭合寻位")
    gripper_options.add_argument("--calibrate-gripper-opening", type=int, metavar="CLOSED_RAW",
                        help="逐步试开夹爪并现场确认工作张开端，参数为已确认的原始闭合位置")
    args = parser.parse_args()
    live = args.mode == "live"
    try:
        if args.gripper_maintenance or args.calibrate_gripper_opening is not None:
            if args.demo or args.mode != "preview" or args.url:
                parser.error("独立夹爪标定不能与 --demo、实机遥操模式或 --url 一起使用。")
            if args.calibrate_gripper_opening is not None and not 0 <= args.calibrate_gripper_opening < 1000:
                parser.error("原始闭合位置须在 0–999 范围内。")
            config = load_config(args.config, live=True)
            print("独立夹爪标定。请退出遥操，确认机械臂停稳、夹爪空载。", flush=True)
            with ExitStack() as stack:
                backend = NovaBackend(args.ip, stack, config, live=True)
                if args.gripper_maintenance:
                    def confirm(message):
                        print(message, flush=True)
                        return input("现场确认后输入 CONFIRM，其他输入取消 > ").strip() == "CONFIRM"

                    gripper_menu(backend, confirm)
                else:
                    with tool_session(backend) as gripper:
                        gripper.calibrate_opening(args.calibrate_gripper_opening)
            return 0
        config = load_config(args.config, live and not args.demo)
        if args.tracking_controller is not None:
            config.tracking_controller = args.tracking_controller
        elif args.legacy_following:
            config.tracking_controller = "current"
        print(f"定点转腕使用简化控制，固定速度预算 {config.rotation_only_joint_speed_deg_s:g}°/s。")
        if args.qp_speed is not None:
            if config.tracking_controller != "qp":
                parser.error("--qp-speed 仅适用于改进 QP")
            config.qp_speed_deg_s = args.qp_speed
        if args.qp_jerk_weight is not None:
            if config.tracking_controller != "qp":
                parser.error("--qp-jerk-weight 仅适用于改进 QP")
            config.qp_jerk_weight = args.qp_jerk_weight
        if config.tracking_controller in ("qp", "qp-baseline") and (
                args.legacy_following or not config.adaptive_tracking):
            parser.error("QP 需启用 adaptive_tracking，且不能与 --legacy-following 同用。")
        if args.legacy_following:
            config.velocity_following = False
        config.pose_filter = args.pose_filter or config.adaptive_tracking
        tracking_limit = (config.qp_speed_deg_s if config.tracking_controller == "qp"
                          else config.adaptive_max_joint_speed_deg_s)
        if config.tracking_controller in ("qp", "qp-baseline"):
            print(f"已启用约束微分 IK（QP）：30 ms 周期，自适应位姿滤波，"
                  f"控制器 {config.tracking_controller}，关节硬限速 {tracking_limit:g}°/s。")
            if config.tracking_controller == "qp":
                print(f"QP jerk 代价倍率 {config.qp_jerk_weight:g}，超时减速后 {QP_RECOVERY_TICKS} 拍恢复。")
        elif config.adaptive_tracking:
            print(f"已启用自适应位姿跟随：滤波 20–75 ms，短时插值 60 ms，快速跟随上限 {config.adaptive_max_joint_speed_deg_s:g}°/s。")
            print(f"关节指令平滑加速度设定 {ADAPTIVE_ACCEL_DEG_S2:g}°/s²。")
            if config.velocity_following:
                print(f"平移速度前馈与误差跟随已启用，局部目标速度预算 {TRACKING_TCP_SPEED_MM_S:g} mm/s，"
                      f"指令 jerk 设定 {TRACKING_JERK_DEG_S3:g}°/s³。")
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
                      f"普通跟随基础限速 {config.max_joint_speed_deg_s:g}°/s，J1 满杆 {config.j1_jog_speed_deg_s:g}°/s。", flush=True)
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
                    event="session", schema_version=2, mode=args.mode,
                    translation_scale=config.translation_scale, rotation_scale=config.rotation_scale,
                    rotation_only_scale=config.rotation_only_scale, force_rotation_only=args.rotation_only,
                    pose_filter=config.pose_filter, adaptive_tracking=config.adaptive_tracking,
                    adaptive_max_joint_speed_deg_s=tracking_limit,
                    adaptive_accel_deg_s2=ADAPTIVE_ACCEL_DEG_S2 if config.adaptive_tracking else None,
                    velocity_following=config.velocity_following, tracking_controller=config.tracking_controller,
                    tracking_jerk_deg_s3=TRACKING_JERK_DEG_S3 if config.velocity_following else None,
                    simple_wrist=True,
                    qp_speed_deg_s=config.qp_speed_deg_s,
                    qp_jerk_weight=config.qp_jerk_weight if config.tracking_controller == "qp" else None,
                    pose_filter_tau_ms=None if config.adaptive_tracking else 1000 * HandPoseFilter.TIME_CONSTANT_S,
                )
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
