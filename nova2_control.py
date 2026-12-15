#!/usr/bin/env python3
"""Interactive numeric menu for DOBOT V4 state changes."""

import argparse
import os
from pathlib import Path
import socket
import sys
import time

from nova2_gripper import gripper_menu

try:
    from nova2_feedback_v4 import (
        FEEDBACK_PORT, parse_frame, receive_frame, safety_bits, status_text,
    )
    from nova2_ros2_ws.nova2_v4_dashboard import Dashboard, DashboardRejected
except ModuleNotFoundError as exc:
    if __name__ != "__main__" or exc.name != "numpy":
        raise
    script = Path(__file__).resolve()
    python = script.parent / ".venv" / "bin" / "python"
    if Path(sys.executable).parent != python.parent and os.access(python, os.X_OK):
        os.execv(python, [str(python), str(script), *sys.argv[1:]])
    sys.exit(f"当前 Python 缺少 NumPy。请在项目虚拟环境中安装依赖，再运行 {script.name}。")


DEFAULT_IP = "192.168.1.201"
MODES = {
    1: "初始化", 2: "抱闸松开", 3: "下电", 4: "未使能", 5: "使能且空闲",
    6: "拖拽模式", 7: "运行中", 8: "单次运动", 9: "报警", 10: "暂停", 11: "碰撞",
}
TRANSITIONS = {
    "1": ("使能", "EnableRobot", 4, 5),
    "2": ("去使能", "DisableRobot", 5, 4),
    "3": ("进入拖拽", "StartDrag", 5, 6),
    "4": ("退出拖拽", "StopDrag", 6, 5),
}
MENU_LABELS = {
    **{key: action[0] for key, action in TRANSITIONS.items()},
    "5": "刷新状态", "6": "查询报警", "7": "夹爪控制", "0": "退出",
}
MENU_PROMPT = "请输入序号（" + " | ".join(
    f"{key} {label}" for key, label in MENU_LABELS.items()
) + "）："


class ControlDashboard(Dashboard):
    def allows_command(self, command):
        return command in {
            "EnableRobot()", "DisableRobot()", "StartDrag()", "StopDrag()", "GetErrorID()",
        }


class GripperDashboard(Dashboard):
    def __init__(self, ip):
        super().__init__(ip)
        self.ip = ip

    def allows_command(self, command):
        return (
            command == "ModbusCreate(127.0.0.1,60000,1,1)"
            or command.startswith(("ModbusClose(", "GetHoldRegs(", "SetHoldRegs("))
        )

    def command(self, port, command):
        if port != 29999:
            raise ValueError("夹爪通信使用 Dashboard 29999。")
        reply = self.sendRecvMsg(command)
        return reply.split("{", 1)[1].split("}", 1)[0].strip()

    def snapshot(self):
        frame = read_status(self.ip)
        safety = safety_bits(frame["SafetyState"])
        if frame["CollisionState"] or any(safety[key] for key in (
            "estop_reported", "system_estop_reported", "user_estop_reported",
            "protective_stop_reported",
        )):
            raise ValueError("控制器报告碰撞或安全停机，夹爪操作已拦截。")
        return {
            key: frame[field] for key, field in (
                ("robot_mode", "RobotMode"), ("error_status", "ErrorStatus"),
                ("running_status", "RunningStatus"), ("drag_status", "DragStatus"),
                ("jog_status", "JogStatusCR"), ("run_queued_cmd", "RunQueuedCmd"),
            )
        }


def run_gripper_menu(ip):
    def confirm(message):
        print(message, flush=True)
        return input("现场确认后输入 CONFIRM，其他输入取消 > ").strip() == "CONFIRM"

    dashboard = GripperDashboard(ip)
    try:
        gripper_menu(dashboard, confirm)
    except EOFError:
        return
    finally:
        dashboard.close()


def read_status(ip, timeout=1.0):
    with socket.create_connection((ip, FEEDBACK_PORT), timeout=timeout) as conn:
        return parse_frame(receive_frame(conn))


def show_status(frame):
    mode = int(frame["RobotMode"])
    print(f"{MODES.get(mode, '未知模式')} ({mode}) | {status_text(frame)}")


def dashboard_command(ip, method):
    dashboard = ControlDashboard(ip)
    try:
        return getattr(dashboard, method)()
    finally:
        dashboard.close()


def matches_mode(frame, mode):
    return (
        int(frame["RobotMode"]) == mode
        and int(frame["EnableStatus"]) == int(mode != 4)
        and int(frame["DragStatus"]) == int(mode == 6)
    )


def transition(ip, choice):
    label, method, source, target = TRANSITIONS[choice]
    frame = read_status(ip)
    if matches_mode(frame, target):
        print(f"已处于{MODES[target]}。")
        show_status(frame)
        return

    safety = safety_bits(frame["SafetyState"])
    can_start = (
        not frame["RunningStatus"]
        and not frame["ErrorStatus"]
        and not frame["CollisionState"]
        and not any(safety[key] for key in (
            "estop_reported", "system_estop_reported", "user_estop_reported",
            "protective_stop_reported",
        ))
    )
    if not matches_mode(frame, source) or (choice in ("1", "3") and not can_start):
        print(f"无法执行{label}。需要处于{MODES[source]}并满足操作条件。")
        show_status(frame)
        return

    try:
        dashboard_command(ip, method)
    except DashboardRejected as exc:
        print(f"控制器拒绝{label}。{exc}")
        show_status(read_status(ip))
        return
    except (OSError, UnicodeError) as exc:
        print(f"{label}应答未确认，状态未确认。{exc}。请用 5 刷新状态。")
        return

    deadline = time.monotonic() + 3.0
    while (remaining := deadline - time.monotonic()) > 0:
        try:
            frame = read_status(ip, timeout=min(1.0, remaining))
        except (OSError, ValueError) as exc:
            print(f"状态未确认。{exc}。请用 5 刷新状态。")
            return
        if matches_mode(frame, target):
            print(f"{label}已确认。")
            show_status(frame)
            return
        time.sleep(0.1)
    print("状态未确认。最后一次收到的反馈如下，请用 5 刷新状态。")
    show_status(frame)


def run_menu(ip):
    print(f"机械臂 {ip}")
    try:
        show_status(read_status(ip))
    except (OSError, ValueError) as exc:
        print(f"状态未确认。{exc}")

    while True:
        try:
            choice = input(MENU_PROMPT).strip()
        except (EOFError, KeyboardInterrupt):
            choice = "0"

        try:
            if choice == "0":
                try:
                    show_status(read_status(ip))
                finally:
                    print("已退出。")
                return
            if choice in TRANSITIONS:
                transition(ip, choice)
            elif choice == "5":
                show_status(read_status(ip))
            elif choice == "6":
                print(dashboard_command(ip, "GetErrorID"))
            elif choice == "7":
                run_gripper_menu(ip)
            else:
                print("无效序号，请输入 0 到 7。")
        except (OSError, ValueError, DashboardRejected) as exc:
            print(f"操作未确认。{exc}")
            if choice == "0":
                return
        except KeyboardInterrupt:
            print("\n操作已中断，请刷新状态。")


def main():
    parser = argparse.ArgumentParser(description="越疆机械臂数字菜单控制")
    parser.add_argument("--ip", default=DEFAULT_IP, help=f"控制器 IP，默认 {DEFAULT_IP}")
    args = parser.parse_args()
    run_menu(args.ip)


if __name__ == "__main__":
    main()
