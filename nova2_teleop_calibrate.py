#!/usr/bin/env python3
"""Calibrate Quest-to-Nova base orientation from hand position samples.

Only the local WebXR position stream is read. This tool never connects to the
robot controller. The four physical points are chosen by the operator.
"""

import argparse
import asyncio
from contextlib import contextmanager
from dataclasses import replace
import json
import math
from pathlib import Path
import time
from urllib.parse import urlsplit

import numpy as np
import ssl
from websockets.exceptions import WebSocketException

from nova2_teleop import DEFAULT_CONFIG, ROOT, InputReceiver, check_hand_input, fresh_hand, webxr_channel


def fit_basis(points):
    """Convert three measured positive base-axis vectors to a proper rotation."""
    p0, px, py, pz = np.asarray(points, dtype=float)
    vectors = np.column_stack((px-p0, py-p0, pz-p0))
    lengths = np.linalg.norm(vectors, axis=0)
    if not np.isfinite(vectors).all() or np.any(lengths < 0.10):
        raise ValueError("每个轴向的实测点距原点至少需要 10 cm。")
    directions = vectors / lengths
    dots = directions.T @ directions - np.eye(3)
    if np.max(np.abs(dots)) > math.sin(math.radians(15)):
        raise ValueError("三条实测方向未接近互相垂直，请核对箭头及测量位置。")
    if np.linalg.det(directions) <= 0:
        raise ValueError("实测方向不是右手坐标系，请核对 X/Y/Z 正方向。")
    u, _, vt = np.linalg.svd(directions)
    basis = (u @ vt).T
    aligned = basis @ directions
    errors = np.degrees(np.arccos(np.clip(np.diag(aligned), -1, 1)))
    if np.max(errors) > 8:
        raise ValueError("方向校准残差超过 8°，请重新测量。")
    return basis, lengths, errors


def fit_horizontal_basis(points):
    """Fit yaw from the measured +Y direction and WebXR local-floor gravity."""
    p0, py = np.asarray(points, dtype=float)
    delta = py-p0
    up = np.array([0., 1., 0.])
    horizontal = delta - up * np.dot(delta, up)
    length = np.linalg.norm(horizontal)
    elevation = math.degrees(math.atan2(abs(float(np.dot(delta, up))), length))
    if not np.isfinite(delta).all() or length < 0.10 or elevation > 10:
        raise ValueError("水平测量长度需至少 10 cm，且高度偏差不能超过 10°。")
    y_axis = horizontal/length
    x_axis = np.cross(y_axis, up)
    return np.vstack([x_axis, y_axis, up]), np.array([length]), np.array([elevation])


def fit_horizontal_sweep(points):
    """Fit a signed direction from a continuous sweep, without static holds."""
    path = np.asarray(points, dtype=float)
    if (path.ndim != 2 or path.shape[1:] != (3,) or len(path) < 15
            or not np.isfinite(path).all()):
        raise ValueError("连续追踪帧不足，请按住扳机移动约 25 cm 再松开。")
    n = max(2, len(path)//10)
    start = np.median(path[:n], axis=0)
    end = np.median(path[-n:], axis=0)
    delta = end - start
    horizontal = path[:, [0, 2]]
    centered = horizontal - horizontal.mean(axis=0)
    _, _, vh = np.linalg.svd(centered, full_matrices=False)
    axis = vh[0]
    net = delta[[0, 2]]
    if axis @ net < 0:
        axis = -axis
    displacement = float(axis @ net)
    if displacement < .10:
        raise ValueError(f"净水平位移仅 {displacement*1000:.0f} mm，请单向移动约 25 cm。")
    projection = centered @ axis
    residual = np.linalg.norm(centered - projection[:, None]*axis, axis=1)
    rms = float(np.sqrt(np.mean(residual**2)))
    elevation = math.degrees(math.atan2(abs(float(delta[1])), displacement))
    if elevation > 10 or np.ptp(path[:, 1]) > .07:
        raise ValueError("移动轨迹高度变化过大，请沿水平直线移动。")
    if rms > min(.025, .10*displacement):
        raise ValueError(f"轨迹偏离直线 RMS {rms*1000:.1f} mm，请沿直线单向移动。")
    if displacement < .75*float(np.ptp(projection)):
        raise ValueError("轨迹包含明显折返，请只沿一个方向移动，结束时松开扳机。")
    end_fit = start + displacement*np.array([axis[0], 0., axis[1]])
    basis, lengths, _ = fit_horizontal_basis([start, end_fit])
    return basis, lengths, np.array([elevation]), rms


class ReferenceChanged(ValueError):
    pass


def capture_sweep(receiver, timeout, notify):
    label = "按住右手食指扳机，沿底座出线方向水平移动约 25 cm，随后松开。"
    print(label + " 不需要停住。", flush=True)
    notify(label + "\n无需静止，单向移动即可。")
    deadline = time.monotonic() + timeout
    released = False
    active = False
    samples = []
    seen = None
    last_time = None
    while time.monotonic() < deadline:
        state = receiver.latest()
        hand = fresh_hand(state, strict=True)
        if hand is None:
            if active:
                notify("手柄追踪中断，请松开扳机后重新移动。")
            released = active = False
            samples = []
            seen = last_time = None
            time.sleep(.025)
            continue
        frame = state["frame"]
        session = (state["stream_id"], frame["reference_space"])
        if not isinstance(session[0], str) or session[1] != "local-floor":
            raise ValueError("连续水平标定需要有效 local-floor 参考空间。")
        key = (session, frame["seq"])
        if key == seen:
            time.sleep(.015)
            continue
        if seen is not None and (session != seen[0] or frame["seq"] < seen[1]
                or frame["time_ms"]-last_time > 200):
            if active:
                print("采样期间空间参照或追踪连续性改变，已舍弃该轨迹。", flush=True)
                notify("空间参照或追踪改变，请松开扳机后重新移动。")
            released = active = False
            samples = []
        seen, last_time = key, frame["time_ms"]
        trigger = hand["buttons"][0]
        on = trigger["pressed"] and trigger["value"] >= .6
        off = not trigger["pressed"] and trigger["value"] <= .3
        if off:
            if active:
                samples.append(hand["pose"]["position"])
                try:
                    result = fit_horizontal_sweep(samples)
                except ValueError as exc:
                    print(str(exc), flush=True)
                    notify(str(exc) + "\n" + label)
                else:
                    print(f"轨迹采集成功，{len(samples)} 帧，横向拟合 RMS {result[3]*1000:.1f} mm。", flush=True)
                    return result, session
            active = False
            released = True
            samples = []
        elif on and released:
            if not active:
                active = True
                start_time = time.monotonic()
                print("开始记录连续位移，移动结束后松开。", flush=True)
                notify("正在记录轨迹，沿同一方向移动，结束后松开扳机。")
            samples.append(hand["pose"]["position"])
            if time.monotonic()-start_time > 10:
                released = active = False
                samples = []
                notify("这次按住时间过长，请松开后重新做一次单向移动。")
        time.sleep(.015)
    raise TimeoutError("没有取得完整连续轨迹。")


def capture_point(receiver, label, session, timeout, notify, validate=None):
    print(f"\n{label}\n移动到指定点后保持手柄姿态，按住右手扳机约 1 秒。", flush=True)
    notify(label + "\n保持手柄稳定，按住食指扳机约 2 秒再松开。")
    deadline = time.monotonic() + timeout
    released = False
    start = None
    samples = []
    last_seq = None
    capture_session = None
    announced_session = None
    while time.monotonic() < deadline:
        state = receiver.latest()
        hand = fresh_hand(state, strict=True)
        if hand is None:
            start, samples = None, []
            released = False
            time.sleep(0.03)
            continue
        frame = state["frame"]
        current = (state["stream_id"], frame["reference_space"])
        if not isinstance(current[0], str):
            raise ValueError("WebXR 服务仍是旧版本，请使用更新后的追踪服务。")
        if session is not None and current != session:
            raise ReferenceChanged("追踪坐标参照改变，请重新从 O 点采集。")
        if current != announced_session:
            announced_session = current
            print("右手柄有效追踪已就绪。请在当前点松开扳机，再按住采样。", flush=True)
        if current != capture_session:
            capture_session = current
            start, samples, last_seq = None, [], None
            released = False
        if frame["seq"] == last_seq:
            time.sleep(0.02)
            continue
        last_seq = frame["seq"]
        trigger = hand["buttons"][0]
        if not trigger["pressed"] and trigger["value"] <= 0.3:
            released = True
            start, samples = None, []
        elif released and trigger["pressed"] and trigger["value"] >= 0.6:
            if start is None:
                start, samples = time.monotonic(), []
            samples.append(hand["pose"]["position"])
            if time.monotonic() - start >= 0.8 and len(samples) >= 12:
                points = np.asarray(samples)
                center = np.mean(points, axis=0)
                spread = np.max(np.linalg.norm(points-center, axis=1))
                if spread <= 0.005:
                    try:
                        if validate is not None:
                            validate(center)
                    except ValueError as exc:
                        print(f"采样稳定，但位置不合格：{exc} 保留原点。", flush=True)
                        notify(label + "\n" + str(exc) + " 松开扳机，调整位置后重试。")
                    else:
                        print(f"已采集 {len(samples)} 帧，位置(m) {center.round(5).tolist()}，"
                              f"最大波动 {spread*1000:.1f} mm。", flush=True)
                        return center, current
                else:
                    print(f"手柄波动 {spread*1000:.1f} mm，请松开扳机、保持稳定再采集。", flush=True)
                    notify(label + "\n手柄未稳住，请松开扳机后重试。")
                released = False
                start, samples = None, []
        else:
            start, samples = None, []
        time.sleep(0.02)
    raise TimeoutError("采样超时，没有获得有效稳定的右手柄点。")


def show_basis(basis, lengths, errors):
    print("\nQuest → Nova 底座旋转矩阵：")
    print(np.array2string(basis, precision=6, suppress_small=True))
    print("轴向位移(mm):", np.round(lengths*1000, 1).tolist())
    print("轴向拟合误差(deg):", np.round(errors, 2).tolist())


@contextmanager
def headset_instructions(url, cert):
    context = ssl.create_default_context(cafile=str(cert))
    # The server keeps the latest instruction. These occasional UI messages
    # need no idle socket during a potentially long period of arm tracking.
    async def send(message):
        async with webxr_channel(url, "calibration", context) as status:
            try:
                await asyncio.wait_for(status.send(json.dumps({"instruction": message}, ensure_ascii=False)), 2)
            except asyncio.TimeoutError as exc:
                raise ConnectionError("WebXR /ws/calibration 发送头显提示超时。") from exc

    def notify(message):
        asyncio.run(send(message))
    yield notify


def prepare_live_tracking(config, receiver, notify):
    """Resolve the current Quest frame before a command socket is opened."""
    message = "Quest 服务已连接。请戴好头显，拿起右侧 Touch 手柄，松开扳机和 A/B。"
    print(message, flush=True)
    notify(message)
    deadline = time.monotonic() + 120
    next_report = 0.
    reason = "等待右手柄数据。"
    while time.monotonic() < deadline:
        snapshot = receiver.latest()
        hand, reason = check_hand_input(snapshot, strict=True)
        if hand is not None:
            session = (snapshot["stream_id"], snapshot["frame"]["reference_space"])
            if session == (config.calibration_stream_id, config.calibration_reference_space):
                return config
            break
        now = time.monotonic()
        if now >= next_report:
            print(reason, flush=True)
            next_report = now + 5
        time.sleep(.03)
    else:
        raise TimeoutError(f"两分钟内未收到有效右手柄。{reason}")
    print("Quest 坐标系已更换，先按头显提示完成一次水平扫动。", flush=True)
    result, session = capture_sweep(receiver, 120, notify)
    return replace(config, basis=result[0], calibrated=True, calibration_stream_id=session[0],
                   calibration_reference_space=session[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="当前电脑监视器的完整 HTTPS 网址")
    parser.add_argument("--cert", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--point-timeout", type=float, default=120,
                        help="每个点的等待时间（秒）")
    parser.add_argument("--save", action="store_true", help="成功后写入遥操方向配置")
    parser.add_argument("--demo", action="store_true", help="离线验证矩阵拟合")
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--two-point", action="store_true",
                        help="标准水平安装的 Nova 2，仅测 O 和 +Y，采用 local-floor 竖直轴")
    method.add_argument("--sweep", action="store_true", help="连续水平轨迹标定，无需静止采样")
    args = parser.parse_args()
    try:
        if not math.isfinite(args.point_timeout) or args.point_timeout <= 0:
            raise ValueError("点采样等待时间必须为正数。")
        if args.demo:
            known = np.array([[0., 0., -1.], [-1., 0., 0.], [0., 1., 0.]])
            origin = np.array([.1, 1.2, -.4])
            points = np.vstack([origin, origin + .2 * known])
            result = (fit_horizontal_sweep(origin + np.linspace(0,.25,40)[:,None]*known[1])[:3]
                      if args.sweep else fit_horizontal_basis(points[[0,2]]) if args.two_point else fit_basis(points))
            np.testing.assert_allclose(result[0], known, atol=1e-8)
            show_basis(*result)
            return 0
        if not args.url:
            parser.error("请指定 --url，或运行 --demo。")
        parts = urlsplit(args.url)
        if not parts.hostname:
            parser.error("无效的 HTTPS 监视器网址。")
        cert = args.cert or ROOT / ".quest_webxr_tls" / (parts.hostname.replace(".", "_") + ".crt")
        labels = ("1/2 O 原点", "2/2 +Y：相对 O，朝固定底座出线孔方向水平移动约 20 cm") if args.two_point else (
            "1/4 O 原点", "2/4 +X：相对 O，俯视 +Y 顺时针转 90°，移动约 20 cm",
            "3/4 +Y：相对 O，朝固定底座出线孔方向移动约 20 cm", "4/4 +Z：相对 O，向上移动约 20 cm")
        if args.sweep:
            print("请在机械臂运动范围之外完成手柄单向扫动。"
                  "\n整个过程只读取手柄追踪，机械臂与夹爪均无需动作。", flush=True)
        else:
            print("请在机械臂运动范围之外布置物理测量点。"
                  "\nO 任意参考点，轴向点相对 O 约 20 cm。"
                  "\n每次重新按住扳机采样，头显内会显示当前步骤。"
                  "\n保持同一 Quest VR 会话，整个过程机械臂与夹爪均无需动作。", flush=True)
        with headset_instructions(args.url, cert) as notify:
            with InputReceiver(args.url, cert) as receiver:
                if args.sweep:
                    result, session = capture_sweep(receiver, args.point_timeout, notify)
                    basis, lengths, errors, _ = result
                else:
                    while True:
                        points = []
                        session = None
                        try:
                            for label in labels:
                                validate = None
                                if args.two_point and len(points) == 1:
                                    def validate(center):
                                        delta = center - points[0]
                                        horizontal_mm = 1000 * math.hypot(delta[0], delta[2])
                                        elevation = math.degrees(math.atan2(abs(float(delta[1])) * 1000, horizontal_mm))
                                        if horizontal_mm < 100 or elevation > 10:
                                            raise ValueError(f"距 O 水平 {horizontal_mm:.0f} mm，高度差 {delta[1]*1000:.0f} mm。请水平移动约 200 mm。")
                                        fit_horizontal_basis([points[0], center])
                                point, session = capture_point(receiver, label, session, args.point_timeout, notify, validate)
                                if args.two_point and session[1] != "local-floor":
                                    raise ValueError("两点标定需要 local-floor 参考空间。")
                                points.append(point)
                            break
                        except ReferenceChanged as exc:
                            print(str(exc), flush=True)
                            notify("空间参照已重置，请重新从 O 点开始。")
                    basis, lengths, errors = fit_horizontal_basis(points) if args.two_point else fit_basis(points)
                notify("方向数据已采集成功。请保持当前 VR 会话，等待电脑端预览核验。")
        show_basis(basis, lengths, errors)
        if args.save:
            data = json.loads(args.config.read_text())
            data["quest_to_base_rotation"] = basis.tolist()
            data["calibration_stream_id"], data["calibration_reference_space"] = session
            temporary = args.config.with_suffix(".tmp")
            temporary.write_text(json.dumps(data, indent=2) + "\n")
            temporary.replace(args.config)
            print(f"方向标定已保存到 {args.config}，请在同一 VR 会话中进行预览。")
        else:
            print("采样成功。未启用 --save，方向配置没有改写。")
    except (ValueError, OSError, WebSocketException, KeyboardInterrupt) as exc:
        print(f"标定结束：{exc}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
