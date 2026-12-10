#!/usr/bin/env python3
"""Analyze Nova 2 teleoperation JSONL logs without connecting to the robot."""

import argparse
import csv
from dataclasses import dataclass
import html
import json
import math
from pathlib import Path
import sys

import numpy as np

from nova2_kinematics import rotation_angle, rpy_matrix


END_ACTIONS = {"release", "reclutch", "lost", "blocked", "base", "lift", "gripper"}
STOP_EVENTS = {"stop_requested", "standstill_confirmed", "stop_error"}
JOINT_FIELDS = ("ik_deg", "sent_joint_deg", "actual_joint_deg")
COLORS = ("#1464a0", "#c34d15", "#258054")


@dataclass
class Segment:
    start: float
    end: float
    stream: tuple
    rows: list
    reason: str = "日志结束"


def read_log(path):
    metadata, rows = {}, []
    dropped = None
    invalid = 0
    last_time = -math.inf
    with path.open(encoding="utf-8", errors="replace") as source:
        for line in source:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError()
                if "dropped" in row:
                    dropped = row["dropped"]
                    continue
                if row.get("event") == "session":
                    metadata = row
                    continue
                stamp = row.get("monotonic_s")
                if not isinstance(stamp, (float, int)) or not math.isfinite(stamp) or stamp < last_time:
                    raise ValueError()
                last_time = stamp
                rows.append(row)
            except (ValueError, OverflowError):
                invalid += 1
    if not rows:
        raise ValueError(f"{path} 没有可分析的控制记录")
    if "pose_filter" not in metadata:
        flags = {row["pose_filter"] for row in rows if isinstance(row.get("pose_filter"), bool)}
        if len(flags) == 1:
            metadata["pose_filter"] = flags.pop()
    if not metadata.get("mode"):
        metadata["mode"] = "live（推断）" if any(row.get("sent_joint_deg") is not None for row in rows) else "未知"
    return metadata, rows, dropped, invalid


def split_segments(rows):
    segments = []
    current = None
    last_seq = None
    for row in rows:
        action = row.get("action")
        stamp = row["monotonic_s"]
        stream = row.get("stream"), row.get("reference_space")
        seq = row.get("seq")
        rollback = isinstance(seq, int) and isinstance(last_seq, int) and seq < last_seq
        if current is not None:
            changed = bool(action) and (stream != current.stream or rollback)
            stop = row.get("event") == "stop_requested"
            if changed or stop or action in END_ACTIONS or action == "engage":
                current.end = stamp
                current.reason = ("追踪会话或帧序变化" if changed
                                  else row.get("reason") or action or "停止请求")
                current = None
        if action == "engage":
            current = Segment(stamp, stamp, stream, [])
            segments.append(current)
            last_seq = None
        if current is not None and action:
            current.rows.append(row)
            current.end = stamp
            if isinstance(seq, int):
                last_seq = seq
    return segments


def vector(value, size):
    try:
        array = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        return None
    return array if array.shape == (size,) and np.isfinite(array).all() else None


def series(segment, field, *, lo=0., hi=math.inf):
    """Yield elapsed time, position or joints, and optional orientation."""
    seen = set()
    for row in segment.rows:
        elapsed = row["monotonic_s"] - segment.start
        if not lo - 1e-9 <= elapsed <= hi + 1e-9:
            continue
        orientation = None
        key = None
        if field == "hand_pose":
            pose = row.get(field) or {}
            if not isinstance(pose, dict):
                continue
            position = vector(pose.get("position"), 3)
            if position is not None:
                position = position * 1000
            orientation = vector(pose.get("orientation"), 4)
            key = row.get("seq")
        else:
            data = vector(row.get(field), 6)
            position = data
            if field.endswith("_tcp") and data is not None:
                position, orientation = data[:3], data[3:]
            if field.startswith("actual_"):
                key = row.get("feedback_stamp")
        if position is None or (key is not None and key in seen):
            continue
        if key is not None:
            seen.add(key)
        yield elapsed, position, orientation


def metrics(samples, field):
    if len(samples) < 2:
        return []
    values = np.stack([sample[1] for sample in samples])
    result = [(axis, "mm", len(values), float(np.ptp(column)), float(np.std(column)))
              for axis, column in zip("XYZ", values.T)]
    orientations = [sample[2] for sample in samples if sample[2] is not None]
    if field == "hand_pose":
        unit_quats = [q / np.linalg.norm(q) for q in orientations if np.linalg.norm(q) > 0]
        angles = (np.degrees(2 * np.arccos(np.clip(np.abs(np.stack(unit_quats) @ unit_quats[0]), 0, 1)))
                  if len(unit_quats) >= 2 else [])
    else:
        rotations = [rpy_matrix(rpy) for rpy in orientations]
        angles = [rotation_angle(matrix @ rotations[0].T) for matrix in rotations]
    if len(angles) >= 2:
        result.append(("相对首帧转角", "deg", len(angles), float(np.ptp(angles)), float(np.std(angles))))
    return result


def write_plot(path, panels, duration, markers, window):
    width, left, right, panel_height = 1080, 80, 1040, 128
    duration = max(duration, .001)
    height = 55 + len(panels) * panel_height
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
           f'viewBox="0 0 {width} {height}">',
           '<style>text{font:13px sans-serif;fill:#243347} .axis{stroke:#94a3b8} '
           '.marker{stroke:#778197;stroke-dasharray:4 4}</style>',
           '<rect width="100%" height="100%" fill="white"/>',
           '<text x="80" y="23">时间相对本段接管时刻（秒） · 淡蓝区域为指标统计窗口</text>']

    def x(time_s):
        return left + (right - left) * time_s / duration

    for index, (label, traces) in enumerate(panels):
        top = 44 + index * panel_height
        bottom = top + 79
        values = [value for _, points in traces for _, value in points]
        if not values:
            continue
        low, high = min(values), max(values)
        if low == high:
            low, high = low - .5, high + .5
        if window:
            lo, hi = window
            svg.append(f'<rect x="{x(lo):.2f}" y="{top}" width="{x(hi)-x(lo):.2f}" height="79" fill="#e6f3ff"/>')
        svg.extend([f'<path d="M {left} {top} V {bottom} H {right}" fill="none" class="axis"/>',
                    f'<text x="8" y="{top + 12}">{high:.7g}</text>',
                    f'<text x="8" y="{bottom}">{low:.7g}</text>',
                    f'<text x="{left + 5}" y="{top - 4}">{html.escape(label)}</text>'])
        for tick in np.linspace(0, duration, 6):
            svg.append(f'<text x="{x(tick):.2f}" y="{bottom + 18}" text-anchor="middle">{tick:.2f}</text>')
        for stamp, event in markers:
            svg.append(f'<line x1="{x(stamp):.2f}" x2="{x(stamp):.2f}" y1="{top}" y2="{bottom}" class="marker">'
                       f'<title>{html.escape(event)} {stamp:.3f} s</title></line>')
        for trace_index, ((name, points), color) in enumerate(zip(traces, COLORS)):
            xy = [(x(t), bottom - (bottom - top) * (v - low) / (high - low)) for t, v in points]
            if len(xy) == 1:
                px, py = xy[0]
                svg.append(f'<circle cx="{px:.2f}" cy="{py:.2f}" r="3" fill="{color}"/>')
            else:
                coords = " ".join(f"{px:.2f},{py:.2f}" for px, py in xy)
                svg.append(f'<polyline points="{coords}" fill="none" stroke="{color}" stroke-width="1.4"/>')
            svg.append(f'<text x="{right - 260 + trace_index * 87}" y="{top - 4}" '
                       f'style="fill:{color}">{html.escape(name)}</text>')
    path.write_text("\n".join(svg + ["</svg>"]), encoding="utf-8")


def tracking_metrics(rows):
    """Use only consecutive commands and distinct controller feedback frames."""
    step_changes, compute_times, cycle_times, position_errors = [], [], [], []
    velocity_changes, along, lateral = [], [], []
    previous_command = previous_step = previous_time = None
    previous_feedback = previous_stamp = previous_velocity = None
    start_target = end_target = None
    velocities = []
    rejected = []
    for row in rows:
        qp = row.get("tracking_qp")
        if qp:
            compute_times.append(qp["compute_ms"])
            cycle_times.append(row["control_compute_ms"])
            if qp["status"] == "rejected":
                rejected.append(qp["reason"])
        target, tcp = vector(row.get("target_tcp"), 6), vector(row.get("actual_tcp"), 6)
        if target is not None and tcp is not None:
            start_target = target[:3] if start_target is None else start_target
            end_target = target[:3]
            position_errors.append(np.linalg.norm(target[:3] - tcp[:3]))
        command = vector(row.get("sent_joint_deg"), 6)
        now = row["monotonic_s"]
        if command is not None:
            step = None
            if previous_command is not None and 0 < now - previous_time <= .045:
                step = command - previous_command
                if previous_step is not None:
                    step_changes.append(np.max(np.abs(step - previous_step)))
            previous_command, previous_step, previous_time = command, step, now
        stamp = row.get("feedback_stamp")
        if tcp is None or stamp is None or stamp == previous_stamp:
            continue
        if previous_stamp is not None:
            dt = (stamp - previous_stamp) / 1000.
            if 0 < dt <= .06:
                velocity = (tcp[:3] - previous_feedback) / dt
                velocities.append(velocity)
                if previous_velocity is not None:
                    velocity_changes.append(np.linalg.norm(velocity - previous_velocity))
                previous_velocity = velocity
            else:
                previous_velocity = None
        previous_feedback, previous_stamp = tcp[:3], stamp
    if velocities and end_target is not None:
        direction = end_target - start_target
        length = np.linalg.norm(direction)
        if length >= 5.:
            direction /= length
            along = np.asarray(velocities) @ direction
            lateral = np.linalg.norm(np.asarray(velocities) - along[:, None] * direction, axis=1)
    return {
        "关节步长变化 P95 (°)": np.percentile(step_changes, 95) if step_changes else None,
        "TCP 相邻速度差 P95 (mm/s)": np.percentile(velocity_changes, 95) if velocity_changes else None,
        "TCP 沿直线速度标准差 (mm/s)": np.std(along) if len(along) else None,
        "TCP 横向速度 RMS (mm/s)": np.sqrt(np.mean(lateral**2)) if len(lateral) else None,
        "TCP 位置误差中位数 (mm)": np.median(position_errors) if position_errors else None,
        "QP 计算耗时 P99 (ms)": np.percentile(compute_times, 99) if compute_times else None,
        "控制循环计算耗时 P99 (ms)": np.percentile(cycle_times, 99) if cycle_times else None,
    }, rejected


def summarize(path, selection, window, listing, output, prefix):
    metadata, rows, dropped, invalid = read_log(path)
    filter_state = {True: "开", False: "关"}.get(metadata.get("pose_filter"), "未知")
    print(f"\n{path} | 模式 {metadata['mode']} | 滤波 {filter_state}")
    print(f"写盘丢行 {dropped if dropped is not None else '未知（缺少结束记录）'} | 无效行 {invalid}")
    for field in ("translation_scale", "rotation_scale", "rotation_only_scale", "pose_filter_tau_ms", "tracking_controller"):
        if field in metadata:
            print(f"  {field} = {metadata[field]}")
    segments = split_segments(rows)
    start = rows[0]["monotonic_s"]
    if listing:
        for i, segment in enumerate(segments, 1):
            count = len(list(series(segment, "target_tcp")))
            print(f"  第 {i} 段 {segment.start-start:.3f}–{segment.end-start:.3f} s | "
                  f"{segment.end-segment.start:.3f} s | {count} 个 TCP 目标 | {segment.reason}")
        previous_action = None
        for row in rows:
            action, event = row.get("action"), row.get("event")
            qp_rejected = (row.get("tracking_qp") or {}).get("status") == "rejected"
            if (action != previous_action and action in {"base", "lift", "gripper"}) or event in STOP_EVENTS or qp_rejected:
                print(f"  {row['monotonic_s']-start:.3f} s  {event or action} {row.get('reason') or ''}")
            if action:
                previous_action = action
        if not segments:
            print("  没有完整记录接管起点的握持段")
        return

    if not 1 <= selection <= len(segments):
        raise ValueError(f"第 {selection} 段不存在，请用 --list 检查")
    segment = segments[selection - 1]
    duration = segment.end - segment.start
    if window and not (0 <= window[0] < window[1] <= duration + 1e-9):
        raise ValueError(f"静止窗口需位于第 {selection} 段的 0–{duration:.3f} 秒内")
    live = metadata["mode"] in {"live", "live（推断）"}
    fields = ("hand_pose", "target_tcp", "actual_tcp") if live else ("hand_pose", "target_tcp")
    if not live:
        print("仅评价手柄输入和目标稳定性")
    wrist = next((row["rotation_only"] for row in segment.rows if isinstance(row.get("rotation_only"), bool)), None)
    wrist_state = {True: "是", False: "否"}.get(wrist, "未知")
    print(f"  第 {selection} 段，{duration:.3f} s | 定点转腕 {wrist_state}")
    report = []
    metric_rows = [row for row in segment.rows
                   if window is None or window[0] <= row["monotonic_s"] - segment.start <= window[1]]
    tracking, rejected = tracking_metrics(metric_rows)
    for label, value in tracking.items():
        if value is not None:
            print(f"  {label} {value:.3f}")
    for reason in sorted(set(rejected)):
        print(f"  QP 拒绝 {rejected.count(reason)} 次  {reason}")
    if window:
        print(f"  静止窗口 {window[0]:g}–{window[1]:g} s（{window[1]-window[0]:g} s）")
        for field in fields:
            data = metrics(list(series(segment, field, lo=window[0], hi=window[1])), field)
            if not data:
                print(f"  {field} 有效样本不足")
            for axis, unit, count, ptp, std in data:
                report.append((field, axis, unit, count, ptp, std))
                print(f"  {field:12s} {axis}  n={count}  峰峰值 {ptp:.4f} {unit}  标准差 {std:.4f} {unit}")
    if output:
        output.mkdir(parents=True, exist_ok=True)
        save_report(output, f"{prefix}-segment{selection}", segment, fields, live, rows, window, report)
    return report


def save_report(output, prefix, segment, fields, live, rows, window, report):
    panels = []
    joints = JOINT_FIELDS if live else ()
    samples = {field: list(series(segment, field)) for field in (*fields, *joints)}
    for group, count, names, axes in (
        (("hand_pose",), 3, ("手柄",), "XYZ"),
        (tuple(field for field in fields if field.endswith("_tcp")), 3, ("目标", "实测"), "XYZ"),
        (joints, 6, ("逆解", "下发", "实测"), "123456"),
    ):
        for i in range(count):
            traces = [(name, [(t, values[i]) for t, values, _ in samples[field]])
                      for field, name in zip(group, names) if samples[field]]
            if traces:
                label = ("关节 J" + axes[i] + " (°)" if count == 6 else
                         ("手柄 " if group == ("hand_pose",) else "TCP ") + axes[i] + " (mm)")
                panels.append((label, traces))
    markers = []
    # Stop confirmation can arrive after the following window has closed.
    for row in rows:
        stamp = row["monotonic_s"]
        action, event = row.get("action"), row.get("event")
        if stamp < segment.start:
            continue
        if stamp > segment.end and action and action != "release":
            break
        if event in STOP_EVENTS or action == "release":
            markers.append((stamp - segment.start, event or action))
    duration = max([segment.end - segment.start] + [t for t, _ in markers])
    write_plot(output / f"{prefix}-trajectory.svg", panels, duration, markers, window)
    with (output / f"{prefix}-summary.csv").open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(("source", "axis", "unit", "samples", "peak_to_peak", "std_dev"))
        writer.writerows(report)
    print(f"  报告 {output / prefix}-trajectory.svg / -summary.csv")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--list", action="store_true")
    mode.add_argument("--segment", type=int)
    parser.add_argument("--window", type=float, nargs=2, metavar=("START", "END"))
    parser.add_argument("--out", type=Path)
    parser.add_argument("--compare", type=Path)
    parser.add_argument("--compare-segment", type=int)
    parser.add_argument("--compare-window", type=float, nargs=2, metavar=("START", "END"))
    args = parser.parse_args(argv)
    if args.list and any(value is not None for value in (args.window, args.out, args.compare)):
        parser.error("--list 仅用于列出单份日志的分段和事件")
    if args.compare and (not args.window or args.compare_segment is None or not args.compare_window):
        parser.error("对比需要 --window、--compare-segment 和 --compare-window")
    if not args.compare and (args.compare_segment is not None or args.compare_window):
        parser.error("对比选项需要 --compare")
    try:
        first = summarize(args.log, args.segment, args.window, args.list, args.out, "run1")
        if args.compare:
            second = summarize(args.compare, args.compare_segment, args.compare_window, False, args.out, "run2")
            baseline = {(field, axis): (ptp, std) for field, axis, _, _, ptp, std in first}
            print("\n两次试验的指标差值（第二份减第一份）")
            for field, axis, unit, _, ptp, std in second:
                if (field, axis) in baseline:
                    old_ptp, old_std = baseline[field, axis]
                    print(f"  {field:12s} {axis}  峰峰值 {ptp-old_ptp:+.4f} {unit}  标准差 {std-old_std:+.4f} {unit}")
    except (OSError, ValueError) as exc:
        print(f"分析失败：{exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
