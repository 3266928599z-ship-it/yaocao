"""Replay recorded observations only. Never instantiate a transport or a feedback thread."""
import argparse
from dataclasses import replace
import json
from pathlib import Path
import time

import numpy as np

from core.config import DEFAULT_CONFIG, LIMITS, PREVIEW_BASIS, load_config
from core.control_loop import preview_origin
from core.planner import TeleopPlanner
from nova2_kinematics import Nova2Kinematics
from robot.backend import NovaBackend


class RecordedBackend(NovaBackend):
    live = False

    def __init__(self, config, tool):
        self.config = config
        self.kinematics = Nova2Kinematics(tool, LIMITS)
        self.last_joint = None

    def check_ready(self, idle=False):
        return self.frame

    def _submit(self, goal):
        raise RuntimeError("离线回放禁用发送")

    def candidate(self, action, planner):
        if planner.rotation_only or self.config.tracking_controller != "current":
            goal = self.solve_tracking_qp(action.target, planner.filter,
                                          rotation_only=planner.rotation_only, clipped=action.reason)
            self._advance_qp(goal)
            return goal
        velocity = None
        if self.config.adaptive_tracking and self.config.velocity_following:
            velocity = self.config.basis @ planner.filter.linear_velocity * (1000 * self.config.translation_scale)
        return self.solve(action.target, hand_velocity=velocity)


def replay(rows, config, delay_ms=0., drop_every=0, *, controller=None, filter_mode=None):
    cfg = replace(config, calibration_stream_id=None)
    now = 0.
    strict = False
    planner = None
    basis = cfg.basis
    backend = None
    count = 0
    for row in rows:
        if row.get("event") in ("session", "alignment") or planner is None:
            if row.get("event") == "session":
                strict = row.get("mode") == "live"
                for name in ("translation_scale", "rotation_scale", "rotation_only_scale",
                             "tracking_controller", "pose_filter", "adaptive_tracking",
                             "velocity_following", "qp_jerk_weight", "qp_speed_deg_s"):
                    if row.get(name) is not None:
                        setattr(cfg, name, row[name])
            if row.get("event") == "alignment":
                basis = np.asarray(row["basis"], dtype=float)
                cfg.calibration_stream_id = row.get("stream_id") if strict else None
                cfg.calibration_reference_space = row.get("reference_space")
            if controller:
                cfg.tracking_controller = controller
            if filter_mode:
                cfg.pose_filter = cfg.adaptive_tracking = filter_mode == "on"
            if not cfg.adaptive_tracking and cfg.tracking_controller != "current":
                raise ValueError("QP 需要自适应滤波")
            planner = TeleopPlanner(cfg, strict=strict, clock=lambda: now,
                                    rotation_only=row.get("rotation_only", row.get("force_rotation_only", False)))
            backend = None
        if "snapshot" not in row:
            continue
        count += 1
        now = row.get("adopted_monotonic", now + .03)
        snap = None if drop_every and count % drop_every == 0 else row["snapshot"]
        if snap:
            age = (row.get("input_age_ms") or 0.) + delay_ms
            snap = dict(snap, received_monotonic=time.monotonic() - age / 1000.)
        frame = None
        if all(row.get(k) is not None for k in ("tool_value", "actual_joint_deg", "actual_tcp", "feedback_stamp")):
            if backend is None:
                backend = RecordedBackend(cfg, row["tool_value"])
            frame = dict(QActual=np.asarray(row["actual_joint_deg"]), ToolVectorActual=np.asarray(row["actual_tcp"]),
                         TimeStamp=row["feedback_stamp"])
            backend.frame = frame
        else:
            backend = None
        cfg.basis = PREVIEW_BASIS if row.get("preview_fallback") else basis
        start = time.perf_counter()
        goal = None
        try:
            origin = backend.get_tcp if backend else lambda: preview_origin(cfg)
            action = planner.update(snap, origin, feedback=frame)
            if action.kind == "base" and backend:
                goal = backend.base_target(planner.j1_velocity, action.j1_dt)
            elif action.kind == "lift" and backend:
                goal = backend.solve(action.target)
            elif action.kind == "pose" and backend:
                if backend.last_joint is None:
                    backend.get_tcp()
                goal = backend.candidate(action, planner)
            if action.kind == "gripper" or row.get("state") == "gripping":
                planner.reset("离线忽略夹爪操作")
        except ValueError as exc:
            action = planner.reset(str(exc), "reclutch")
        yield dict(seq=row.get("seq"), action=action.kind, reason=action.reason,
                   target_tcp=None if action.target is None else action.target.tolist(),
                   candidate_deg=None if goal is None else goal.tolist(),
                   elapsed_ms=(time.perf_counter() - start) * 1000)
    if not count:
        raise ValueError("缺少手柄快照，请使用新版日志。旧日志仍可用 analyze_teleop_log.py 分析。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("log", type=Path)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--controller", choices=["current", "qp", "qp-baseline"])
    parser.add_argument("--delay-ms", type=float, default=0.)
    parser.add_argument("--drop-every", type=int, default=0)
    parser.add_argument("--filter", choices=["on", "off"])
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.delay_ms < 0 or args.drop_every < 0 or not np.isfinite(args.delay_ms):
        parser.error("延迟和丢帧间隔必须非负且有限")
    try:
        with args.log.open(encoding="utf-8") as source:
            for row in replay(map(json.loads, source), cfg, args.delay_ms, args.drop_every,
                              controller=args.controller, filter_mode=args.filter):
                print(json.dumps(row, ensure_ascii=False))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
