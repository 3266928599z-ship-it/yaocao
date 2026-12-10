#!/usr/bin/env python3
"""Read-only DOBOT TCP/IP V4.6 feedback parser and diagnostics.

Firmware 4.6.2.4 was confirmed in DobotStudio Pro on 2026-11-30.
Field offsets: official Dobot TCP/IP interface V4.6.0, chapter 3.
Only the documented feedback port is used; this module has no command sender.
"""
from datetime import datetime, timezone
import socket
import time

import numpy as np


ROBOT_IP = "192.168.1.101"
FEEDBACK_PORT = 30004
FRAME_SIZE = 1440
FRAME_SIGNATURE = 0x0123456789ABCDEF
# Explicit offsets are intentional: V4 reuses several V3 reserved bytes.
_FIELDS = (
    ("MessageSize", "<u2", 0),
    ("RobotMode", "<u8", 24),
    ("TimeStamp", "<u8", 32),
    ("RunTime", "<u8", 40),
    ("TestValue", "<u8", 48),
    ("SpeedScaling", "<f8", 64),
    ("VRobot", "<f8", 88),
    ("IRobot", "<f8", 96),
    ("ProgramState", "<f8", 104),
    ("SafetyIOIn", ("u1", 2), 112),
    ("SafetyIOOut", ("u1", 2), 114),
    ("QTarget", ("<f8", 6), 192),
    ("QDTarget", ("<f8", 6), 240),
    ("MTarget", ("<f8", 6), 384),
    ("QActual", ("<f8", 6), 432),
    ("QDActual", ("<f8", 6), 480),
    ("IActual", ("<f8", 6), 528),
    ("ToolVectorActual", ("<f8", 6), 624),
    ("User", "u1", 1012),
    ("Tool", "u1", 1013),
    ("RunQueuedCmd", "u1", 1014),
    ("PauseCmdFlag", "u1", 1015),
    ("VelocityRatio", "u1", 1016),
    ("AccelerationRatio", "u1", 1017),
    ("BrakeStatus", "u1", 1025),
    ("EnableStatus", "u1", 1026),
    ("DragStatus", "u1", 1027),
    ("RunningStatus", "u1", 1028),
    ("ErrorStatus", "u1", 1029),
    ("JogStatusCR", "u1", 1030),
    ("CRRobotType", "u1", 1031),
    ("CollisionState", "u1", 1038),
    ("CurrentCommandId", "<u8", 1112),
    ("MActual", ("<f8", 6), 1120),
    ("Load", "<f8", 1168),
    ("UserValue", ("<f8", 6), 1200),
    ("ToolValue", ("<f8", 6), 1248),
    ("ActualQuaternion", ("<f8", 4), 1384),
    ("SafetyState", "u1", 1420),
)
FEEDBACK_DTYPE = np.dtype({"names": [f[0] for f in _FIELDS],
                           "formats": [f[1] for f in _FIELDS],
                           "offsets": [f[2] for f in _FIELDS],
                           "itemsize": FRAME_SIZE})


def receive_frame(conn):
    packet = bytearray(FRAME_SIZE)
    view = memoryview(packet)
    count = 0
    while count < FRAME_SIZE:
        n = conn.recv_into(view[count:])
        if not n:
            raise ConnectionError("V4 feedback connection closed")
        count += n
    return packet


def parse_frame(packet):
    if len(packet) != FRAME_SIZE:
        raise ValueError("V4 feedback frame size mismatch")
    frame = np.frombuffer(packet, dtype=FEEDBACK_DTYPE, count=1)[0]
    if int(frame["MessageSize"]) != FRAME_SIZE or int(frame["TestValue"]) != FRAME_SIGNATURE:
        raise ValueError("V4 feedback header signature mismatch")
    for name in ("QActual", "QDActual", "ToolVectorActual"):
        if not np.isfinite(frame[name]).all():
            raise ValueError(f"Invalid feedback field {name}")
    return frame


def safety_bits(value):
    """Documented low-active bits. Only diagnostic labels, not stop validation."""
    value = int(value) & 0xff
    return {"estop_reported": not bool(value & (1 << 0)),
            "protective_stop_reported": not bool(value & (1 << 1)),
            "reduced_mode_reported": not bool(value & (1 << 2)),
            "system_estop_reported": not bool(value & (1 << 5)),
            "user_estop_reported": not bool(value & (1 << 6))}


def status_text(frame):
    keys = {"mode": "RobotMode", "enabled": "EnableStatus", "alarm": "ErrorStatus",
            "drag": "DragStatus", "running": "RunningStatus", "collision": "CollisionState"}
    out = " ".join(f"{label}={int(frame[field])}" for label, field in keys.items())
    return f"{out} safety=0x{int(frame['SafetyState']):02x} estop_reported={int(safety_bits(frame['SafetyState'])['estop_reported'])}"


def main():
    with socket.create_connection((ROBOT_IP, FEEDBACK_PORT), timeout=3) as conn:
        conn.settimeout(2)
        t0 = time.monotonic()
        frames = [parse_frame(receive_frame(conn)) for _ in range(25)]
        elapsed = time.monotonic()-t0
    f = frames[-1]
    print(f"V4 valid feedback frames: {len(frames)}/25; observed rate ~{len(frames)/elapsed:.1f} Hz")
    print(status_text(f))
    print("SafetyState (documented interpretation):", safety_bits(f["SafetyState"]))
    print("Controller timestamp UTC:", datetime.fromtimestamp(int(f["TimeStamp"])/1000, timezone.utc).isoformat())
    print("Joint position (deg):", np.round(f["QActual"], 5).tolist())
    print("Joint velocity (deg/s):", np.round(f["QDActual"], 5).tolist())
    print("Joint torque raw:", np.round(f["MActual"], 5).tolist())
    print("TCP actual:", np.round(f["ToolVectorActual"], 5).tolist())
    print("Tool index:", int(f["Tool"]), "Tool parameters:", f["ToolValue"].tolist())
    print("Raw robot type:", int(f["CRRobotType"]))


if __name__ == "__main__":
    main()
