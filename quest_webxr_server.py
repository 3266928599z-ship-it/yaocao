#!/usr/bin/env python3
"""LAN-only HTTPS/WebSocket monitor for Quest WebXR tracking data."""

import argparse
import asyncio
from core.inputs import DelayTracker, stick_command, trigger_active
import ipaddress
import json
import math
from pathlib import Path
import secrets
import ssl
import subprocess
import time
from urllib.parse import parse_qs, urlsplit

from websockets.asyncio.server import serve
from websockets.datastructures import Headers
from websockets.http11 import Response
from websockets.exceptions import ConnectionClosed


PAGE = Path(__file__).with_name("quest_webxr.html")


def vector(value, size):
    return (isinstance(value, list) and len(value) == size
            and all(type(x) in (int, float) and math.isfinite(x) for x in value))


def valid_pose(value):
    return (isinstance(value, dict) and vector(value.get("position"), 3)
            and vector(value.get("orientation"), 4)
            and abs(sum(x * x for x in value["orientation"]) - 1) < 0.05)


def validate_frame(frame):
    if not isinstance(frame, dict) or not valid_pose(frame.get("head")):
        return False
    if type(frame.get("seq")) is not int or frame["seq"] < 0:
        return False
    if not vector([frame.get("time_ms")], 1):
        return False
    if frame.get("reference_space") not in ("local", "local-floor"):
        return False
    reference_id = frame.get("reference_id")
    if reference_id is not None and (
        not isinstance(reference_id, str) or len(reference_id) != 24
        or any(ch not in "0123456789abcdef" for ch in reference_id)
    ):
        return False
    hands = frame.get("hands")
    if not isinstance(hands, dict) or set(hands) != {"left", "right"}:
        return False
    for hand in hands.values():
        if hand is None:
            continue
        if not isinstance(hand, dict) or not valid_pose(hand.get("pose")):
            return False
        buttons = hand.get("buttons")
        axes = hand.get("axes")
        if not isinstance(buttons, list) or len(buttons) > 32:
            return False
        if not isinstance(axes, list) or len(axes) > 16 or not vector(axes, len(axes)):
            return False
        profiles = hand.get("profiles")
        if not isinstance(profiles, list) or not all(isinstance(p, str) for p in profiles):
            return False
        for button in buttons:
            if (not isinstance(button, dict) or type(button.get("pressed")) is not bool
                    or type(button.get("touched")) is not bool
                    or not vector([button.get("value")], 1)
                    or not 0 <= button["value"] <= 1):
                return False
    return True


def describe_hand(hand):
    if hand is None:
        return "无追踪"
    xyz = ", ".join(f"{value:+.3f}" for value in hand["pose"]["position"])
    quat = ", ".join(f"{value:+.3f}" for value in hand["pose"]["orientation"])
    buttons = hand["buttons"]
    pressed = [str(i) for i, button in enumerate(buttons) if button["pressed"]]
    values = " ".join(f"{i}:{button['value']:.2f}" for i, button in enumerate(buttons))
    return f"xyz(m) [{xyz}]  xyzw [{quat}]  按键 [{','.join(pressed)}]  数值 {values}"


def held_control(frame):
    hand = frame["hands"]["right"]
    if (not hand or frame.get("head_emulated_position") is not False
            or hand.get("emulated_position") is not False or len(hand["buttons"]) < 6
            or hand.get("mapping") != "xr-standard"
            or not any(p.startswith(("meta-quest-touch", "oculus-touch")) for p in hand["profiles"])):
        return None
    buttons = hand["buttons"]
    trigger = buttons[0]
    if trigger_active(trigger, following=True):
        return "pose"
    if trigger["pressed"] or trigger["value"] > .3:
        return None
    if buttons[4]["pressed"] != buttons[5]["pressed"]:
        return "A" if buttons[4]["pressed"] else "B"
    if any(buttons[i]["pressed"] for i in (1, 4, 5)) or len(hand["axes"]) < 4:
        return None
    axis, speed = stick_command(hand)
    return (axis, speed < 0) if axis in ("base", "lift") else None


class TrackingMonitor:
    def __init__(self):
        self.listeners = set()
        self.delay = DelayTracker()
        self.relative_delay_s = 0.
        self.control_epoch = 0
        self.held = None
        self.source = None
        self.frame = None
        self.received = None
        self.count = 0
        self.rejected = 0
        self.capture_gaps = 0
        self.arrival_gaps = 0
        self.rate = 0.0
        self.stream_id = None
        self.calibration_instruction = ""
        self.report_at = time.monotonic()
        self.report_count = 0

    def notify(self):
        for event in self.listeners:
            event.set()

    def snapshot(self):
        age = None if self.received is None else time.monotonic() - self.received
        return {"connected": self.source is not None, "age_s": age,
                "relative_delay_s": self.relative_delay_s, "jitter_ms": self.delay.jitter_ms,
                "control_epoch": self.control_epoch, "count": self.count, "rejected": self.rejected, "hz": self.rate,
                "stream_id": self.stream_id, "received_monotonic": self.received,
                "capture_gaps": self.capture_gaps, "arrival_gaps": self.arrival_gaps,
                "frame": self.frame}

    async def publish(self, connection):
        if self.source is not None:
            await connection.close(1008, "Another Quest source is connected")
            return
        self.source = connection
        self.stream_id = secrets.token_hex(12)
        self.frame = self.received = None
        self.report_at = time.monotonic()
        self.report_count = self.count
        self.rate = 0.0
        print("Quest 网页已连接，等待沉浸式 WebXR 追踪帧。", flush=True)
        try:
            if self.calibration_instruction:
                await connection.send(json.dumps({"instruction": self.calibration_instruction}))
            async for message in connection:
                try:
                    frame = json.loads(message)
                    if not validate_frame(frame):
                        raise ValueError("Invalid frame")
                    json.dumps(frame, allow_nan=False)
                except (ValueError, TypeError, OverflowError):
                    self.rejected += 1
                    continue
                now = time.monotonic()
                # Count gaps before teleop listeners coalesce a burst into one snapshot.
                if self.frame is not None:
                    self.arrival_gaps += int(now - self.received > .2)
                    if frame.get("reference_id") == self.frame.get("reference_id"):
                        self.capture_gaps += int(frame["time_ms"] - self.frame["time_ms"] > 200)
                if frame.get("reference_id"):
                    self.stream_id = frame["reference_id"]
                if self.frame is None or frame.get("reference_id") != self.frame.get("reference_id"):
                    self.delay = DelayTracker()
                delay = self.delay.observe(frame["time_ms"], now)
                if (delay > .2) != (self.relative_delay_s > .2):
                    self.control_epoch += 1
                self.relative_delay_s = delay
                held = held_control(frame)
                if (self.held is not None and self.held != held or self.frame is not None and (
                        frame["seq"] <= self.frame["seq"] or
                        not 0 < frame["time_ms"] - self.frame["time_ms"] <= 200 or
                        now - self.received > .2)):
                    self.control_epoch += 1
                self.held = held
                self.frame = frame
                self.received = now
                self.count += 1
                self.notify()
                if now - self.report_at >= 1:
                    self.rate = (self.count - self.report_count) / (now - self.report_at)
                    self.report_count = self.count
                    self.report_at = now
                    print(f"\n{self.rate:.1f} Hz | 帧 {self.count} | {frame['reference_space']}"
                          f"\n左: {describe_hand(frame['hands']['left'])}"
                          f"\n右: {describe_hand(frame['hands']['right'])}", flush=True)
        except ConnectionClosed:
            pass
        finally:
            self.control_epoch += 1
            self.held = None
            self.source = None
            self.notify()
            self.rate = 0.0
            print("Quest 追踪连接已断开。", flush=True)

    async def view(self, connection, interval=0.1):
        try:
            while True:
                await connection.send(json.dumps(self.snapshot(), allow_nan=False))
                await asyncio.sleep(interval)
        except ConnectionClosed:
            pass

    async def teleop(self, connection):
        async def forward_status():
            async for message in connection:
                data = json.loads(message)
                if not isinstance(data, dict):
                    continue
                text = data.get("hud")
                if (self.source and self.stream_id and data.get("stream_id") == self.stream_id
                        and isinstance(text, str) and len(text) <= 300):
                    try:
                        await self.source.send(json.dumps({"hud": text, "stream_id": self.stream_id}))
                    except ConnectionClosed:
                        pass
        changed = asyncio.Event()
        self.listeners.add(changed)
        reader = asyncio.create_task(forward_status())
        reader.add_done_callback(lambda _: changed.set())
        try:
            while not reader.done():
                changed.clear()
                await connection.send(json.dumps(self.snapshot(), allow_nan=False))
                await changed.wait()
        finally:
            self.listeners.discard(changed)
            reader.cancel()
            await asyncio.gather(reader, return_exceptions=True)

    async def calibration(self, connection):
        async for message in connection:
            try:
                instruction = json.loads(message).get("instruction")
            except (ValueError, AttributeError):
                continue
            if not isinstance(instruction, str) or len(instruction) > 300:
                continue
            self.calibration_instruction = instruction
            if self.source is not None:
                try:
                    await self.source.send(json.dumps({"instruction": instruction}, ensure_ascii=False))
                except ConnectionClosed:
                    pass


def make_response(status, reason, content, content_type="text/plain; charset=utf-8"):
    return Response(status, reason, Headers([
        ("Content-Type", content_type),
        ("Content-Length", str(len(content))),
        ("Cache-Control", "no-store"),
        ("X-Content-Type-Options", "nosniff"),
        ("Referrer-Policy", "no-referrer"),
    ]), content)


def tls_context(host, directory):
    directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    stem = host.replace(".", "_")
    certificate = directory / (stem + ".crt")
    key = directory / (stem + ".key")
    if not certificate.exists() or not key.exists():
        subprocess.run([
            "openssl", "req", "-x509", "-nodes", "-newkey", "rsa:2048",
            "-days", "365", "-subj", f"/CN={host}",
            "-addext", f"subjectAltName=IP:{host}",
            "-keyout", str(key), "-out", str(certificate),
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        key.chmod(0o600)
    context = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    context.minimum_version = ssl.TLSVersion.TLSv1_2
    context.load_cert_chain(certificate, key)
    return context, certificate


async def run(host, port, token, certificate_dir):
    monitor = TrackingMonitor()
    context, certificate = tls_context(host, certificate_dir)
    base = f"https://{host}:{port}"

    def authorized(path):
        return secrets.compare_digest(parse_qs(urlsplit(path).query).get("k", [""])[0], token)

    def process_request(connection, request):
        path = urlsplit(request.path).path
        if not authorized(request.path):
            return make_response(403, "Forbidden", "请使用终端显示的完整配对网址。".encode())
        if path in ("/", "/monitor"):
            return make_response(200, "OK", PAGE.read_bytes(), "text/html; charset=utf-8")
        if path in ("/ws/source", "/ws/monitor", "/ws/teleop", "/ws/calibration") and request.headers.get("Origin") == base:
            return None
        return make_response(404, "Not Found", b"Not found")

    async def handler(connection):
        path = urlsplit(connection.request.path).path
        if path == "/ws/source":
            await monitor.publish(connection)
        elif path == "/ws/calibration":
            await monitor.calibration(connection)
        elif path == "/ws/teleop":
            await monitor.teleop(connection)
        else:
            await monitor.view(connection)

    async with serve(handler, host, port, ssl=context, process_request=process_request,
                     max_size=16384, max_queue=4, compression=None):
        print(f"Quest 打开: {base}/?k={token}\n电脑监视器: {base}/monitor?k={token}", flush=True)
        print(f"本机自签名证书: {certificate}", flush=True)
        subprocess.run(["openssl", "x509", "-in", str(certificate),
                        "-noout", "-fingerprint", "-sha256"], check=True)
        print("服务已启动。仅接收 WebXR 数据。Ctrl+C 退出。", flush=True)
        await asyncio.Future()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Ubuntu Wi-Fi 的 IPv4 地址")
    parser.add_argument("--port", type=int, default=8443)
    parser.add_argument("--cert-dir", type=Path, default=PAGE.parent / ".quest_webxr_tls")
    parser.add_argument("--token", help="可选：复用已有局域网配对码")
    args = parser.parse_args()
    host = str(ipaddress.IPv4Address(args.host))
    try:
        asyncio.run(run(host, args.port, args.token or secrets.token_hex(4), args.cert_dir))
    except KeyboardInterrupt:
        print("\nWebXR 服务已退出。")


if __name__ == "__main__":
    main()
