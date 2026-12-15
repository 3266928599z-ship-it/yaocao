from contextlib import asynccontextmanager
from quest_webxr_server import validate_frame
from urllib.parse import urlsplit
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException
import asyncio
import json
import numpy as np
import ssl
import threading
import time
from core.config import (
    MAX_INPUT_AGE_S,
)


def check_hand_input(snapshot, strict=False):
    """Return the usable right input, or the reason it cannot drive tracking."""
    if not isinstance(snapshot, dict) or not snapshot.get("connected"):
        return None, "等待 Quest 数据，请在头显浏览器点「进入透视 AR」。"
    received = snapshot.get("received_monotonic")
    if received is not None:
        age = time.monotonic() - received
    else:
        if strict:
            return None, "手柄数据缺少接收时间。"
        age = snapshot.get("age_s")
    delay = snapshot.get("relative_delay_s", 0.)
    if not isinstance(delay, (float, int)) or not 0 <= delay <= MAX_INPUT_AGE_S:
        return None, "Quest 输入积压，请检查无线链路。"
    if age is None or not 0 <= age <= MAX_INPUT_AGE_S - delay:
        return None, "手柄数据过期，请保持 AR 页面在前台。"
    frame = snapshot.get("frame")
    if not validate_frame(frame):
        return None, "Quest 已连接，等待有效的 WebXR 追踪帧。"
    hand = frame["hands"]["right"]
    if hand is None:
        return None, "头显在传帧，右手柄尚未被追踪。请拿起右手柄并移入头显视野。"
    if strict and not any(p.startswith(("meta-quest-touch", "oculus-touch")) for p in hand["profiles"]):
        if "meta-fixed-hand" in hand["profiles"] or "generic-hand-select" in hand["profiles"]:
            return None, "当前是裸手追踪。请拿起右侧 Touch 手柄，轻晃唤醒，松开扳机和 A/B。"
        return None, f"右手输入尚未识别为 Touch 手柄（{', '.join(hand['profiles']) or '未知设备'}）。"
    if len(hand["buttons"]) < 6:
        return None, "右手柄按钮数据不完整。"
    if hand.get("emulated_position") is True or (strict and (
            hand.get("emulated_position") is not False or frame.get("head_emulated_position") is not False)):
        return None, "请让头显和右手柄恢复实际位置追踪。"
    if hand.get("mapping") not in ((None, "xr-standard") if not strict else ("xr-standard",)):
        return None, "右手柄未提供 xr-standard 按键映射。"
    if strict and snapshot.get("stream_id") is None:
        return None, "WebXR 暂未提供追踪会话标识。"
    return hand, ""


def fresh_hand(snapshot, strict=False):
    return check_hand_input(snapshot, strict)[0]


@asynccontextmanager
async def webxr_channel(url, channel, tls):
    parts = urlsplit(url)
    uri = f"wss://{parts.netloc}/ws/{channel}?{parts.query}"
    endpoint = f"{parts.netloc}/ws/{channel}"
    for attempt in range(2):
        try:
            ws = await connect(uri, origin=f"https://{parts.netloc}", ssl=tls, proxy=None,
                               open_timeout=4, close_timeout=.5, max_queue=2)
            break
        except (asyncio.TimeoutError, TimeoutError) as exc:
            if attempt:
                raise ConnectionError(f"WebXR {endpoint} 连续两次握手超时。请检查电脑上的接收服务。") from exc
            print(f"WebXR {endpoint} 首次握手超时，重新连接一次。", flush=True)
            await asyncio.sleep(.2)
        except (OSError, WebSocketException) as exc:
            raise ConnectionError(f"WebXR {endpoint} 建立连接失败：{exc}") from exc
    try:
        yield ws
    finally:
        await ws.close()


class InputReceiver:
    """Keep only the latest monitor frame so delayed commands aren't queued."""
    def __init__(self, url, cert):
        parts = urlsplit(url)
        if parts.scheme != "https" or not parts.query or not parts.hostname:
            raise ValueError("请使用 HTTPS 电脑监视器完整网址。")
        self.url = url
        self.context = ssl.create_default_context(cafile=str(cert))
        self.stop = threading.Event()
        self.ready = threading.Event()
        self.thread = threading.Thread(target=self.receive, daemon=True)
        self.last = None
        self.error = None
        self.hud = None
        self.previous_sample = None

    def accept_snapshot(self, snapshot):
        at = time.monotonic()
        hand = fresh_hand(snapshot, strict=True)
        previous = self.previous_sample
        self.previous_sample = None
        if hand is not None:
            frame = snapshot["frame"]
            stream = (snapshot.get("stream_id"), frame["reference_space"], snapshot.get("control_epoch"))
            position = np.asarray(hand["pose"]["position"])
            if previous is not None and previous[0] == stream and frame["seq"] > previous[1]:
                dt = (frame["time_ms"] - previous[2]) / 1000.
                if 0 < dt <= MAX_INPUT_AGE_S:
                    snapshot["hand_velocity_m_s"] = ((position - previous[3]) / dt).tolist()
            self.previous_sample = (stream, frame["seq"], frame["time_ms"], position)
        self.last = (at, snapshot)

    async def read_snapshots(self):
        async with webxr_channel(self.url, "teleop", self.context) as ws:
            # The service sends a snapshot even if the headset is asleep.
            try:
                first = await asyncio.wait_for(ws.recv(), 3)
            except asyncio.TimeoutError as exc:
                raise ConnectionError("WebXR /ws/teleop 握手成功，未收到服务的首个状态包。") from exc
            self.accept_snapshot(json.loads(first))
            self.ready.set()
            sender = asyncio.create_task(self.send_hud(ws))
            try:
                while not self.stop.is_set():
                    if sender.done():
                        await sender
                    try:
                        message = await asyncio.wait_for(ws.recv(), .1)
                    except asyncio.TimeoutError:
                        continue
                    self.accept_snapshot(json.loads(message))
            finally:
                sender.cancel()
                await asyncio.gather(sender, return_exceptions=True)

    async def send_hud(self, ws):
        # Keep only the newest status. A slow return channel must not stall tracking.
        previous = None
        sent_at = 0.
        while not self.stop.is_set():
            hud = self.hud
            now = time.monotonic()
            if hud is not None:
                stream, text, issued = hud
                if now - issued < 1 and ((stream, text) != previous or now - sent_at >= .5):
                    await ws.send(json.dumps({"stream_id": stream, "hud": text}))
                    previous = (stream, text)
                    sent_at = now
            else:
                previous = None
            await asyncio.sleep(.05)

    def receive(self):
        try:
            asyncio.run(self.read_snapshots())
        except (OSError, ValueError, WebSocketException) as exc:
            self.error = exc
        finally:
            self.ready.set()

    def latest(self):
        if self.error:
            raise ConnectionError(f"WebXR 接收中断：{self.error}")
        if self.last is None:
            return None
        at, value = self.last
        if time.monotonic() - at > MAX_INPUT_AGE_S:
            return None
        if value.get("received_monotonic") is None and value.get("age_s") is not None:
            value = dict(value, age_s=value["age_s"] + time.monotonic() - at)
        return value

    def __enter__(self):
        self.thread.start()
        try:
            self.ready.wait()
            if self.error is not None:
                raise ConnectionError(f"WebXR 接收启动失败：{self.error}") from self.error
        except BaseException:
            self.stop.set()
            self.thread.join(timeout=1)
            raise
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=2)
