"""Observe WebXR snapshots locally without opening a robot connection."""
import asyncio
from collections import Counter
import json
import ssl
import time
from urllib.parse import urlsplit

import numpy as np
from websockets.exceptions import WebSocketException
from nova2_teleop import ROOT, check_hand_input, webxr_channel


async def measure(ws, duration=60):
    start = last = time.monotonic()
    previous = None
    intervals = []
    source = []
    reasons = Counter()
    counts = Counter()
    prior_reason = ""
    connected = None
    baseline = None
    while (remaining := start + duration - time.monotonic()) > 0:
        try:
            state = json.loads(await asyncio.wait_for(ws.recv(), remaining))
        except asyncio.TimeoutError:
            break
        if baseline is None:
            baseline = state
        if connected and not state["connected"]:
            counts["断开"] += 1
        connected = state["connected"]
        frame = state["frame"]
        stamp = state["received_monotonic"]
        if not connected or not frame or stamp is None or stamp < start or stamp <= last:
            continue
        counts["观察帧"] += 1
        intervals.append((stamp - last) * 1000)
        last = stamp
        if previous and previous["stream_id"] == state["stream_id"]:
            old = previous["frame"]
            delta = frame["seq"] - old["seq"]
            if delta > 0:
                elapsed = frame["time_ms"] - old["time_ms"]
                if elapsed > 0:
                    source.append((delta, elapsed))
                counts["服务收到"] += max(0, state["count"] - previous["count"])
                counts["头显时间间隔超限"] += elapsed > 200
        previous = state
        hand, reason = check_hand_input(state, strict=True)
        if hand is None and reason != prior_reason:
            reasons[reason] += 1
        prior_reason = reason if hand is None else ""
    intervals.append(max(0, start + duration - last) * 1000)
    print(f'观察到 {counts["观察帧"]} 帧，Quest 连接断开 {counts["断开"]} 次')
    if source:
        frames, milliseconds = np.sum(source, axis=0)
        print(f'同会话平均帧率：Quest 序号估算 {frames * 1000 / milliseconds:.1f} Hz，电脑接收 {counts["服务收到"] * 1000 / milliseconds:.1f} Hz')
    print('电脑观察到的更新间隔 P50/P95/最大值 (ms)：', np.round(np.percentile(intervals, [50,95,100]),1))
    print('超过 200 ms 的快照间隔：电脑端', sum(x > 200 for x in intervals), '头显时间戳', counts["头显时间间隔超限"])
    if baseline and "arrival_gaps" in baseline:
        print("服务端原始帧统计（合并快照前）")
        print("收到有效帧", state["count"] - baseline["count"],
              "拒绝帧", state["rejected"] - baseline["rejected"])
        print("超过 200 ms 的原始间隔：服务端接收", state["arrival_gaps"] - baseline["arrival_gaps"],
              "头显时间戳", state["capture_gaps"] - baseline["capture_gaps"])
    else:
        print("没有原始帧统计，请确认已重启新版 Quest 服务。")
    for reason, count in reasons.most_common():
        print(count, '段', reason)


async def main():
    url = input("粘贴终端 A 的电脑监视器完整网址 > ").strip()
    host = urlsplit(url).hostname
    if not host:
        raise ValueError("请粘贴完整网址")
    cert = ROOT / ".quest_webxr_tls" / (host.replace(".", "_") + ".crt")
    async with webxr_channel(url, "teleop", ssl.create_default_context(cafile=str(cert))) as ws:
        print("开始 60 秒只读检测，请保持 AR 页面在前台。", flush=True)
        await measure(ws)


if __name__ == "__main__":
    try:
        asyncio.run(main())
    except (WebSocketException, OSError, ValueError) as exc:
        raise SystemExit(f"检测中断：{exc}") from exc
