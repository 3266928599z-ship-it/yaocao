import asyncio
import json
import time
import unittest
from unittest.mock import AsyncMock, patch

from nova2_teleop import InputReceiver
from quest_webxr_server import TrackingMonitor
from test_nova2_teleop import sample


class LinkTests(unittest.IsolatedAsyncioTestCase):
    async def test_blocked_hud_does_not_block_input(self):
        with patch("nova2_teleop.ssl.create_default_context"):
            receiver = InputReceiver("https://localhost/?k=test", "cert")
        receiver.hud = ("stream", "status", time.monotonic())
        sending = asyncio.Event()

        class Channel:
            seq = 0

            async def recv(self):
                self.seq += 1
                if self.seq == 3:
                    await sending.wait()
                    receiver.stop.set()
                return json.dumps(sample(self.seq))

            async def send(self, message):
                sending.set()
                await asyncio.sleep(5)

            async def close(self):
                pass

        with patch("core.receiver.connect", AsyncMock(return_value=Channel())):
            await asyncio.wait_for(receiver.read_snapshots(), 1)
        self.assertEqual(receiver.latest()["frame"]["seq"], 3)

    async def test_raw_gaps_survive_coalescing(self):
        monitor = TrackingMonitor()

        async def frames():
            for seq in (1, 2, 17, 18):
                yield json.dumps(sample(seq)["frame"])

        await monitor.publish(frames())
        state = monitor.snapshot()
        self.assertEqual(state["capture_gaps"], 1)
        self.assertEqual(state["arrival_gaps"], 0)
        self.assertEqual(state["count"], 4)
