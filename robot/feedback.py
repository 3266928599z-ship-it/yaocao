from nova2_feedback_v4 import FEEDBACK_PORT
from nova2_feedback_v4 import parse_frame
from nova2_feedback_v4 import receive_frame
import socket
import threading
import time
from core.config import (
    MAX_FEEDBACK_AGE_S,
)


class RobotFeedback:
    """Publish only advancing samples from the V4 feedback socket."""
    def __init__(self, ip):
        self.ip = ip
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self.receive, daemon=True)
        self.last = None
        self.error = None

    def receive(self):
        try:
            with socket.create_connection((self.ip, FEEDBACK_PORT), timeout=2) as conn:
                conn.settimeout(0.5)
                previous = None
                while not self.stop.is_set():
                    frame = parse_frame(receive_frame(conn))
                    stamp = int(frame["TimeStamp"])
                    if previous is not None:
                        if stamp < previous:
                            raise ValueError("V4 反馈时间戳回退。")
                        if stamp > previous:
                            self.last = (time.monotonic(), frame)
                        elif self.last is not None:
                            # Observe flag changes even on duplicates, but do not renew freshness.
                            self.last = (self.last[0], frame)
                    previous = stamp
        except (OSError, ValueError) as exc:
            self.error = exc

    def latest(self):
        if self.error is not None:
            raise ConnectionError(f"机械臂反馈中断：{self.error}")
        last = self.last
        if last is None or time.monotonic() - last[0] > MAX_FEEDBACK_AGE_S:
            raise ValueError("机械臂反馈未就绪或过期。")
        return last[1]

    def __enter__(self):
        self.thread.start()
        deadline = time.monotonic() + 3
        while self.last is None and self.error is None and time.monotonic() < deadline:
            time.sleep(0.02)
        try:
            self.latest()
        except (OSError, ValueError):
            self.stop.set()
            self.thread.join(timeout=1)
            raise
        return self

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join(timeout=1)
