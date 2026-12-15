"""Bounded, asynchronous JSONL diagnostics. Motion code never waits for disk."""
from collections import Counter, defaultdict, deque
import numpy as np
import json
import queue
import threading
import time


class Summary:
    """Bound memory even for all-day sessions. Count faults over the entire log."""
    def __init__(self):
        self.samples = defaultdict(lambda: deque(maxlen=10000))
        self.counts = Counter()
        self.maximum = {}

    def add(self, row):
        qp = row.get("tracking_qp") or {}
        if qp.get("status"):
            self.counts["qp_" + qp["status"]] += 1
        if row.get("overrun"):
            self.counts["overruns"] += 1
        if row.get("state") == "fault" or row.get("event") == "gripper_error":
            self.counts["errors"] += 1
        for name in ("cycle_ms", "cycle_jitter_ms", "ack_ms", "control_compute_ms", "stop_ms",
                     "input_age_ms", "relative_delay_ms", "jitter_ms", "tcp_error_mm", "qp_ms"):
            value = qp.get("compute_ms") if name == "qp_ms" else row.get(name)
            if isinstance(value, (int, float)) and np.isfinite(value):
                self.samples[name].append(value)
                self.maximum[name] = max(value, self.maximum.get(name, value))

    def report(self):
        result = {"counts": dict(self.counts), "percentile_window": 10000}
        for name, series in self.samples.items():
            p50, p95, p99 = np.percentile(series, [50, 95, 99]).tolist()
            result[name] = dict(p50=p50, p95=p95, p99=p99, max=self.maximum[name])
        return result


class Diagnostics:
    def __init__(self, path):
        self.file = path.open("x", encoding="utf-8")
        self.rows = queue.Queue(maxsize=512)
        self.dropped = 0
        self.worker = threading.Thread(target=self.write_rows)
        self.worker.start()

    def record(self, **data):
        try:
            self.rows.put_nowait(dict(monotonic_s=time.monotonic(), **data))
        except queue.Full:
            self.dropped += 1

    def write_rows(self):
        try:
            summary = Summary()
            with self.file:
                while True:
                    row = self.rows.get()
                    if row is None:
                        self.file.write(json.dumps({"dropped": self.dropped, "summary": summary.report()}) + "\n")
                        break
                    summary.add(row)
                    self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
        except (OSError, TypeError, ValueError) as exc:
            print(f"诊断日志写入失败：{exc}", flush=True)

    def close(self):
        while self.worker.is_alive():
            try:
                self.rows.put(None, timeout=.1)
                break
            except queue.Full:
                continue
        self.worker.join()
