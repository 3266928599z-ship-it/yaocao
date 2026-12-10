"""Bounded, asynchronous JSONL diagnostics. Motion code never waits for disk."""
import json
import queue
import threading
import time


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
            with self.file:
                while True:
                    row = self.rows.get()
                    if row is None:
                        self.file.write(json.dumps({"dropped": self.dropped}) + "\n")
                        break
                    self.file.write(json.dumps(row, ensure_ascii=False) + "\n")
        except OSError as exc:
            print(f"诊断日志写入失败：{exc}", flush=True)

    def close(self):
        while self.worker.is_alive():
            try:
                self.rows.put(None, timeout=.1)
                break
            except queue.Full:
                continue
        self.worker.join()
