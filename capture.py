"""Optional recorder. No robot commands. Input images are BGR."""

import time, json, queue, threading, shutil, uuid
from datetime import datetime
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parent
active = None


def save(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def emit(kind, **fields):
    recorder = active
    if recorder:
        recorder.put(kind, fields)


def image(index, bgr, host_ns=None, device_stamp=None, seq=None):
    recorder = active
    if recorder and recorder.phase == "rec":
        recorder.frame(index, bgr, host_ns, device_stamp, seq)


class Recorder:
    def __init__(self, folder, task, operator, config=None):
        import cv2

        self.cfg = config or json.loads((root / "recording_config.json").read_text())
        import pyarrow.parquet

        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.meta = dict(
            task=task,
            instruction=json.loads((root / "tasks.json").read_text())[task],
            operator=operator,
            config=self.cfg,
            schema=1,
        )
        self.phase = "idle"
        self.note = "X 开始"
        self.q = queue.Queue(self.cfg["queue_size"])
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.threads = []
        self.prev = None
        self.both = None
        self.grip = None
        self.error = ""
        self.count = 0
        self.worker = threading.Thread(target=self.write, daemon=True)
        self.worker.start()
        for i, src in enumerate(self.cfg["cameras"]):
            if src != "external":
                th = threading.Thread(target=self.camera, args=(i, src), daemon=True)
                self.threads.append(th)
                th.start()

    def camera(self, i, src):
        import cv2

        cam = cv2.VideoCapture(src)
        try:
            n = 0
            while not self.stop.is_set():
                ok, bgr = cam.read()
                if not ok:
                    self.error = f"相机{i}断开"
                    self.put("fault", dict(reason=self.error))
                    return
                if self.phase == "rec":
                    self.frame(i, bgr, seq=n)
                n += 1
        finally:
            cam.release()

    def frame(self, i, bgr, host_ns=None, device_stamp=None, seq=None):
        stamp = time.monotonic_ns() if host_ns is None else int(host_ns)
        self.put(f"cam{i}", dict(t=stamp, device=device_stamp, seq=seq), bgr.copy())

    def put(self, k, d, img=None):
        with self.lock:
            if k == "grip":
                self.grip = dict(d, t=time.monotonic_ns())
            if self.phase != "rec":
                return
            d.setdefault("t", time.monotonic_ns())
            try:
                self.q.put_nowait((k, d, img))
            except queue.Full:
                self.count += 1

    def switch(self, cmd):
        with self.lock:
            if self.phase == "idle" and cmd == "start" and not self.error:
                self.phase = "starting"
                self.note = "准备录制"
                self.count = 0
                self.q.put_nowait(("begin", self.grip, None))
            elif self.phase == "rec" and cmd == "end":
                self.phase = "confirm"
                self.note = "X 成功 Y 失败 双键长按放弃"
            elif self.phase == "confirm" and cmd in (
                "success",
                "failed",
                "discarded",
                "interrupted",
            ):
                try:
                    self.q.put_nowait(("finish", cmd, None))
                except queue.Full:
                    return
                self.phase = "saving"
                self.note = "保存中"

    def buttons(self, snapshot):
        h = (((snapshot or {}).get("frame") or {}).get("hands") or {}).get("left") or {}
        b = h.get("buttons") or []
        if len(b) < 6:
            self.prev = None
            self.both = None
            return
        keys = tuple(bool(x["pressed"]) for x in b[4:6])
        if all(keys) and self.phase == "confirm":
            self.both = self.both or time.monotonic()
            if time.monotonic() - self.both >= 1.5:
                self.switch("discarded")
        else:
            self.both = None
            if self.prev == (False, False) and any(keys) and not all(keys):
                self.switch(
                    ("success" if keys[0] else "failed")
                    if self.phase == "confirm"
                    else ("start" if keys[0] else "end")
                )
        self.prev = keys

    def hud(self):
        if self.error:
            return self.error
        if self.phase == "rec":
            return f"REC {self.path.name[-6:]} {time.monotonic()-self.start:.1f}s 丢弃{self.count}"
        return self.note

    def write(self):
        import cv2

        f = None
        try:
            while True:
                item = self.q.get()
                if item is None:
                    return
                k, d, img = item
                if k == "begin":
                    if (
                        shutil.disk_usage(self.folder).free
                        < self.cfg["min_free_mb"] * 1024**2
                    ):
                        self.note = "磁盘空间不足"
                        self.phase = "idle"
                        continue
                    now = datetime.now().astimezone()
                    p = self.path = self.folder / (
                        "episode_" + now.strftime("%Y%m%d_%H%M%S_") + uuid.uuid4().hex
                    )
                    p.mkdir()
                    save(p / "metadata.json", dict(self.meta, date=now.isoformat()))
                    f = (p / "streams.jsonl").open("x", buffering=1)
                    n = [0, 0]
                    self.start = time.monotonic()
                    if d:
                        f.write(json.dumps(dict(d, k="grip", held=True)) + "\n")
                    self.phase = "rec"
                    continue
                if k == "finish":
                    f.close()
                    f = None
                    save(
                        p / "result.json",
                        dict(result=d, dropped=self.count, error=self.error),
                    )
                    from episodes import check

                    quality = check(p)["quality"]
                    self.note = f"{p.name[-6:]} {d} 已保存 {quality} X 开始"
                    self.phase = "idle"
                    continue
                if img is not None:
                    i = int(k[-1])
                    d["file"] = f"{k}_{n[i]:07}.jpg"
                    n[i] += 1
                    if not cv2.imwrite(
                        str(p / d["file"]), img, [cv2.IMWRITE_JPEG_QUALITY, 95]
                    ):
                        raise OSError("JPEG")
                f.write(
                    json.dumps(
                        dict(d, k=k), default=lambda a: a.tolist(), allow_nan=False
                    )
                    + "\n"
                )
        except Exception as exc:
            self.error = "写入异常 " + str(exc)
            self.phase = "error"
        finally:
            if f:
                f.close()

    def close(self):
        global active
        active = None
        self.stop.set()
        while (
            self.phase in ("starting", "rec", "confirm", "saving")
            and self.worker.is_alive()
        ):
            self.switch("end")
            self.switch("interrupted")
            time.sleep(0.02)
        if self.worker.is_alive():
            self.q.put(None)
            self.worker.join()
        for t in self.threads:
            t.join(1)
