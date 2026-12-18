"""Read a single local RGB stream. Does not import the robot SDK."""

import argparse, time, tempfile, cv2, numpy as np
from pathlib import Path


def probe(src, count):
    cam = cv2.VideoCapture(src)
    try:
        if not cam.isOpened():
            raise RuntimeError("无法打开相机，请检查 RGB 视频节点、权限及设备占用")
        stamps = []
        with tempfile.TemporaryDirectory() as folder:
            for i in range(count):
                ok, img = cam.read()
                stamps.append(time.monotonic_ns())
                if not ok or img.ndim != 3 or img.shape[-1] != 3 or img.max() < 5:
                    raise RuntimeError(f"无有效彩色帧 {i}")
                f = str(Path(folder) / f"{i}.jpg")
                if not cv2.imwrite(f, img) or cv2.imread(f).shape != img.shape:
                    raise RuntimeError("写入或解码失败")
        print(
            img.shape,
            count,
            "frames",
            round(1e9 / np.mean(np.diff(stamps)), 2),
            "read+disk FPS",
            np.percentile(np.diff(stamps), 95) / 1e6,
            "p95 ms",
        )
    finally:
        cam.release()


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("source")
    a.add_argument("--frames", default=120, type=int)
    args = a.parse_args()
    probe(int(args.source) if args.source.isdigit() else args.source, args.frames)
