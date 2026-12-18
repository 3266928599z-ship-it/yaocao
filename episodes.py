"""Offline only. No connections to Nova 2."""

import shutil
import argparse, json, collections, time
from pathlib import Path
import cv2, numpy as np
import pyarrow as pa, pyarrow.parquet as pq
from capture import save


def read(p):
    return json.loads(p.read_text())


def streams(p):
    data = collections.defaultdict(list)
    with (p / "streams.jsonl").open() as f:
        for line in f:
            r = json.loads(line)
            data[r["k"]].append(r)
    return data


def align(p):
    (p / "aligned.parquet").unlink(missing_ok=True)
    d = streams(p)
    cfg = read(p / "metadata.json")["config"]
    result = read(p / "result.json")
    errors = []
    warn = []
    stats = {}
    if result.get("error") or result.get("dropped") or d["fault"]:
        errors.append("recorder fault/drop")
    if any(x["mode"] == "lost" for x in d["mode"]):
        warn.append("tracking lost")
    names = ["cam0", "cam1", "state", "action", "grip"]
    t = {k: np.array([r["t"] for r in d[k]], dtype=np.int64) for k in names}
    for k, v in t.items():
        if not len(v):
            raise ValueError("missing " + k)
        if np.any(np.diff(v) < 0):
            raise ValueError("clock reversal " + k)
    for i, k in enumerate(names[:2]):
        v = t[k]
        interval = 1e9 / cfg["camera_fps"][i]
        gaps = np.diff(v)
        lost = int(np.maximum(0, np.rint(gaps / interval) - 1).sum())
        rate = lost / (lost + len(v))
        stats[k + "_drop"] = rate
        if rate >= cfg["max_drop"] or np.any(gaps <= 0):
            errors.append(k + " frame gap")
        shape = None
        for r in d[k]:
            img = cv2.imread(str(p / r["file"]))
            if img is None or (shape and img.shape != shape):
                raise ValueError("invalid " + r["file"])
            shape = img.shape
            if img.max() < 5:
                errors.append(k + " black frame")
        stats[k + "_shape"] = shape
    if np.max(np.diff(t["state"]), initial=0) > 100e6:
        errors.append("feedback gap")
    step = round(1e9 / cfg["fps"])
    a = max(t[k][0] for k in names[:3])
    b = min(t[k][-1] for k in names[:3])
    if any(
        abs(t[k][0] - a) > 2 * step or abs(t[k][-1] - b) > 2 * step for k in names[:3]
    ):
        errors.append("unequal stream coverage")
    ticks = np.arange(a, b + 1, step, dtype=np.int64)
    if len(ticks) < 2:
        raise ValueError("no usable overlap")

    def near(v):
        j = np.searchsorted(v, ticks).clip(0, len(v) - 1)
        h = (j - 1).clip(0)
        return np.where(abs(v[h] - ticks) <= abs(v[j] - ticks), h, j)

    idx = {k: near(t[k]) for k in names[:3]}
    stamps = [t[k][idx[k]] for k in names[:3]]
    for key, x in [
        ("cams", stamps[0] - stamps[1]),
        ("cam0_state", stamps[0] - stamps[2]),
        ("cam1_state", stamps[1] - stamps[2]),
    ]:
        stats[key + "_p95_ms"] = float(np.percentile(abs(x), 95) / 1e6)
        if stats[key + "_p95_ms"] > cfg["max_skew_ms"]:
            errors.append(key + " skew")
    for k in names[3:]:
        idx[k] = np.searchsorted(t[k], ticks, side="right") - 1
    stops = np.array([r["t"] for r in d["stop"]], dtype=np.int64)
    rows = []
    for j, tick in enumerate(ticks):
        s = d["state"][idx["state"][j]]
        gi = idx["grip"][j]
        ai = idx["action"][j]
        if gi < 0:
            raise ValueError("missing initial gripper")
        g = d["grip"][gi]
        lo, hi = g["limits"]
        if hi <= lo:
            raise ValueError("invalid calibration")
        q = s["q"]
        hold = ai < 0 or tick - t["action"][ai] > 2 * step
        stop_index = np.searchsorted(stops, tick, side="right") - 1
        if stop_index >= 0 and stops[stop_index] > t["action"][ai]:
            hold = True
        target = q if hold else d["action"][ai]["q"]
        state = [*np.deg2rad(q), (g["actual"] - lo) / (hi - lo)]
        action = [*np.deg2rad(target), (g["target"] - lo) / (hi - lo)]
        for v in [state, action]:
            if len(v) != 7 or not np.isfinite(v).all() or not 0 <= v[-1] <= 1:
                raise ValueError("invalid vector")
        rows.append(
            dict(
                t=int(tick),
                timestamp=j / cfg["fps"],
                state=state,
                action=action,
                hold=bool(hold),
                grip_age_ms=float(tick - g["t"]) / 1e6,
                **{k: d[k][idx[k][j]]["file"] for k in names[:2]}
            )
        )
    if np.max(np.ptp([x["state"] for x in rows], axis=0)) < 0.001:
        warn.append("static")
    if all(x["hold"] for x in rows):
        errors.append("no aligned commands")
    stats.update(frames=len(rows), seconds=len(rows) / cfg["fps"])
    pq.write_table(pa.Table.from_pylist(rows), p / "aligned.parquet")
    return dict(
        quality="FAIL" if errors else "WARNING" if warn else "PASS",
        errors=sorted(set(errors)),
        warnings=warn,
        **stats
    )


def check(p):
    try:
        r = align(p)
    except Exception as e:
        r = {"quality": "FAIL", "errors": [str(e)]}
    save(p / "quality.json", r)
    return r


def review(p):
    rows = pq.read_table(p / "aligned.parquet").to_pylist()
    n = len(rows)
    delay = round(1000 / read(p / "metadata.json")["config"]["fps"])
    i = 0
    pause = True
    speed = 1
    cv2.namedWindow("review")
    cv2.createTrackbar("frame", "review", 0, n - 1, lambda v: None)
    y = np.array([[r["state"], r["action"]] for r in rows])
    lo = y.min(axis=(0, 1))
    span = np.maximum(0.001, y.max(axis=(0, 1)) - lo)
    chart = np.zeros((280, 960, 3), np.uint8)
    for j in range(7):
        for c, color in enumerate([(0, 255, 0), (0, 140, 255)]):
            pts = np.c_[
                np.linspace(0, 959, n),
                40 * j + 36 - 32 * (y[:, c, j] - lo[j]) / span[j],
            ]
            cv2.polylines(chart, [pts.astype(np.int32)], False, color)
        cv2.putText(
            chart,
            "J" + str(j + 1) if j < 6 else "Grip",
            (3, 40 * j + 18),
            0,
            0.45,
            (255, 255, 255),
        )
    for e in streams(p)["fault"]:
        x = int(np.interp(e["t"], [rows[0]["t"], rows[-1]["t"]], [0, 959]))
        cv2.line(chart, (x, 0), (x, 279), (0, 0, 255), 2)
    while True:
        i = cv2.getTrackbarPos("frame", "review")
        r = rows[i]
        panel = chart.copy()
        x = round(959 * i / (n - 1))
        cv2.line(panel, (x, 0), (x, 279), (255, 255, 255))
        pics = np.hstack(
            [
                cv2.resize(cv2.imread(str(p / r[k])), (480, 320))
                for k in ("cam0", "cam1")
            ]
        )
        cv2.imshow("review", np.vstack([pics, panel]))
        k = cv2.waitKey(40 if pause else max(1, int(delay / speed))) & 255
        if k in (27, 113):
            break
        if k == 32:
            pause = not pause
        if k == ord("v"):
            speed = {1: 2, 2: 0.5, 0.5: 1}[speed]
        if k in (97, 100):
            pause = True
            i += 1 if k == 100 else -1
        elif not pause:
            i += 1
        else:
            continue
        if i >= n:
            pause = True
        cv2.setTrackbarPos("frame", "review", min(n - 1, max(0, i)))
    cv2.destroyAllWindows()


def export(paths, out):
    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset

    ds = None
    for p in paths:
        m = read(p / "metadata.json")
        fps = m["config"]["fps"]
        if (
            read(p / "result.json")["result"] != "success"
            or check(p)["quality"] != "PASS"
        ):
            continue
        for r in pq.read_table(p / "aligned.parquet").to_pylist():
            frame = {k: np.asarray(r[k], np.float32) for k in ["state", "action"]}
            for k in ["cam0", "cam1"]:
                frame[k] = cv2.cvtColor(cv2.imread(str(p / r[k])), cv2.COLOR_BGR2RGB)
            frame = {
                "image": frame["cam0"],
                "wrist_image": frame["cam1"],
                "state": frame["state"],
                "actions": frame["action"],
            }
            if ds is None:
                rate = fps
                features = {
                    k: dict(
                        dtype="image" if v.ndim == 3 else "float32",
                        shape=v.shape,
                        names=(
                            ["height", "width", "channel"]
                            if v.ndim == 3
                            else ["j1", "j2", "j3", "j4", "j5", "j6", "gripper"]
                        ),
                    )
                    for k, v in frame.items()
                }
                ds = LeRobotDataset.create(
                    repo_id=out, robot_type="nova2", fps=fps, features=features
                )
            if fps != rate:
                raise ValueError("mixed fps")
            ds.add_frame({**frame, "task": m["instruction"]})
        ds.save_episode()
    if ds is None:
        raise ValueError("no eligible episodes")
    if hasattr(ds, "finalize"):
        ds.finalize()


def recover(p):
    if (p / "result.json").exists():
        return
    src = p / "streams.jsonl"
    if src.exists():
        with (p / "recovered.jsonl").open("w") as out, src.open() as source:
            for line in source:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue
                if "file" not in r or (p / r["file"]).is_file():
                    out.write(line.strip() + "\n")
    save(p / "result.json", dict(result="interrupted", error="recovered"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "cmd", choices=["check", "stats", "recover", "review", "export", "label"]
    )
    ap.add_argument("path", type=Path)
    ap.add_argument("--repo")
    ap.add_argument("--task")
    ap.add_argument("--date")
    ap.add_argument("--operator")
    ap.add_argument("--quality")
    ap.add_argument("--result")
    ap.add_argument("--reason", default="")
    args = ap.parse_args()
    p = args.path
    if args.cmd == "review":
        review(p)
        quit()
    if args.cmd == "label":
        r = read(p / "result.json")
        if (
            args.result not in ("failed", "success", "discarded")
            or r["result"] == "interrupted"
        ):
            ap.error("invalid label")
        r.setdefault("history", []).append([time.time(), r["result"], args.reason])
        r["result"] = args.result
        save(p / "result.json", r)
        quit()
    paths = []
    counts = collections.Counter()
    seconds = 0
    for e in sorted(p.glob("episode_*")):
        if args.cmd == "recover":
            recover(e)
            continue
        if not (e / "metadata.json").exists() or not (e / "result.json").exists():
            continue
        m = read(e / "metadata.json")
        r = read(e / "result.json")
        q = (
            check(e)
            if args.cmd == "check"
            else read(e / "quality.json") if (e / "quality.json").exists() else {}
        )
        tags = dict(
            task=m["task"],
            operator=m["operator"],
            date=m["date"][:10],
            quality=q.get("quality", "unchecked"),
            result=r["result"],
        )
        if any(getattr(args, k) and getattr(args, k) != v for k, v in tags.items()):
            continue
        paths.append(e)
        counts[tags["result"]] += 1
        seconds += q.get("seconds", 0)
        if tags["result"] == "success" and tags["quality"] == "PASS":
            counts["usable"] += 1
        print(e.name, tags, q.get("errors", []))
    print(
        dict(counts),
        len(paths),
        "episodes",
        seconds / max(1, len(paths)),
        "avg seconds",
        shutil.disk_usage(p).free,
        "free bytes",
    )
    if args.cmd == "export":
        if not args.repo:
            ap.error("--repo required")
        export(paths, args.repo)
