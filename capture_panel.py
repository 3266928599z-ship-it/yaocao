"""Local preview and offline dataset browser. No robot connection."""

import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import subprocess, sys, json, threading, queue, time
from pathlib import Path
import cv2
from capture import root, save


class Panel:
    def __init__(self, w):
        self.w = w
        w.title("Nova 2  |  相机与数据管理")
        self.q = queue.Queue(2)
        self.stop = threading.Event()
        self.cfg = json.loads((root / "recording_config.json").read_text())
        self.inputs = []
        self.views = []
        self.worker = None
        for i, src in enumerate(self.cfg["cameras"]):
            group = ttk.LabelFrame(w, text=["环境 RGB", "第二路 RGB"][i])
            group.grid(row=0, column=i)
            v = tk.StringVar(value=str(src))
            self.inputs.append(v)
            ttk.Combobox(
                group,
                textvariable=v,
                values=["external"]
                + sorted(str(p) for p in Path("/dev").glob("video*")),
                width=42,
            ).pack()
            l = ttk.Label(
                group, text="选择视频节点，external 表示外部传帧", anchor="center"
            )
            l.pack()
            self.views.append(l)
        row = ttk.Frame(w)
        row.grid(row=1, columnspan=2)
        for title, fn in [
            ("预览", self.start),
            ("释放相机", self.stop.set),
            ("保存配置", self.persist),
            ("打开数据目录", self.browse),
            ("刷新", self.refresh),
            ("回放", self.review),
        ]:
            ttk.Button(row, text=title, command=fn).pack(side="left")
        self.status = tk.StringVar(
            value="单路预览时，另一路选 external。启动录制前请关闭预览窗口。"
        )
        ttk.Label(w, textvariable=self.status).grid(row=2, columnspan=2)
        cols = ("日期", "任务", "人员", "结果", "质检", "秒数")
        self.table = ttk.Treeview(w, columns=cols, show="headings")
        for k in cols:
            self.table.heading(k, text=k)
            self.table.column(k, width=125)
        self.table.grid(row=3, columnspan=2)
        self.folder = None
        w.protocol("WM_DELETE_WINDOW", self.close)
        self.poll()

    def close(self):
        self.stop.set()
        if self.worker and self.worker.is_alive():
            self.w.after(100, self.close)
        else:
            self.w.destroy()

    def sources(self):
        return [int(v.get()) if v.get().isdigit() else v.get() for v in self.inputs]

    def persist(self):
        src = self.sources()
        if src[0] == src[1] and src[0] != "external":
            return messagebox.showerror("配置错误", "请选择两个不同的 RGB 节点")
        save(root / "recording_config.json", dict(self.cfg, cameras=src))
        self.status.set("已保存。录制前释放相机。")

    def start(self):
        if self.worker and self.worker.is_alive():
            return
        self.stop.clear()
        self.worker = threading.Thread(
            target=self.read, args=(self.sources(),), daemon=True
        )
        self.worker.start()

    def read(self, src):
        cams = {}
        try:
            for i, s in enumerate(src):
                if s != "external":
                    cams[i] = cv2.VideoCapture(s)
            t = time.monotonic()
            n = 0
            while cams and not self.stop.is_set():
                frames = {}
                for i, cam in cams.items():
                    ok, img = cam.read()
                    if not ok:
                        raise RuntimeError(f"无法读取 {src[i]}")
                    frames[i] = cv2.imencode(".ppm", cv2.resize(img, (384, 240)))[
                        1
                    ].tobytes()
                n += 1
                if not self.q.full():
                    self.q.put(
                        (
                            frames,
                            f"{len(cams)} 路预览   {n/max(.001,time.monotonic()-t):.1f} FPS",
                        )
                    )
        except Exception as e:
            self.q.put(({}, str(e)))
        finally:
            for cam in cams.values():
                cam.release()

    def poll(self):
        while not self.q.empty():
            frames, msg = self.q.get()
            self.status.set(msg)
            for i, data in frames.items():
                l = self.views[i]
                l.photo = tk.PhotoImage(data=data, format="PPM")
                l.configure(image=l.photo)
        self.w.after(40, self.poll)

    def browse(self):
        folder = filedialog.askdirectory()
        if folder:
            self.folder = Path(folder)
            self.refresh()

    def refresh(self):
        if not self.folder:
            return
        self.table.delete(*self.table.get_children())
        total = good = size = 0
        for p in sorted(self.folder.glob("episode_*")):

            def get(name):
                f = p / (name + ".json")
                return json.loads(f.read_text()) if f.exists() else {}

            m = get("metadata")
            r = get("result").get("result", "unfinished")
            q = get("quality")
            total += 1
            good += int(r == "success" and q.get("quality") == "PASS")
            size += sum(f.stat().st_size for f in p.iterdir() if f.is_file())
            self.table.insert(
                "",
                0,
                iid=str(p),
                values=(
                    m.get("date", "")[:10],
                    m.get("task", ""),
                    m.get("operator", ""),
                    r,
                    q.get("quality", "-"),
                    q.get("seconds", "-"),
                ),
            )
        self.status.set(
            f"总计 {total} 条   有效 {good} 条   有效率 {good/max(1,total):.1%}   占用 {size/2**20:.1f} MiB"
        )

    def review(self):
        for p in self.table.selection():
            if (Path(p) / "aligned.parquet").exists():
                subprocess.Popen(
                    [sys.executable, str(root / "episodes.py"), "review", p]
                )


if __name__ == "__main__":
    w = tk.Tk()
    Panel(w)
    w.mainloop()
