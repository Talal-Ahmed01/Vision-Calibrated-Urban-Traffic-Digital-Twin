"""Builds the demo video: real annotated traffic on top, two NetLogo simulations below.

Top half:    data/processed/annotated.mp4 (YOLOv8 + ByteTrack counts from the Colab notebook).
Bottom half: the NetLogo junction under the fixed-time plan (left) and the adaptive plan (right),
             redrawn from a per-second trace of every car's position, with smooth motion between seconds.

The trace comes from the model's "demo-trace" BehaviorSpace experiment (180 s warm-up, then 180 s
recorded, aligned with the three minutes of video):
    & "C:\\Program Files\\NetLogo 7.0.4\\NetLogo_Console.exe" --headless ^
        --model "$PWD\\netlogo\\traffic_twin.nlogox" --experiment demo-trace ^
        --table data\\processed\\sim_trace.csv

Then, from the repo root:
    .venv\\Scripts\\python scripts\\make_demo_video.py
Output: data/processed/demo_side_by_side.mp4 (H.264, 1280x1360, 15 fps)
"""
import ast
import csv
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
VIDEO = ROOT / "data" / "processed" / "annotated.mp4"
TRACE = ROOT / "data" / "processed" / "sim_trace.csv"
OUT = ROOT / "data" / "processed" / "demo_side_by_side.mp4"

W, TOP_H, BOTTOM_H = 1280, 720, 640
PATCH = 11                     # pixels per NetLogo patch
WORLD = 25                     # world runs from -25 to 25
PANEL = (2 * WORLD + 1) * PATCH

BG = (24, 28, 32)
GRASS, ROAD, BOX, MARK = (44, 74, 44), (88, 92, 96), (62, 66, 70), (200, 180, 60)
ARM_COLORS = [(255, 150, 40), (80, 180, 235), (140, 210, 60), (170, 110, 220)]   # N, E, S, W (RGB)
LIGHT = {"green": (60, 200, 90), "yellow": (240, 200, 40), "red": (220, 60, 50)}

FONT_DIR = Path("C:/Windows/Fonts")
def font(size, bold=False):
    name = "segoeuib.ttf" if bold else "segoeui.ttf"
    try:
        return ImageFont.truetype(str(FONT_DIR / name), size)
    except OSError:
        return ImageFont.load_default()


def load_trace(path):
    """Returns {mode: [ {phase, queue, wait, cars: {id: (x, y, arm)}} per second ]}."""
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header_idx = next(i for i, r in enumerate(rows) if r and r[0] == "[run number]")
    header = rows[header_idx]
    col = {name: header.index(name) for name in header}
    car_col = next(i for i, h in enumerate(header) if h.startswith("[ (list who"))
    runs = {}
    for r in rows[header_idx + 1:]:
        mode = r[col["control-mode"]]
        cars = ast.literal_eval(r[car_col].replace(" ", ",").replace("][", "],[")) if r[car_col] != "[]" else []
        runs.setdefault(mode, []).append({
            "step": int(r[col["[step]"]]),
            "phase": r[col["phase"]],
            "queue": int(float(r[col["total-queue"]])),
            "wait": float(r[col["mean-wait"]]),
            "cars": {int(c[0]): (c[1], c[2], int(c[3])) for c in cars},
        })
    for steps in runs.values():
        steps.sort(key=lambda s: s["step"])
    return runs


def to_px(x, y):
    """Centre of patch (x, y) in panel pixels."""
    return (x + WORLD) * PATCH + PATCH / 2, (WORLD - y) * PATCH + PATCH / 2


def draw_static_panel():
    """Grass, roads, centre lines and the junction box (signals are drawn per frame)."""
    img = Image.new("RGB", (PANEL, PANEL), GRASS)
    d = ImageDraw.Draw(img)
    lo, hi = to_px(-1, 1)[0] - PATCH / 2, to_px(1, -1)[0] + PATCH / 2
    d.rectangle([0, lo, PANEL, hi], fill=ROAD)
    d.rectangle([lo, 0, hi, PANEL], fill=ROAD)
    mid = PANEL / 2
    for k in range(0, PANEL, 22):
        if not (lo - 4 < k < hi + 4):
            d.line([k, mid, k + 11, mid], fill=MARK, width=2)
            d.line([mid, k, mid, k + 11], fill=MARK, width=2)
    d.rectangle([lo, lo, hi, hi], fill=BOX)
    return img


def light_states(phase):
    """Light colour for arms N, E, S, W from the phase name."""
    axis, state = phase.split("-")
    ns = state if axis == "NS" else "red"
    ew = state if axis == "EW" else "red"
    return [ns, ew, ns, ew]


def draw_panel(static, step_a, step_b, alpha):
    img = static.copy()
    d = ImageDraw.Draw(img)
    for (sx, sy), state in zip([(-2, 2), (2, 2), (2, -2), (-2, -2)], light_states(step_a["phase"])):
        cx, cy = to_px(sx, sy)
        d.ellipse([cx - 5, cy - 5, cx + 5, cy + 5], fill=LIGHT[state])
    cars_a, cars_b = step_a["cars"], step_b["cars"]
    for cid in set(cars_a) | set(cars_b):
        if cid in cars_a and cid in cars_b:
            (xa, ya, arm), (xb, yb, _) = cars_a[cid], cars_b[cid]
            x, y = xa + (xb - xa) * alpha, ya + (yb - ya) * alpha
        elif cid in cars_a:                 # leaves the map during this second
            if alpha > 0.5:
                continue
            x, y, arm = cars_a[cid]
        else:                               # enters the map during this second
            if alpha < 0.5:
                continue
            x, y, arm = cars_b[cid]
        cx, cy = to_px(x, y)
        hw, hh = (3.5, 5) if arm in (0, 2) else (5, 3.5)
        d.rounded_rectangle([cx - hw, cy - hh, cx + hw, cy + hh], radius=1.5, fill=ARM_COLORS[arm])
    return img


def main():
    if not TRACE.exists():
        sys.exit(f"Missing {TRACE}; run the demo-trace experiment first (see the docstring).")
    runs = load_trace(TRACE)
    fixed, adaptive = runs['"fixed"'] if '"fixed"' in runs else runs["fixed"], \
        runs['"adaptive"'] if '"adaptive"' in runs else runs["adaptive"]
    static = draw_static_panel()

    cap = cv2.VideoCapture(str(VIDEO))
    fps = cap.get(cv2.CAP_PROP_FPS)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    writer = cv2.VideoWriter(str(OUT), cv2.CAP_MSMF, cv2.VideoWriter_fourcc(*"H264"), fps, (W, TOP_H + BOTTOM_H))
    if not writer.isOpened():
        writer = cv2.VideoWriter(str(OUT), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, TOP_H + BOTTOM_H))

    f_title, f_head, f_text = font(26, True), font(22, True), font(19)
    last = len(fixed) - 1
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        k = min(int(t), last - 1)
        alpha = min(1.0, t - k)

        canvas = Image.new("RGB", (W, TOP_H + BOTTOM_H), BG)
        top = Image.fromarray(cv2.cvtColor(cv2.resize(frame, (W, TOP_H)), cv2.COLOR_BGR2RGB))
        canvas.paste(top, (0, 0))
        d = ImageDraw.Draw(canvas)
        d.rectangle([0, 0, 640, 44], fill=BG)
        d.text((14, 8), "Real traffic: YOLOv8 + ByteTrack counts", font=f_title, fill=(255, 255, 255))

        for col, (name, steps) in enumerate([("Fixed-time signal (30 s / 30 s)", fixed),
                                             ("Adaptive signal", adaptive)]):
            x0 = col * (W // 2) + (W // 2 - PANEL) // 2
            panel = draw_panel(static, steps[k], steps[k + 1], alpha)
            canvas.paste(panel, (x0, TOP_H + 40))
            d.text((x0, TOP_H + 8), name, font=f_head, fill=(255, 255, 255))
            s = steps[k]
            d.text((x0, TOP_H + 40 + PANEL + 6),
                   f"Cars waiting: {s['queue']:>2}    Average wait per car: {s['wait']:.1f} s",
                   font=f_text, fill=(215, 220, 225))

        d.text((W - 300, TOP_H + 8), f"t = {int(t) // 60}:{int(t) % 60:02d}", font=f_head, fill=(180, 186, 192))
        writer.write(cv2.cvtColor(np.asarray(canvas), cv2.COLOR_RGB2BGR))
        if i % 300 == 0:
            print(f"{t:5.0f} s / {n / fps:.0f} s")
    writer.release()
    cap.release()
    compress(OUT)
    print("Saved", OUT)


def compress(path):
    """Re-encodes with x264 (bundled ffmpeg from imageio-ffmpeg): the raw writer output is ~550 MB, this is ~40 MB."""
    import subprocess
    import imageio_ffmpeg
    tmp = path.with_name(path.stem + "_tmp.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(path),
                    "-c:v", "libx264", "-preset", "medium", "-crf", "24", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", str(tmp)], check=True)
    tmp.replace(path)


if __name__ == "__main__":
    main()
