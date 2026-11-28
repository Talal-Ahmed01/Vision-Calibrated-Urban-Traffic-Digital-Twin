"""Step 1 of the pipeline: download a traffic video and cut a short clip from it.

Downloads a video-only H.264 MP4 with yt-dlp (no ffmpeg required), trims it with
OpenCV, and saves a preview frame used later to place the counting tripwire.

Example (run from the repo root):
    .venv\\Scripts\\python scripts\\get_video.py ^
        --url "https://www.youtube.com/watch?v=VIDEO_ID" ^
        --name intersection --start 10 --duration 90

Outputs in data/raw/:
    <name>_full.mp4      the whole downloaded video
    <name>.mp4           the trimmed clip that the CV step reads
    <name>_preview.jpg   first frame of the clip, for choosing the tripwire position
"""
import argparse
import sys
from pathlib import Path

import cv2
import yt_dlp

RAW_DIR = Path(__file__).resolve().parents[1] / "data" / "raw"


def download(url: str, out_path: Path, max_height: int) -> None:
    """Fetches a single video-only MP4 stream so that no merging step (ffmpeg) is needed."""
    # avc1 = H.264, which OpenCV decodes reliably; AV1/VP9 streams often fail to open.
    fmt = (
        f"bv*[vcodec^=avc1][ext=mp4][height<={max_height}]"
        f"/b[vcodec^=avc1][ext=mp4][height<={max_height}]"
    )
    opts = {"format": fmt, "outtmpl": str(out_path), "overwrites": True, "noplaylist": True}
    with yt_dlp.YoutubeDL(opts) as ydl:
        ydl.download([url])


def trim(src: Path, dst: Path, start_s: float, duration_s: float,
         out_height: int, out_fps: float) -> dict:
    """Copies frames between start_s and start_s + duration_s into a new, smaller MP4.

    The clip is downscaled to out_height and thinned to about out_fps. YOLOv8 resizes
    every frame to 640 px anyway, so 720p at 30 fps loses nothing useful while keeping
    the file small enough to upload to Colab.
    """
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        sys.exit(f"OpenCV could not open {src}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    step = max(1, round(fps / out_fps))          # 60 fps source -> keep every 2nd frame
    new_fps = fps / step
    scale = min(1.0, out_height / height)
    size = (int(width * scale) // 2 * 2, int(height * scale) // 2 * 2)

    first = int(start_s * fps)
    last = min(total, first + int(duration_s * fps))
    cap.set(cv2.CAP_PROP_POS_FRAMES, first)

    writer = cv2.VideoWriter(str(dst), cv2.VideoWriter_fourcc(*"mp4v"), new_fps, size)
    preview = None
    written = 0
    for i in range(last - first):
        ok, frame = cap.read()
        if not ok:
            break
        if i % step:
            continue
        frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
        if preview is None:
            preview = frame
        writer.write(frame)
        written += 1
    cap.release()
    writer.release()

    if preview is not None:
        cv2.imwrite(str(dst.with_name(dst.stem + "_preview.jpg")), preview)

    return {"fps": fps, "width": width, "height": height, "out_fps": new_fps, "out_size": size,
            "source_seconds": total / fps if fps else 0, "clip_frames": written}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", required=True, help="YouTube (or other yt-dlp supported) video URL")
    p.add_argument("--name", default="intersection", help="base file name inside data/raw")
    p.add_argument("--start", type=float, default=0, help="clip start, in seconds")
    p.add_argument("--duration", type=float, default=90, help="clip length, in seconds")
    p.add_argument("--max-height", type=int, default=1080, help="highest resolution to download")
    p.add_argument("--out-height", type=int, default=720, help="height of the saved clip")
    p.add_argument("--out-fps", type=float, default=30, help="approximate frame rate of the saved clip")
    p.add_argument("--skip-download", action="store_true", help="reuse an existing <name>_full.mp4")
    args = p.parse_args()

    RAW_DIR.mkdir(parents=True, exist_ok=True)
    full = RAW_DIR / f"{args.name}_full.mp4"
    clip = RAW_DIR / f"{args.name}.mp4"

    if not args.skip_download:
        download(args.url, full, args.max_height)

    info = trim(full, clip, args.start, args.duration, args.out_height, args.out_fps)
    seconds = info["clip_frames"] / info["out_fps"] if info["out_fps"] else 0
    w, h = info["out_size"]
    print(f"Source video : {info['source_seconds']:.0f} s, {info['width']}x{info['height']} @ {info['fps']:.1f} fps")
    print(f"Saved clip   : {clip} ({w}x{h} @ {info['out_fps']:.1f} fps, "
          f"{info['clip_frames']} frames, {seconds:.1f} s, {clip.stat().st_size / 1e6:.0f} MB)")
    print(f"Preview frame: {clip.with_name(clip.stem + '_preview.jpg')}")


if __name__ == "__main__":
    main()
