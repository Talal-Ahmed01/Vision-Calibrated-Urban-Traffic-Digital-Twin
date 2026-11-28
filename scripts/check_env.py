"""Quick sanity check: are all the packages working, and can YOLOv8 detect objects?

Run from the repo root:  .venv\\Scripts\\python scripts\\check_env.py
"""
import sys
from pathlib import Path

print("Python", sys.version.split()[0])

import cv2, pandas, lap  # noqa: E401,F401
print("opencv", cv2.__version__, "| pandas", pandas.__version__)

try:
    import torch
except OSError as e:
    sys.exit(f"PyTorch could not load: {e}\nSee 'Known problem' in README.md.")
print("torch", torch.__version__, "| GPU available:", torch.cuda.is_available())

from ultralytics import YOLO
from ultralytics.utils import ASSETS

model = YOLO("yolov8n.pt")  # downloads ~6 MB the first time
result = model(str(ASSETS / "bus.jpg"), verbose=False)[0]
names = [result.names[int(c)] for c in result.boxes.cls]
print(f"YOLOv8n found {len(names)} objects in the test image: {names}")
print("Environment OK" if names else "No detections, something is wrong")
