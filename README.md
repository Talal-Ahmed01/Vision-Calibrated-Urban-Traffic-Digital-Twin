# Vision-Calibrated Urban Traffic Digital Twin

Course project for **Agent-Based Modeling** and **Intro to Computer Vision**.

We count real vehicles in drone video of a signalized junction with computer vision, turn the
counts into vehicles per minute for each road, and feed them into a NetLogo agent-based model
that compares a fixed-time traffic light with an adaptive one.

```
drone video ──► YOLOv8 (detect) ──► ByteTrack (track) ──► counting box ──► flow.csv
                                                                             │
                     fixed vs adaptive lights ◄── NetLogo junction model ◄───┘
```

**Result:** at the measured demand (about 4,260 vehicles per hour), the adaptive light cut the
average wait per car from 15.0 s to 9.6 s (36% less) over 10 simulated hours. The best-tuned
fixed plan reached 13.0 s.

## Folder layout

| Folder | What is in it |
|---|---|
| `data/raw/` | Downloaded video and the trimmed clip (ignored by git, too big) |
| `data/processed/` | `flow.csv`, `crossings.csv`, BehaviorSpace results, the simulation trace; videos here are ignored by git |
| `notebooks/` | `02_count_vehicles_colab.ipynb`: detection, tracking and counting (runs in Google Colab) |
| `netlogo/` | `traffic_twin.nlogox`: the junction model (NetLogo 7) |
| `scripts/` | Video download and trim, environment check, demo video builder |

The written report and the presentation are kept outside the repository.

## Setup (Windows, VS Code)

Python 3.12 and NetLogo 7 are needed. From the repo folder in PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python scripts\check_env.py
```

In VS Code, pick the interpreter `.venv\Scripts\python.exe` (Ctrl+Shift+P, "Python: Select Interpreter").

### Known problem: Windows Smart App Control

If `import torch` fails with `WinError 4551: An Application Control policy has blocked this file`,
Windows Smart App Control is blocking PyTorch's DLLs (`check_env.py` stops there). This project
therefore runs the detection step in Google Colab. Everything else runs locally.

## Pipeline steps

1. **Get video**: download a fixed-camera clip and cut 3 minutes from it (720p, 30 fps):
   ```powershell
   .venv\Scripts\python scripts\get_video.py --url "https://www.youtube.com/watch?v=eWYA2leSn8o" --name leidschendam --start 15 --duration 180
   ```
   Footage: "From above: Intersection traffic Leidschendam 2 [Drone 4K 60fps]" (YouTube),
   a static drone view of a signalized four-way junction in Leidschendam, Netherlands.
2. **Detect, track and count (Google Colab)**: upload `data/raw/leidschendam.mp4` to
   Google Drive in `MyDrive/Intro to CV/traffic-twin/`, open `notebooks/02_count_vehicles_colab.ipynb`
   in Colab (File > Upload notebook), pick a T4 GPU runtime and Run all.
   YOLOv8m finds vehicles, ByteTrack (thresholds tuned for aerial video) gives each a stable ID,
   and a vehicle is counted when its centre crosses one of four lines forming a box around the junction.
3. **Export**: put the downloaded `flow.csv` (vehicles per minute, `NW_in` ... `SW_out`) and
   `crossings.csv` (one row per counted vehicle) in `data/processed/`, and copy `annotated.mp4`
   from Drive to `data/processed/`. Only the `_in` columns are reliable; vehicles leaving the
   junction are under-counted by the tracker.
4. **Simulate**: open `netlogo/traffic_twin.nlogox` in NetLogo 7, press `setup` then `go`.
   The model reads `../data/processed/flow.csv` and spawns vehicles on each arm at the measured
   rate (video NW/NE/SE/SW arms become north/east/south/west). Vehicles follow the
   Nagel-Schreckenberg rules (1 patch = 7.5 m, 1 tick = 1 s).
5. **Compare signal plans**: switch `control-mode` between `fixed` and `adaptive` (vehicle-actuated
   green with gap-out). BehaviorSpace experiments `fixed-vs-adaptive` and `fixed-green-sweep`
   produce the numbers for the report. Headless run from PowerShell:
   ```powershell
   & "C:\Program Files\NetLogo 7.0.4\NetLogo_Console.exe" --headless --model "$PWD\netlogo\traffic_twin.nlogox" --experiment fixed-vs-adaptive --table data\processed\experiment_fixed_vs_adaptive.csv
   ```
6. **Demo video**: real annotated traffic on top, fixed and adaptive simulations below, synchronised:
   ```powershell
   & "C:\Program Files\NetLogo 7.0.4\NetLogo_Console.exe" --headless --model "$PWD\netlogo\traffic_twin.nlogox" --experiment demo-trace --table data\processed\sim_trace.csv
   .venv\Scripts\python scripts\make_demo_video.py
   ```
   Output: `data/processed/demo_side_by_side.mp4` (ignored by git; about 40 MB).
