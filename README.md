# Vehicle Tracker — Constant Velocity Motion Model

A single-vehicle tracking system that follows one car across the frames of a video. It fuses an **appearance-based object tracker** (OpenCV CSRT / KCF / MIL) with a **constant-velocity Kalman filter** to produce smooth, stable, continuous tracking — including through brief occlusions, where the motion model takes over until the tracker re-acquires the target.

---

## Table of Contents

1. [Architecture Overview](#1-architecture-overview)
2. [System Components](#2-system-components)
3. [Per-Frame Output](#3-per-frame-output)
4. [Project Structure](#4-project-structure)
5. [Dependencies](#5-dependencies)
6. [Installation](#6-installation)
7. [Running the Tracker](#7-running-the-tracker)
8. [Output Format](#8-output-format)
9. [How the Fusion Logic Works](#9-how-the-fusion-logic-works)
10. [Limitations](#10-limitations)

---

## 1. Architecture Overview

```
┌──────────────────────┐       ┌────────────────────────────────┐
│   VehicleTracker     │──────▶│         FusionEngine           │──▶ TrackingResult
│  (CSRT / KCF / MIL) │       │  (confidence-weighted blend)   │
└──────────────────────┘       └────────────────────────────────┘
                                            ▲
┌──────────────────────────┐                │
│  ConstantVelocityModel   │────────────────┘
│    (Kalman Filter)       │
└──────────────────────────┘

State vector  : [cx, cy, w, h, vcx, vcy, vw, vh]
Measurements  : [cx, cy, w, h]
```

The three modules are orchestrated by **`VehicleTrackingSystem`**, which processes the video frame-by-frame and writes per-frame results.

---

## 2. System Components

### Module 1 — `VehicleTracker` (Appearance Tracker)

Wraps OpenCV's `TrackerCSRT` (default), `TrackerKCF`, or `TrackerMIL` and augments it with a multi-factor confidence score:

| Factor | Description |
|---|---|
| **Appearance similarity** | HSV histogram correlation against the initial target template — the primary signal |
| **Size stability** | Penalises bounding-box collapse or balloon relative to the initial size |
| **Success rate** | Rolling success rate of the underlying OpenCV tracker over the last 15 frames |
| **In-frame coverage** | Penalises a box that has drifted off-screen |
| **Motion agreement** | Penalises deviation from the Kalman filter prediction |

The tracker also supports **template refresh** (slow appearance adaptation at `rate=0.08` per frame on high-confidence frames) and **re-initialisation** from a motion model prediction when tracking fails.

---

### Module 2 — `ConstantVelocityModel` (Kalman Filter)

An 8-dimensional Kalman filter with a constant-velocity dynamic model.

**State:** `[cx, cy, w, h, vcx, vcy, vw, vh]`

**Transition matrix F** (constant velocity, `dt = 1` frame):
```
[ 1 0 0 0 dt  0  0  0 ]     cx  ← cx  + vcx·dt
[ 0 1 0 0  0 dt  0  0 ]     cy  ← cy  + vcy·dt
[ 0 0 1 0  0  0 dt  0 ]     w   ← w   + vw·dt
[ 0 0 0 1  0  0  0 dt ]     h   ← h   + vh·dt
[ 0 0 0 0  1  0  0  0 ]     velocities are constant + process noise
[ 0 0 0 0  0  1  0  0 ]
[ 0 0 0 0  0  0  1  0 ]
[ 0 0 0 0  0  0  0  1 ]
```

**Confidence** is derived from the trace of the posterior error covariance `P[:4,:4]`, decaying further with each consecutive prediction-only frame (i.e., when the appearance tracker provides no observation).

---

### Module 3 — `FusionEngine`

Combines the two modules into a single bounding-box estimate per frame using a three-tier policy:

| Tracker confidence | Action | `trusted_source` |
|---|---|---|
| `≥ 0.60` (HIGH) | Use tracker output directly | `"tracker"` |
| `0.28 – 0.59` (MID) | Confidence-weighted blend of tracker + motion model | Whichever weight is larger |
| `< 0.28` (LOW) | Use motion model output only | `"motion_model"` |

On repeated failures (`consecutive_failures % 4 == 0`), the tracker is **re-seeded** from the motion model prediction. If the re-seed lands on a high appearance match (≥ 0.5), the Kalman state is also re-centred.

---

## 3. Per-Frame Output

Every frame produces a `TrackingResult` with the following fields:

| Field | Type | Description |
|---|---|---|
| `frame_id` | `int` | Zero-based frame index |
| `bbox` | `(x, y, w, h)` | Bounding box, top-left origin, float pixels |
| `tracker_confidence` | `float [0,1]` | Appearance tracker confidence |
| `motion_model_confidence` | `float [0,1]` | Kalman filter confidence |
| `trusted_source` | `"tracker"` \| `"motion_model"` | Which module the estimate mainly relies on |
| `velocity` | `(vx, vy)` | Velocity estimate from the Kalman filter, pixels/frame |
| `fusion_mode` | `"tracker"` \| `"fused"` \| `"motion_model"` | Detailed mode (fused = weighted blend) |

---

## 4. Project Structure

```
vehicle-tracker/
├── vehicle_tracker.py      # Core library (VehicleTracker, ConstantVelocityModel,
│                           #   FusionEngine, VehicleTrackingSystem)
├── main.py                 # CLI entry point for tracking your own video
├── synthetic_test.py       # Self-contained test harness (generates a synthetic video)
├── requirements.txt        # Python dependencies
└── README.md               # This file
```

---

## 5. Dependencies

| Package | Version | Purpose |
|---|---|---|
| `opencv-contrib-python` | `>= 4.8.0` | CSRT / KCF / MIL trackers, Kalman filter, video I/O |
| `numpy` | `>= 1.24.0` | Numerical / matrix operations |

> **Important:** install `opencv-contrib-python`, **not** plain `opencv-python`.  
> The CSRT / KCF / MIL trackers live in the contrib modules and are unavailable in the base package.

All other imports (`argparse`, `os`, `sys`, `math`, `json`, `random`, `dataclasses`, `typing`) are part of the Python standard library.  
**Python 3.8 or later is required.**

---

## 6. Installation

### Step 1 — Clone the repository

```bash
git clone https://github.com/<your-username>/vehicle-tracker.git
cd vehicle-tracker
```

### Step 2 — (Recommended) Create a virtual environment

```bash
# Create
python -m venv venv

# Activate — macOS / Linux
source venv/bin/activate

# Activate — Windows
venv\Scripts\activate
```

### Step 3 — Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Verify the installation

```bash
python -c "import cv2; print(cv2.__version__, hasattr(cv2, 'TrackerCSRT_create'))"
```

Expected output (version may differ):
```
4.9.0 True
```

If the second value is `False`, the wrong OpenCV package is installed. Fix it:

```bash
pip uninstall opencv-python
pip install opencv-contrib-python
```

---

## 7. Running the Tracker

### Option A — Self-contained synthetic test (no video needed)

Generates a 300-frame synthetic video of a moving car (with a brief occlusion), runs the full tracker, and writes the annotated output video and JSON results:

```bash
python synthetic_test.py
```

Optional flags:

```bash
python synthetic_test.py --show             # display a live window while tracking
python synthetic_test.py --tracker KCF      # use KCF instead of CSRT
python synthetic_test.py --frames 500       # generate a longer video
```

### Option B — Track your own video (interactive ROI selection)

```bash
python main.py path/to/video.mp4
```

A window opens on the first frame. Draw a rectangle around the target car and press **Enter** or **Space** to confirm.

### Option C — Track your own video (supply bbox directly)

```bash
python main.py path/to/video.mp4 --bbox 120,200,160,90
```

Format: `x,y,width,height` — top-left corner coordinates and box dimensions in pixels.

### Full CLI reference

```
usage: main.py [-h] [--bbox x,y,w,h] [--tracker {CSRT,KCF,MIL}]
               [--output-video PATH] [--output-json PATH] [--headless]
               video

positional arguments:
  video                 Input video file path

optional arguments:
  --bbox x,y,w,h        Initial bounding box (omit for interactive selection)
  --tracker             OpenCV tracker backend: CSRT (default), KCF, or MIL
  --output-video PATH   Annotated output video  (default: output_tracking.mp4)
  --output-json  PATH   JSON results file       (default: tracking_results.json)
  --headless            Run without a display window (server / batch mode)
```

### Example — headless batch run with all outputs

```bash
python main.py dashcam.mp4 \
    --bbox 320,180,120,70 \
    --tracker CSRT \
    --output-video tracked.mp4 \
    --output-json results.json \
    --headless
```

---

## 8. Output Format

### JSON (`tracking_results.json`)

```json
{
  "total_frames": 300,
  "results": [
    {
      "frame_id": 80,
      "bbox": [181.5, 154.75, 99.0, 54.5],
      "tracker_confidence": 0.9852,
      "motion_model_confidence": 0.7348,
      "trusted_source": "tracker",
      "velocity": [3.388, -0.522],
      "fusion_mode": "tracker"
    }
  ]
}
```

| Field | Description |
|---|---|
| `bbox` | `[x, y, width, height]` in pixels, top-left origin |
| `tracker_confidence` | Appearance tracker confidence, `[0, 1]` |
| `motion_model_confidence` | Kalman filter confidence, `[0, 1]` |
| `trusted_source` | `"tracker"` or `"motion_model"` — which module the estimate mainly relies on |
| `velocity` | `[vx, vy]` pixels/frame from the Kalman filter |
| `fusion_mode` | `"tracker"` / `"fused"` / `"motion_model"` — detailed fusion detail |

### Annotated video (`output_tracking.mp4`)

Each frame is annotated with:

- **Bounding box** — colour-coded by fusion mode (green = tracker, cyan = fused, orange = motion model)
- **Velocity arrow** — direction and magnitude from the Kalman filter
- **Ghost box** — thin blue rectangle showing the raw Kalman prediction
- **Corner accents** — dashed corners for a clean tracking overlay look
- **Info panel** — frame number, trusted source, and confidence bars for both modules

---

## 9. How the Fusion Logic Works

```
Every frame:

1. ConstantVelocityModel.predict()
       → mm_bbox, mm_conf

2. VehicleTracker.update(frame, mm_bbox)
       → t_ok, t_bbox, t_conf

3. FusionEngine.fuse(t_ok, t_bbox, t_conf, mm_bbox, mm_conf)
       ├── t_conf ≥ 0.60  →  final = t_bbox          (trusted_source = "tracker")
       ├── t_conf ≥ 0.28  →  final = weighted blend   (trusted_source = dominant weight)
       └── t_conf < 0.28  →  final = mm_bbox          (trusted_source = "motion_model")

4. If t_ok and t_conf ≥ 0.28:
       ConstantVelocityModel.update(t_bbox)   ← correct the Kalman filter

5. If t_conf ≥ 0.60:
       VehicleTracker.refresh_template(...)   ← slowly adapt appearance model

6. If consecutive_failures % 4 == 0 (and cooldown expired):
       VehicleTracker.reinit(frame, mm_bbox)  ← re-seed from motion model
       If appearance match ≥ 0.5:
           ConstantVelocityModel.recenter(mm_bbox)
```

---

## 10. Limitations

- **Single-object tracking:** the system follows the one car selected in the first frame. It has no standalone detector.
- **Requires a clean first frame:** the initial bounding box should tightly enclose the target with minimal background, as it seeds the appearance template.
- **Tracker type trade-offs:** CSRT is the most accurate but slowest; KCF is faster with slightly lower accuracy; MIL is most robust to occlusion but least precise.
- **Long occlusions:** after a full occlusion longer than ~20–30 frames, re-acquisition accuracy depends on texture richness. Low-texture targets may re-lock slightly off-centre.
- **Confidence thresholds** (`HIGH_CONF = 0.60`, `LOW_CONF = 0.28`) are tuned for the synthetic test video. For production footage these values may benefit from re-tuning on representative clips.
