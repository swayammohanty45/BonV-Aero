# Architecture Deep-Dive

This document provides a detailed technical description of every component in the vehicle tracking system.

---

## Class Diagram

```
VehicleTrackingSystem
│
├── VehicleTracker              # Module 1 — Appearance tracker
│   ├── cv2.Tracker (CSRT/KCF/MIL)
│   ├── _ref_hist  (HSV template)
│   └── _success_history (rolling window)
│
├── ConstantVelocityModel       # Module 2 — Kalman filter
│   └── cv2.KalmanFilter (8 state, 4 measurement)
│
└── FusionEngine                # Module 3 — Decision layer
    └── confidence thresholds + re-init logic
```

---

## VehicleTracker

### Initialisation

`init(frame, bbox)` captures a reference HSV histogram of the target patch. This histogram acts as the appearance template for the entire run. The initial width and height are stored as `_ref_size`.

### Confidence score

```
conf = (0.5 + 0.5 × appearance)    ← appearance is the primary driver
     × (0.4 + 0.6 × success_rate)
     × (0.3 + 0.7 × size_stability)
     × (0.3 + 0.7 × in_frame_ratio)
     × (0.4 + 0.6 × motion_agreement)

# Hard cap: weak appearance cannot yield a high score
conf = min(conf,  0.15 + 0.85 × appearance)
```

Each factor acts as a multiplicative gate. Appearance dominates — the hard cap ensures that a large, on-screen, motion-consistent box that no longer looks like the target will still receive a low score.

### Size stabilisation

CSRT's internal scale estimation is noisy and tends to collapse the box on low-contrast targets. On every update, the reported width/height are blended 50/50 with the reference size and clamped to ±40% of the reference:

```python
sw = 0.5 * ref_w + 0.5 * rw
sw = clip(sw, ref_w * 0.6, ref_w * 1.4)
```

### Template refresh

On frames where `tracker_confidence ≥ HIGH_CONF (0.60)`, the reference histogram is slowly blended toward the current patch at `rate = 0.08`:

```python
ref_hist = addWeighted(ref_hist, 0.92, current_hist, 0.08)
```

This allows gradual appearance changes (lighting, scale) without losing the original template.

---

## ConstantVelocityModel

### State vector

```
x = [cx, cy, w, h, vcx, vcy, vw, vh]ᵀ    (8 × 1)
```

- `cx, cy` — bounding box centre
- `w, h` — bounding box dimensions
- `vcx, vcy` — centre velocity (pixels/frame)
- `vw, vh` — dimension velocity

### Matrices

**Transition matrix F** (constant velocity, dt = 1):
```
F = I₈,  with F[i, i+4] = 1.0  for i in 0..3
```

**Measurement matrix H** (observe position/size only):
```
H = [I₄ | 0₄]    (4 × 8)
```

**Process noise Q:**
- Position/size: `Q[:4,:4] = I × 1.0`
- Centre velocity: `Q[4:6,4:6] = I × 10.0`  ← allows acceleration
- Size velocity: `Q[6:,6:] = I × 0.01`  ← size changes slowly

**Measurement noise R:**
```
R = I₄ × 4.0    (±2 px measurement uncertainty)
```

**Initial covariance P:**
- Position/size: `P[:4,:4] = I × 10.0`
- Velocities: `P[4:,4:] = I × 1000.0`  ← high initial velocity uncertainty

### Confidence

```
trace = tr(P_post[:4,:4])
base  = 1 / (1 + trace × 0.005)
conf  = base × max(0.05,  1 - consecutive_predictions × 0.07)
```

Confidence decays by ~7% for each consecutive frame without an observation, reaching a floor of 5%.

---

## FusionEngine

### Decision policy

```
tracker_conf ≥ 0.60  →  final = tracker_bbox          (full trust)
tracker_conf ≥ 0.28  →  final = weighted_blend         (partial trust)
tracker_conf < 0.28  →  final = mm_bbox                (motion model only)
```

### Weighted blend

```
wt = tracker_conf / (tracker_conf + mm_conf)
wm = mm_conf      / (tracker_conf + mm_conf)
final = wt × tracker_bbox + wm × mm_bbox
trusted_source = "tracker" if wt ≥ wm else "motion_model"
```

### Re-initialisation

After every `REINIT_INTERVAL = 4` consecutive failures (and after a `REINIT_COOLDOWN = 8` frame cooldown):

1. `VehicleTracker.reinit(frame, mm_bbox)` — re-seed the OpenCV tracker at the Kalman prediction location.
2. Returns an appearance match score in [0, 1].
3. If match ≥ 0.5 → `ConstantVelocityModel.recenter(mm_bbox)` — snap the Kalman state to this position and shrink the covariance.

---

## Data flow (one frame)

```
frame ──────────────────────────────────────┐
                                            │
ConstantVelocityModel.predict()             │
    └─▶ mm_bbox, mm_conf                    
                                            ▼
VehicleTracker.update(frame, mm_bbox)
    └─▶ t_ok, t_bbox, t_conf
                │
                ▼
FusionEngine.fuse(t_ok, t_bbox, t_conf, mm_bbox, mm_conf)
    └─▶ final_bbox, trusted_source, fusion_mode
                │
                ├── if t_conf ≥ 0.28:
                │       ConstantVelocityModel.update(t_bbox)   ← correct Kalman
                │
                ├── if t_conf ≥ 0.60:
                │       VehicleTracker.refresh_template(...)   ← adapt appearance
                │
                └── if should_reinit():
                        VehicleTracker.reinit(frame, mm_bbox)
                        → if match ≥ 0.5:
                              ConstantVelocityModel.recenter(mm_bbox)

OUTPUT: TrackingResult(frame_id, bbox, tracker_confidence,
                       motion_model_confidence, trusted_source,
                       velocity, fusion_mode)
```
