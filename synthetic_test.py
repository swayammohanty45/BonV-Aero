#!/usr/bin/env python3
"""
synthetic_test.py
=================
Generates a synthetic 640×360, 300-frame test video of a "car" (coloured
rectangle) moving across the scene with added noise and a brief occlusion
segment.  Then runs VehicleTrackingSystem on it and prints results.

This is a self-contained test harness so the system can be verified without
supplying an external video. For tracking your own footage, use main.py.

Run:
    python synthetic_test.py
    python synthetic_test.py --show        # display window while tracking
    python synthetic_test.py --tracker KCF
"""

import argparse
import os
import random
import sys

import cv2
import numpy as np

# Make sure the package is importable from this directory
sys.path.insert(0, os.path.dirname(__file__))
from vehicle_tracker import VehicleTrackingSystem


# ---------------------------------------------------------------------------
# Synthetic video generator(i built this f
# or testing purposes, so it's not a general-purpose video generator. It creates a simple "car" shape with some internal features and simulates a left-to-right movement with a bit of vertical sinusoidal drift. There's also a segment of occlusion where the car is hidden behind a large rectangle (simulating a bus or truck passing in front). The background is a simple gradient with some random "lane" lines to add visual interest and challenge for the tracker.
# ---------------------------------------------------------------------------

def _make_background(w: int, h: int, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    bg = np.zeros((h, w, 3), dtype=np.uint8)
    # Road-like grey gradient
    for row in range(h):
        val = int(50 + 40 * row / h)
        bg[row, :] = (val, val + 5, val)
    # A few random "lane" lines
    for _ in range(3):
        y = int(rng.integers(h // 3, 2 * h // 3))
        cv2.line(bg, (0, y), (w, y), (180, 180, 100), 1)
    return bg


def generate_synthetic_video(
    path: str,
    width: int = 640,
    height: int = 360,
    n_frames: int = 300,
    fps: float = 25.0,
) -> dict:
    """
    Creates a synthetic vehicle video.

    Returns initial_bbox for use in tracking.
    """
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))

    bg = _make_background(width, height)
    car_w, car_h = 100, 55
    # trajectory: moves left-to-right with slight sinusoidal vertical drift.
    # Start fully on-screen so the initial bounding box is a clean template.
    start_x = 20
    speed_x = 2.0         # pixels/frame

    print(f"[Test] Generating synthetic video  ({n_frames} frames) → {path}")
    occlusion_start, occlusion_end = 120, 150    # frames where car is hidden

    for i in range(n_frames):
        frame = bg.copy()

        # Add Gaussian noise
        noise = np.random.normal(0, 8, frame.shape).astype(np.int16)
        frame = np.clip(frame.astype(np.int16) + noise, 0, 255).astype(np.uint8)

        cx = int(start_x + i * speed_x)
        cy = height // 2 + int(20 * np.sin(i * 0.04))
        x = cx
        y = cy - car_h // 2

        # Draw vehicle (unless occluded)
        if not (occlusion_start <= i < occlusion_end):
            # Car body
            cv2.rectangle(frame, (x, y), (x + car_w, y + car_h), (30, 80, 200), -1)
            # Cabin / roof (darker) — gives a strong internal edge
            cv2.rectangle(frame, (x + 30, y + 3), (x + 72, y + 22), (50, 35, 110), -1)
            # Windscreen (bright, asymmetric toward front)
            cv2.rectangle(frame, (x + 55, y + 6), (x + 78, y + 22), (170, 210, 235), -1)
            # Rear window
            cv2.rectangle(frame, (x + 33, y + 6), (x + 50, y + 22), (120, 160, 190), -1)
            # Door line + handle
            cv2.line(frame, (x + 50, y + 24), (x + 50, y + car_h - 6), (10, 10, 10), 2)
            cv2.rectangle(frame, (x + 40, y + 30), (x + 48, y + 33), (15, 15, 15), -1)
            # Bright side stripe (distinctive horizontal feature)
            cv2.rectangle(frame, (x + 5, y + 36), (x + car_w - 5, y + 41), (240, 240, 240), -1)
            # Headlight (front) and tail light (rear) — colour anchors
            cv2.circle(frame, (x + car_w - 6, y + 28), 4, (0, 235, 255), -1)
            cv2.circle(frame, (x + 6, y + 28), 4, (40, 40, 220), -1)
            # Wheels
            for wx in [x + 18, x + car_w - 18]:
                cv2.circle(frame, (wx, y + car_h), 12, (20, 20, 20), -1)
                cv2.circle(frame, (wx, y + car_h), 5,  (90, 90, 90), -1)

        # Occluder (simulates a bus/truck passing in front)
        if occlusion_start - 5 <= i < occlusion_end + 5:
            ox = int(width * 0.35 + (i - occlusion_start) * 10)
            cv2.rectangle(frame, (ox, 60), (ox + 160, height - 60), (120, 130, 80), -1)
            cv2.putText(frame, "BUS", (ox + 30, height // 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (200, 200, 200), 3)

        # Frame counter
        cv2.putText(frame, f"Frame {i:03d}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (230, 230, 230), 1)
        if occlusion_start <= i < occlusion_end:
            cv2.putText(frame, "OCCLUSION", (width // 2 - 70, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)

        writer.write(frame)

    writer.release()
    print(f"[Test] Video written → {path}")

    # Initial bbox = exact car rectangle at frame 0 (car is fully on-screen).
    init_cx = int(start_x)
    init_cy = height // 2 + int(20 * np.sin(0.0))
    init_x = init_cx
    init_y = init_cy - car_h // 2
    return {
        "initial_bbox": (init_x, init_y, car_w, car_h),
        "fps": fps,
        "occlusion": (occlusion_start, occlusion_end),
    }


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description="Synthetic vehicle tracking test")
    ap.add_argument("--tracker", default="CSRT", choices=["CSRT","KCF","MIL"])
    ap.add_argument("--show",    action="store_true", help="Show live window")
    ap.add_argument("--frames",  type=int, default=300)
    args = ap.parse_args()

    import os
    _here     = os.path.dirname(os.path.abspath(__file__))
    video_in  = os.path.join(_here, "sample_vehicle.mp4")
    video_out = os.path.join(_here, "tracked_output.mp4")
    json_out  = os.path.join(_here, "tracking_results.json")

    meta = generate_synthetic_video(video_in, n_frames=args.frames)
    bbox = meta["initial_bbox"]
    occ  = meta["occlusion"]

    print(f"\n[Test] Initial BBox : {bbox}")
    print(f"[Test] Occlusion    : frames {occ[0]}–{occ[1]}")
    print(f"[Test] Tracker      : {args.tracker}\n")

    system = VehicleTrackingSystem(
        tracker_type=args.tracker,
        output_video=video_out,
        headless=not args.show,
    )
    system.run(video_in, bbox)
    system.save_results(json_out)

    # ── Quick validation ─────────────────────────────────────────────────
    results = system.results
    occ_results = [r for r in results if occ[0] <= r.frame_id < occ[1]]
    mm_used = sum(1 for r in occ_results if r.trusted_source == "motion_model")
    print(f"\n[Validation]")
    print(f"  During occlusion ({len(occ_results)} frames): "
          f"motion model used in {mm_used} frames  "
          f"({100*mm_used/max(len(occ_results),1):.0f} %)")
    print(f"  Output video  → {video_out}")
    print(f"  JSON results  → {json_out}")


if __name__ == "__main__":
    main()