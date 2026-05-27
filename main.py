#!/usr/bin/env python3
"""
main.py – CLI interface for the Vehicle Tracking System.

Examples
--------
# Interactive ROI selection
python main.py video.mp4

# Provide bbox directly
python main.py video.mp4 --bbox 120,200,160,90

# Use KCF tracker, save annotated video
python main.py video.mp4 --bbox 120,200,160,90 --tracker KCF \
    --output-video out.mp4 --output-json results.json

# Headless (no window) — useful on servers
python main.py video.mp4 --bbox 120,200,160,90 --headless
"""

import argparse
import os
import sys

import cv2

from vehicle_tracker import BBox, VehicleTrackingSystem


# ---------------------------------------------------------------------------

def _parse_bbox(s: str) -> BBox:
    try:
        parts = [float(p.strip()) for p in s.split(",")]
        assert len(parts) == 4
        return tuple(parts)          # type: ignore[return-value]
    except Exception:
        raise argparse.ArgumentTypeError("bbox must be 'x,y,w,h'  e.g. 120,200,160,90")


def _interactive_bbox(video_path: str) -> BBox:
    cap = cv2.VideoCapture(video_path)
    ok, frame = cap.read()
    cap.release()
    if not ok:
        sys.exit(f"[ERROR] Cannot read video: {video_path!r}")
    print("[INFO] Draw a rectangle around the vehicle, then press ENTER or SPACE …")
    roi = cv2.selectROI("Select Vehicle  [ENTER to confirm]", frame,
                         fromCenter=False, showCrosshair=True)
    cv2.destroyAllWindows()
    if roi == (0, 0, 0, 0):
        sys.exit("[ERROR] No ROI selected.")
    return tuple(float(v) for v in roi)   # type: ignore[return-value]


# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(
        description="Vehicle Tracker with Constant Velocity Motion Model"
    )
    ap.add_argument("video",          help="Input video file path")
    ap.add_argument("--bbox",         type=_parse_bbox, default=None,
                    metavar="x,y,w,h",
                    help="Initial bounding box (top-left x,y and width,height). "
                         "Omit for interactive ROI selection.")
    ap.add_argument("--tracker",      default="CSRT", choices=["CSRT","KCF","MIL"],
                    help="OpenCV tracker backend  (default: CSRT)")
    ap.add_argument("--output-video", default="output_tracking.mp4",
                    metavar="PATH",
                    help="Annotated output video  (default: output_tracking.mp4)")
    ap.add_argument("--output-json",  default="tracking_results.json",
                    metavar="PATH",
                    help="JSON results file  (default: tracking_results.json)")
    ap.add_argument("--headless",     action="store_true",
                    help="Run without display window (server/batch mode)")
    args = ap.parse_args()

    # Validate the video path up front with a clear message.
    if not os.path.isfile(args.video):
        sys.exit(f"[ERROR] Video file not found: {args.video!r}\n"
                 f"        Check the path and spelling (use quotes if it contains spaces).")

    bbox = args.bbox if args.bbox else _interactive_bbox(args.video)

    print(f"[INFO] Tracker : {args.tracker}")
    print(f"[INFO] BBox    : {bbox}")
    print(f"[INFO] Headless: {args.headless}")

    system = VehicleTrackingSystem(
        tracker_type=args.tracker,
        output_video=args.output_video,
        headless=args.headless,
    )

    try:
        system.run(args.video, bbox)
    except KeyboardInterrupt:
        print("\n[INFO] Interrupted by user.")
    except (IOError, ValueError) as e:
        sys.exit(f"[ERROR] {e}")

    if system.results:
        system.save_results(args.output_json)
    else:
        print("[WARN] No frames were processed; nothing to save.")


if __name__ == "__main__":
    main()