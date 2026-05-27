"""
vehicle_tracker.py
==================
Vehicle Tracking System with Constant Velocity Motion Model

Architecture:
  ┌──────────────────┐     ┌──────────────────────────────────┐
  │  VehicleTracker  │────▶│         FusionEngine             │──▶ TrackingResult
  │  (CSRT/KCF/MIL) │     │  (confidence-weighted blending)  │
  └──────────────────┘     └──────────────────────────────────┘
                                       ▲
  ┌──────────────────────┐             │
  │ ConstantVelocityModel│─────────────┘
  │   (Kalman Filter)    │
  └──────────────────────┘

State vector:  [cx, cy, w, h, vcx, vcy, vw, vh]
Measurements:  [cx, cy, w, h]
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

BBox = Tuple[float, float, float, float]   # (x, y, w, h)  top-left origin


@dataclass
class TrackingResult:
    """Per-frame output of the tracking system."""
    frame_id: int
    bbox: BBox                        # (x, y, w, h)
    tracker_confidence: float         # [0, 1]
    motion_model_confidence: float    # [0, 1]
    trusted_source: str               # "tracker" | "motion_model"  (per spec)
    velocity: Tuple[float, float]     # (vx, vy) pixels/frame
    fusion_mode: str = "tracker"      # "tracker" | "fused" | "motion_model" (detail)


# ---------------------------------------------------------------------------
# Module 1 – Object Tracker (OpenCV CSRT / KCF / MIL)
# ---------------------------------------------------------------------------

class VehicleTracker:
    """
    Wraps an OpenCV appearance-based tracker and exposes a
    confidence score that reflects how well the reported box still
    matches the *appearance* of the target -- not merely whether the
    box is on-screen.  The confidence combines:

      * appearance similarity to the target template (HSV histogram
        correlation) -- the primary signal,
      * recent success rate of the underlying OpenCV tracker,
      * bounding-box size stability (penalise collapse / blow-up),
      * agreement with the motion-model prediction (optional).
    """

    _FACTORY = {
        "CSRT": cv2.TrackerCSRT_create,
        "KCF":  cv2.TrackerKCF_create,
        "MIL":  cv2.TrackerMIL_create,
    }
    _HISTORY_LEN = 15

    def __init__(self, tracker_type: str = "CSRT") -> None:
        tracker_type = tracker_type.upper()
        if tracker_type not in self._FACTORY:
            raise ValueError(f"Unknown tracker '{tracker_type}'. Choose from {list(self._FACTORY)}")
        self._tracker_type = tracker_type
        self._tracker = self._FACTORY[tracker_type]()
        self._initialized = False
        self._last_bbox: Optional[BBox] = None
        self._success_history: List[bool] = []
        self._ref_hist: Optional[np.ndarray] = None   # appearance template
        self._ref_size: Optional[Tuple[float, float]] = None  # (w, h) at init

    # ------------------------------------------------------------------
    @staticmethod
    def _bbox_hist(frame: np.ndarray, bbox: BBox) -> Optional[np.ndarray]:
        """HSV hue/sat histogram of the image patch under bbox."""
        fh, fw = frame.shape[:2]
        x, y, w, h = bbox
        x0, y0 = max(0, int(x)), max(0, int(y))
        x1, y1 = min(fw, int(x + w)), min(fh, int(y + h))
        if x1 - x0 < 2 or y1 - y0 < 2:
            return None
        patch = frame[y0:y1, x0:x1]
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        hist = cv2.calcHist([hsv], [0, 1], None, [16, 16], [0, 180, 0, 256])
        cv2.normalize(hist, hist, 0, 1, cv2.NORM_MINMAX)
        return hist

    # ------------------------------------------------------------------
    def init(self, frame: np.ndarray, bbox: BBox) -> None:
        """Initialise tracker on the first frame."""
        self._tracker.init(frame, tuple(int(v) for v in bbox))
        self._initialized = True
        self._last_bbox = bbox
        self._success_history = [True] * 3          # warm-start as successful
        self._ref_hist = self._bbox_hist(frame, bbox)
        self._ref_size = (float(bbox[2]), float(bbox[3]))

    # ------------------------------------------------------------------
    def update(
        self,
        frame: np.ndarray,
        mm_bbox: Optional[BBox] = None,
    ) -> Tuple[bool, Optional[BBox], float]:
        """
        Run one tracking step.

        Parameters
        ----------
        frame   : current video frame
        mm_bbox : optional motion-model prediction, used for a
                  motion-consistency confidence term.

        Returns
        -------
        success : bool
        bbox    : (x, y, w, h) or None
        confidence : float [0, 1]
        """
        if not self._initialized:
            return False, None, 0.0

        ok, raw = self._tracker.update(frame)
        self._success_history.append(bool(ok))
        if len(self._success_history) > self._HISTORY_LEN:
            self._success_history.pop(0)

        if not ok:
            return False, None, 0.0

        rx, ry, rw, rh = (float(raw[0]), float(raw[1]), float(raw[2]), float(raw[3]))

        # --- Size stabilisation -------------------------------------------
        # We track a single vehicle whose true size changes only slowly, but
        # CSRT's scale estimate is noisy and tends to collapse the box.  Pull
        # the reported size gently back toward the reference dimensions about
        # the box centre so the output stays stable instead of shrinking to a
        # sliver (the failure seen in the original code).
        if self._ref_size is not None and rw > 0 and rh > 0:
            ref_w, ref_h = self._ref_size
            cx, cy = rx + rw / 2, ry + rh / 2
            blend = 0.5
            sw = blend * ref_w + (1.0 - blend) * rw
            sh = blend * ref_h + (1.0 - blend) * rh
            # clamp aspect ratio drift to +/-40% of reference
            sw = float(np.clip(sw, ref_w * 0.6, ref_w * 1.4))
            sh = float(np.clip(sh, ref_h * 0.6, ref_h * 1.4))
            rx, ry, rw, rh = cx - sw / 2, cy - sh / 2, sw, sh

        bbox: BBox = (rx, ry, rw, rh)
        conf = self._compute_confidence(frame, bbox, mm_bbox)
        self._last_bbox = bbox
        return True, bbox, conf

    # ------------------------------------------------------------------
    def reinit(self, frame: np.ndarray, bbox: BBox) -> float:
        """Re-initialise tracker from an externally supplied bounding box.

        The ROI is clamped to the frame so an out-of-bounds motion-model
        prediction cannot crash OpenCV.  Returns the appearance-match score
        in [0, 1] at the re-seed location (0.0 if the box is too small to
        track), so the caller can decide whether to trust this re-lock.
        """
        fh, fw = frame.shape[:2]
        x, y, w, h = bbox
        x = max(0.0, min(x, fw - 2))
        y = max(0.0, min(y, fh - 2))
        w = max(1.0, min(w, fw - x))
        h = max(1.0, min(h, fh - y))
        if w < 8 or h < 8:                 # target essentially off-screen
            return 0.0

        cand = (x, y, w, h)
        match = 0.0
        if self._ref_hist is not None:
            hist = self._bbox_hist(frame, cand)
            if hist is not None:
                match = float(np.clip(
                    cv2.compareHist(self._ref_hist, hist, cv2.HISTCMP_CORREL),
                    0.0, 1.0))

        ref_hist, ref_size = self._ref_hist, self._ref_size
        self._tracker = self._FACTORY[self._tracker_type]()
        self._tracker.init(frame, (int(x), int(y), int(w), int(h)))
        self._initialized = True
        self._last_bbox = cand
        self._success_history = [True] * 3
        self._ref_hist, self._ref_size = ref_hist, ref_size
        return match

    # ------------------------------------------------------------------
    def refresh_template(self, frame: np.ndarray, bbox: BBox, rate: float = 0.1) -> None:
        """Blend the current patch into the template on confident frames."""
        cur = self._bbox_hist(frame, bbox)
        if cur is None:
            return
        if self._ref_hist is None:
            self._ref_hist = cur
        else:
            self._ref_hist = cv2.addWeighted(self._ref_hist, 1.0 - rate, cur, rate, 0.0)

    # ------------------------------------------------------------------
    def _compute_confidence(
        self,
        frame: np.ndarray,
        bbox: BBox,
        mm_bbox: Optional[BBox] = None,
    ) -> float:
        x, y, w, h = bbox
        if w <= 1 or h <= 1:
            return 0.0

        fh, fw = frame.shape[:2]

        # 1. Appearance similarity to the target template (PRIMARY signal).
        #    If the box drifts onto background, this collapses toward 0.
        appearance = 0.0
        if self._ref_hist is not None:
            cur = self._bbox_hist(frame, bbox)
            if cur is not None:
                corr = cv2.compareHist(self._ref_hist, cur, cv2.HISTCMP_CORREL)
                appearance = float(np.clip(corr, 0.0, 1.0))

        # 2. In-frame coverage ratio (a box pushed off-screen is suspect).
        ox = min(x + w, fw) - max(x, 0.0)
        oy = min(y + h, fh) - max(y, 0.0)
        in_frame = max(0.0, ox) * max(0.0, oy) / (w * h)

        # 3. Recent success rate of the underlying tracker.
        success_rate = sum(self._success_history) / max(len(self._success_history), 1)

        # 4. Absolute size stability vs. the *initial* target size.
        #    Penalises the classic CSRT failure of the box collapsing to a
        #    sliver or ballooning -- the original code only compared to the
        #    previous frame, so a slow drift went unpunished.
        size_stab = 1.0
        if self._ref_size is not None:
            rw, rh = self._ref_size
            if rw > 0 and rh > 0:
                ar = min(w, rw) / max(w, rw)
                hr = min(h, rh) / max(h, rh)
                size_stab = ar * hr

        # 5. Motion consistency: does the tracker agree with the CV model?
        motion_agree = 1.0
        if mm_bbox is not None:
            mx, my, mw, mh = mm_bbox
            tcx, tcy = x + w / 2, y + h / 2
            mcx, mcy = mx + mw / 2, my + mh / 2
            dist = math.hypot(tcx - mcx, tcy - mcy)
            diag = math.hypot(w, h) + 1e-9
            # within ~1 box-diagonal -> agree; beyond ~3 -> strongly disagree
            motion_agree = float(np.clip(1.0 - (dist / diag - 1.0) / 2.0, 0.0, 1.0))

        # Appearance dominates; the rest act as multiplicative gates.
        conf = (
            (0.5 + 0.5 * appearance)   # appearance is the main driver
            * (0.4 + 0.6 * success_rate)
            * (0.3 + 0.7 * size_stab)
            * (0.3 + 0.7 * in_frame)
            * (0.4 + 0.6 * motion_agree)
        )
        # Hard cap: weak appearance can never yield a confident track.
        conf = min(conf, 0.15 + 0.85 * appearance)
        return float(np.clip(conf, 0.0, 1.0))


# ---------------------------------------------------------------------------
# Module 2 – Constant Velocity Motion Model (Kalman Filter)
# ---------------------------------------------------------------------------

class ConstantVelocityModel:
    """
    Kalman filter with a constant-velocity dynamic model.

    State  (8-D): [cx, cy,  w,  h, vcx, vcy, vw, vh]
    Measurement (4-D): [cx, cy, w, h]

    Transition:
        cx  ← cx  + vcx * dt
        cy  ← cy  + vcy * dt
        w   ← w   + vw  * dt
        h   ← h   + vh  * dt
        velocities are constant (+ process noise)
    """

    def __init__(self, bbox: BBox, dt: float = 1.0) -> None:
        x, y, w, h = bbox
        cx, cy = x + w / 2, y + h / 2

        kf = cv2.KalmanFilter(8, 4, 0, cv2.CV_64F)

        # ------ transition matrix F  (constant velocity) ------
        F = np.eye(8, dtype=np.float64)
        for i in range(4):
            F[i, i + 4] = dt
        kf.transitionMatrix = F

        # ------ measurement matrix H ------
        H = np.zeros((4, 8), dtype=np.float64)
        for i in range(4):
            H[i, i] = 1.0
        kf.measurementMatrix = H

        # ------ process noise Q ------
        Q = np.eye(8, dtype=np.float64)
        Q[:4, :4] *= 1.0          # position / size noise
        Q[4:6, 4:6] *= 10.0       # position velocity noise (allow acceleration)
        Q[6:, 6:] *= 0.01         # size velocity noise (size changes slowly)
        kf.processNoiseCov = Q

        # ------ measurement noise R ------
        kf.measurementNoiseCov = np.eye(4, dtype=np.float64) * 4.0

        # ------ initial error covariance P ------
        P = np.eye(8, dtype=np.float64)
        P[:4, :4] *= 10.0
        P[4:, 4:] *= 1000.0       # high uncertainty in initial velocity
        kf.errorCovPost = P

        # ------ initial state ------
        kf.statePost = np.array(
            [cx, cy, w, h, 0.0, 0.0, 0.0, 0.0], dtype=np.float64
        ).reshape(8, 1)

        self._kf = kf
        self._consecutive_predictions = 0   # frames without an observation
        self._initialized = True
        self._ref_size = (float(w), float(h))   # nominal target size

    # ------------------------------------------------------------------
    def predict(self) -> BBox:
        """Advance the filter by one step; return predicted bbox."""
        pred = self._kf.predict()
        cx, cy, w, h = pred[:4].flatten()
        w, h = abs(float(w)), abs(float(h))
        # Keep predicted size within a sane band around the nominal target
        # size so long prediction runs cannot collapse or balloon the box.
        rw, rh = self._ref_size
        w = float(np.clip(w, rw * 0.5, rw * 1.5))
        h = float(np.clip(h, rh * 0.5, rh * 1.5))
        # Write the clamped size back into the state estimate.
        self._kf.statePost[2, 0] = w
        self._kf.statePost[3, 0] = h
        self._consecutive_predictions += 1
        return (float(cx) - w / 2, float(cy) - h / 2, w, h)

    # ------------------------------------------------------------------
    def update(self, bbox: BBox) -> None:
        """Correct the filter with an observed bbox."""
        x, y, w, h = bbox
        z = np.array([x + w / 2, y + h / 2, w, h], dtype=np.float64).reshape(4, 1)
        self._kf.correct(z)
        self._consecutive_predictions = 0

    # ------------------------------------------------------------------
    @property
    def confidence(self) -> float:
        """
        Confidence derived from the posterior error covariance.
        Falls off as the filter diverges after missed observations.
        """
        # Trace of the positional sub-block of P_post
        trace = float(np.trace(self._kf.errorCovPost[:4, :4]))
        base = 1.0 / (1.0 + trace * 0.005)
        # Penalise consecutive predictions without correction
        penalty = max(0.05, 1.0 - self._consecutive_predictions * 0.07)
        return float(np.clip(base * penalty, 0.0, 1.0))

    # ------------------------------------------------------------------
    @property
    def velocity(self) -> Tuple[float, float]:
        """Current velocity estimate (vcx, vcy) in pixels/frame."""
        s = self._kf.statePost.flatten()
        return float(s[4]), float(s[5])

    # ------------------------------------------------------------------
    @property
    def consecutive_predictions(self) -> int:
        return self._consecutive_predictions

    # ------------------------------------------------------------------
    def recenter(self, bbox: BBox, reset_velocity: bool = False) -> None:
        """Hard-snap the filter state to a trusted bbox.

        Used when the tracker is re-seeded onto an appearance-confirmed
        location after a loss: the position is reset exactly and the error
        covariance is shrunk so the filter trusts this fresh fix.
        """
        x, y, w, h = bbox
        cx, cy = x + w / 2, y + h / 2
        s = self._kf.statePost.flatten()
        vx, vy = (0.0, 0.0) if reset_velocity else (float(s[4]), float(s[5]))
        self._kf.statePost = np.array(
            [cx, cy, w, h, vx, vy, 0.0, 0.0], dtype=np.float64
        ).reshape(8, 1)
        P = np.eye(8, dtype=np.float64)
        P[:4, :4] *= 5.0
        P[4:, 4:] *= 100.0
        self._kf.errorCovPost = P
        self._consecutive_predictions = 0


# ---------------------------------------------------------------------------
# Module 3 – Fusion Engine
# ---------------------------------------------------------------------------

class FusionEngine:
    """
    Combines the appearance tracker and the motion model to produce
    a single, stable bounding-box estimate per frame.

    Decision logic
    ──────────────
    tracker_conf ≥ HIGH  →  trust tracker fully; update motion model
    tracker_conf ≥ LOW   →  weighted blend of tracker + motion model
    tracker_conf < LOW   →  use motion model alone
    consecutive failures → periodically re-initialise the tracker from
                           the motion model prediction
    """

    HIGH_CONF   = 0.60
    LOW_CONF    = 0.28
    REINIT_INTERVAL = 4       # re-init tracker every N consecutive failures
    REINIT_COOLDOWN = 8       # frames to wait before another re-init

    def __init__(self) -> None:
        self._consecutive_failures = 0
        self._reinit_cooldown = 0

    # ------------------------------------------------------------------
    def fuse(
        self,
        tracker_ok: bool,
        tracker_bbox: Optional[BBox],
        tracker_conf: float,
        mm_bbox: BBox,
        mm_conf: float,
        frame_id: int,
    ) -> Tuple[BBox, str, str]:
        """
        Returns
        -------
        final_bbox    : (x, y, w, h)
        trusted_source: "tracker" | "motion_model"
            Per the problem statement: which module the estimate *mainly*
            relies on this frame.
        fusion_mode   : "tracker" | "fused" | "motion_model"
            Extra detail on how the estimate was produced (full trust,
            weighted blend, or motion-model only).
        """
        if self._reinit_cooldown > 0:
            self._reinit_cooldown -= 1

        # ── full trust in tracker ──────────────────────────────────────
        if tracker_ok and tracker_conf >= self.HIGH_CONF:
            self._consecutive_failures = 0
            return tracker_bbox, "tracker", "tracker"

        # ── weighted blend ─────────────────────────────────────────────
        if tracker_ok and tracker_conf >= self.LOW_CONF:
            self._consecutive_failures = 0
            denom = tracker_conf + mm_conf + 1e-9
            wt = tracker_conf / denom
            wm = mm_conf / denom
            tb = np.array(tracker_bbox, dtype=np.float64)
            mb = np.array(mm_bbox,     dtype=np.float64)
            blended: BBox = tuple((wt * tb + wm * mb).tolist())
            # Strict binary: whichever module carries the larger weight is the
            # one the estimate "mainly relies on".
            trusted = "tracker" if wt >= wm else "motion_model"
            return blended, trusted, "fused"

        # ── fall back to motion model ───────────────────────────────────
        self._consecutive_failures += 1
        return mm_bbox, "motion_model", "motion_model"

    # ------------------------------------------------------------------
    def should_reinit(self) -> bool:
        return (
            self._consecutive_failures > 0
            and self._consecutive_failures % self.REINIT_INTERVAL == 0
            and self._reinit_cooldown == 0
        )

    # ------------------------------------------------------------------
    def acknowledge_reinit(self) -> None:
        self._reinit_cooldown = self.REINIT_COOLDOWN

    # ------------------------------------------------------------------
    def reset(self) -> None:
        self._consecutive_failures = 0
        self._reinit_cooldown = self.REINIT_COOLDOWN


# ---------------------------------------------------------------------------
# Main System Orchestrator
# ---------------------------------------------------------------------------

class VehicleTrackingSystem:
    """
    Orchestrates VehicleTracker, ConstantVelocityModel, and FusionEngine.

    Usage
    -----
    sys = VehicleTrackingSystem()
    sys.run("video.mp4", initial_bbox=(x, y, w, h))
    sys.save_results("results.json")
    """

    def __init__(
        self,
        tracker_type: str = "CSRT",
        output_video: Optional[str] = None,
        headless: bool = False,
    ) -> None:
        self._obj_tracker   = VehicleTracker(tracker_type)
        self._motion_model: Optional[ConstantVelocityModel] = None
        self._fusion        = FusionEngine()
        self.results: List[TrackingResult] = []
        self._output_video  = output_video
        self._headless      = headless
        self._writer: Optional[cv2.VideoWriter] = None

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def run(self, video_path: str, initial_bbox: BBox) -> List[TrackingResult]:
        """Process an entire video file and return per-frame results."""
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Cannot open video: {video_path!r}")

        fps    = cap.get(cv2.CAP_PROP_FPS) or 25.0
        fw     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        fh     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        n_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"[INFO] Video: {fw}×{fh}  FPS={fps:.1f}  Frames≈{n_frames}")

        # Writer ─────────────────────────────────────────────────────────
        if self._output_video:
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._writer = cv2.VideoWriter(
                self._output_video, fourcc, fps, (fw, fh + _PANEL_H)
            )

        # First frame ────────────────────────────────────────────────────
        ok, frame = cap.read()
        if not ok:
            cap.release()
            raise IOError(
                f"Could not read any frames from {video_path!r}. "
                "The file may be empty, corrupt, or use an unsupported codec."
            )

        # Validate / sanitise the initial bounding box against the frame.
        initial_bbox = _validate_initial_bbox(initial_bbox, frame.shape)

        result = self._initialize(frame, initial_bbox)
        self._visualize_and_write(frame, result)
        frame_id = 1

        # Remaining frames ───────────────────────────────────────────────
        read_failures = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                # Tolerate a few transient decode hiccups before giving up;
                # some containers report spurious failures mid-stream.
                read_failures += 1
                if read_failures >= 5:
                    break
                continue
            read_failures = 0
            if frame is None or frame.size == 0:
                continue
            result = self._process_frame(frame, frame_id)
            self._visualize_and_write(frame, result)
            if frame_id % 50 == 0:
                self._print_status(result)
            frame_id += 1

        cap.release()
        if self._writer:
            self._writer.release()
        if not self._headless:
            cv2.destroyAllWindows()

        self._print_summary()
        return self.results

    # ------------------------------------------------------------------
    def save_results(self, path: str) -> None:
        """Serialise all TrackingResult objects to JSON."""
        payload = {
            "total_frames": len(self.results),
            "results": [
                {**asdict(r), "bbox": list(r.bbox), "velocity": list(r.velocity)}
                for r in self.results
            ],
        }
        with open(path, "w") as fh:
            json.dump(payload, fh, indent=2)
        print(f"[INFO] Results saved → {path}")

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _initialize(self, frame: np.ndarray, bbox: BBox) -> TrackingResult:
        self._obj_tracker.init(frame, bbox)
        self._motion_model = ConstantVelocityModel(bbox)
        result = TrackingResult(
            frame_id=0,
            bbox=bbox,
            tracker_confidence=1.0,
            motion_model_confidence=1.0,
            trusted_source="tracker",
            velocity=(0.0, 0.0),
            fusion_mode="tracker",
        )
        self.results.append(result)
        return result

    # ------------------------------------------------------------------
    def _process_frame(self, frame: np.ndarray, frame_id: int) -> TrackingResult:
        mm = self._motion_model

        # 1. Motion model prediction (happens every frame, always)
        mm_bbox = mm.predict()
        mm_conf = mm.confidence

        # 2. Appearance tracker update (motion prediction aids confidence)
        t_ok, t_bbox, t_conf = self._obj_tracker.update(frame, mm_bbox)

        # 3. Fuse
        final_bbox, source, mode = self._fusion.fuse(
            t_ok, t_bbox, t_conf, mm_bbox, mm_conf, frame_id
        )

        # 4. Feed good tracker observations back to the motion model
        if t_ok and t_conf >= FusionEngine.LOW_CONF:
            mm.update(t_bbox)

        # 4b. On strongly-confident frames, slowly adapt the appearance
        #     template to tolerate lighting / scale changes over time.
        if t_ok and t_conf >= FusionEngine.HIGH_CONF and t_bbox is not None:
            self._obj_tracker.refresh_template(frame, t_bbox, rate=0.08)

        # 5. Periodically re-seed the tracker from the motion model
        if self._fusion.should_reinit():
            match = self._obj_tracker.reinit(frame, mm_bbox)
            if match > 0.0:
                print(f"[Frame {frame_id:05d}] Re-seeding tracker from motion model "
                      f"(appearance match {match:.2f}) …")
                # If the re-seed lands on a strong appearance match, treat it
                # as a trusted fix and snap the motion model onto it too.
                if match >= 0.5:
                    self._motion_model.recenter(mm_bbox)
            self._fusion.acknowledge_reinit()

        vx, vy = mm.velocity
        cb = _clamp_bbox(final_bbox, frame.shape)
        result = TrackingResult(
            frame_id=frame_id,
            bbox=tuple(round(float(v), 2) for v in cb),
            tracker_confidence=round(t_conf, 4),
            motion_model_confidence=round(mm_conf, 4),
            trusted_source=source,
            velocity=(round(vx, 3), round(vy, 3)),
            fusion_mode=mode,
        )
        self.results.append(result)
        return result

    # ------------------------------------------------------------------
    def _visualize_and_write(
        self, frame: np.ndarray, result: TrackingResult
    ) -> None:
        vis = _draw_frame(frame, result, self._motion_model)
        if not self._headless:
            cv2.imshow("Vehicle Tracker  [q = quit]", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt("User quit.")
        if self._writer:
            self._writer.write(vis)

    # ------------------------------------------------------------------
    def _print_status(self, r: TrackingResult) -> None:
        x, y, w, h = (f"{v:.1f}" for v in r.bbox)
        vx, vy = r.velocity
        print(
            f"  Frame {r.frame_id:05d} | "
            f"BBox ({x},{y},{w},{h}) | "
            f"src={r.trusted_source:<12} | "
            f"T={r.tracker_confidence:.2f}  MM={r.motion_model_confidence:.2f} | "
            f"v=({vx:+.1f},{vy:+.1f})"
        )

    # ------------------------------------------------------------------
    def _print_summary(self) -> None:
        trusted = [r.trusted_source for r in self.results]
        modes = [r.fusion_mode for r in self.results]
        n = max(len(trusted), 1)
        tc_mean = sum(r.tracker_confidence for r in self.results) / n
        mm_mean = sum(r.motion_model_confidence for r in self.results) / n
        print("\n╔══════════════════ Tracking Summary ══════════════════╗")
        print(f"║  Total frames        : {n}")
        print(f"║  Trusted = tracker   : {trusted.count('tracker')}  ({100*trusted.count('tracker')/n:.1f} %)")
        print(f"║  Trusted = motion    : {trusted.count('motion_model')}  ({100*trusted.count('motion_model')/n:.1f} %)")
        print(f"║  ── fusion detail ──")
        print(f"║    tracker-only    : {modes.count('tracker')}  ({100*modes.count('tracker')/n:.1f} %)")
        print(f"║    fused (blended) : {modes.count('fused')}  ({100*modes.count('fused')/n:.1f} %)")
        print(f"║    motion-only     : {modes.count('motion_model')}  ({100*modes.count('motion_model')/n:.1f} %)")
        print(f"║  Avg tracker conf    : {tc_mean:.3f}")
        print(f"║  Avg MM conf         : {mm_mean:.3f}")
        print("╚══════════════════════════════════════════════════════╝\n")


# ---------------------------------------------------------------------------
# Visualisation helpers
# ---------------------------------------------------------------------------

_PANEL_H = 110   # pixels added below the frame

_SOURCE_COLOR = {
    "tracker":      (50, 220,  50),    # green
    "fused":        (50, 210, 220),    # cyan
    "motion_model": (30, 140, 255),    # orange
}


def _clamp_bbox(bbox: BBox, shape: Tuple[int, ...]) -> BBox:
    fh, fw = shape[:2]
    x, y, w, h = bbox
    x = max(0.0, min(x, fw - 1))
    y = max(0.0, min(y, fh - 1))
    w = max(1.0, min(w, fw - x))
    h = max(1.0, min(h, fh - y))
    return (x, y, w, h)


def _validate_initial_bbox(bbox: BBox, shape: Tuple[int, ...]) -> BBox:
    """Validate the user-supplied initial box against the first frame.

    Raises ValueError with a clear, human-readable message for boxes that
    cannot possibly be tracked; gently clamps boxes that merely poke a little
    outside the frame.
    """
    fh, fw = shape[:2]
    try:
        x, y, w, h = (float(v) for v in bbox)
    except (TypeError, ValueError):
        raise ValueError(
            f"Initial bounding box must be four numbers (x, y, w, h); got {bbox!r}."
        )

    if w <= 0 or h <= 0:
        raise ValueError(
            f"Initial bounding box has non-positive size (w={w}, h={h}). "
            "Width and height must be greater than zero."
        )
    if x >= fw or y >= fh or x + w <= 0 or y + h <= 0:
        raise ValueError(
            f"Initial bounding box ({x:.0f},{y:.0f},{w:.0f},{h:.0f}) lies entirely "
            f"outside the {fw}x{fh} frame. Check the coordinates."
        )

    clamped = _clamp_bbox((x, y, w, h), shape)
    if clamped[2] < 8 or clamped[3] < 8:
        raise ValueError(
            f"Initial bounding box is too small after clamping to the frame "
            f"({clamped[2]:.0f}x{clamped[3]:.0f} px). Select a larger region."
        )
    if clamped != (x, y, w, h):
        print(f"[WARN] Initial box adjusted to fit frame: "
              f"({clamped[0]:.0f},{clamped[1]:.0f},{clamped[2]:.0f},{clamped[3]:.0f})")
    return clamped


def _conf_bar(
    panel: np.ndarray,
    label: str,
    conf: float,
    origin: Tuple[int, int],
    bar_len: int = 180,
    color: Tuple[int, int, int] = (80, 200, 80),
) -> None:
    ox, oy = origin
    cv2.putText(panel, label, (ox, oy + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1, cv2.LINE_AA)
    cv2.rectangle(panel, (ox + 55, oy), (ox + 55 + bar_len, oy + 14), (55, 55, 55), -1)
    filled = int(conf * bar_len)
    if filled > 0:
        cv2.rectangle(panel, (ox + 55, oy), (ox + 55 + filled, oy + 14), color, -1)
    cv2.putText(panel, f"{conf:.2f}", (ox + 55 + bar_len + 6, oy + 12),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (190, 190, 190), 1, cv2.LINE_AA)


def _draw_frame(
    frame: np.ndarray,
    result: TrackingResult,
    mm: Optional[ConstantVelocityModel],
) -> np.ndarray:
    vis = frame.copy()
    fh, fw = vis.shape[:2]
    color = _SOURCE_COLOR[result.fusion_mode]

    x, y, w, h = (int(v) for v in result.bbox)
    cx, cy = x + w // 2, y + h // 2

    # Bounding box
    cv2.rectangle(vis, (x, y), (x + w, y + h), color, 2)

    # Dashed corner accents (cosmetic)
    d = min(w, h) // 5
    for px, py in [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]:
        sx = 1 if px == x else -1
        sy = 1 if py == y else -1
        cv2.line(vis, (px, py), (px + sx * d, py), color, 2)
        cv2.line(vis, (px, py), (px, py + sy * d), color, 2)

    # Centre dot
    cv2.circle(vis, (cx, cy), 4, color, -1)

    # Velocity arrow (from motion model)
    if mm is not None:
        vx, vy = mm.velocity
        speed = math.hypot(vx, vy)
        if speed > 0.5:
            scale = min(40.0, 5.0 * speed) / (speed + 1e-9)
            ex = int(cx + vx * scale)
            ey = int(cy + vy * scale)
            cv2.arrowedLine(vis, (cx, cy), (ex, ey), (220, 80, 220), 2, tipLength=0.35)

    # Motion-model ghost box (dashed look via thin rect)
    if mm is not None:
        gx, gy, gw, gh = (int(v) for v in _clamp_bbox(
            (mm._kf.statePost[0, 0] - mm._kf.statePost[2, 0] / 2,
             mm._kf.statePost[1, 0] - mm._kf.statePost[3, 0] / 2,
             mm._kf.statePost[2, 0],
             mm._kf.statePost[3, 0]),
            frame.shape,
        ))
        cv2.rectangle(vis, (gx, gy), (gx + gw, gy + gh), (30, 100, 200), 1)

    # ── Info panel ──────────────────────────────────────────────────────
    panel = np.zeros((_PANEL_H, fw, 3), dtype=np.uint8)
    panel[:] = (20, 20, 20)

    src_label = result.trusted_source.upper().replace("_", " ")
    mode_label = result.fusion_mode.upper().replace("_", " ")
    cv2.putText(panel, f"Frame {result.frame_id:05d}  |  Trusted: {src_label}  ({mode_label})",
                (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.58, color, 2, cv2.LINE_AA)
    cv2.putText(
        panel,
        f"BBox  x={result.bbox[0]:.1f}  y={result.bbox[1]:.1f}  "
        f"w={result.bbox[2]:.1f}  h={result.bbox[3]:.1f}   "
        f"v=({result.velocity[0]:+.1f}, {result.velocity[1]:+.1f}) px/fr",
        (10, 44), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (170, 170, 170), 1, cv2.LINE_AA,
    )

    _conf_bar(panel, "Tracker:",  result.tracker_confidence,      (10, 62),  color=(50, 220, 50))
    _conf_bar(panel, "Mot.Model:", result.motion_model_confidence, (10, 84), color=(30, 140, 255))

    # legend
    lx = fw - 310
    for i, (lbl, col) in enumerate(
        [("■ Tracker", (50,220,50)), ("■ Fused", (50,210,220)), ("■ Motion Model", (30,140,255))]
    ):
        cv2.putText(panel, lbl, (lx + i * 100, 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, col, 1, cv2.LINE_AA)

    return np.vstack([vis, panel])