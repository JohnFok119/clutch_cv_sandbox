#!/usr/bin/env python3
"""
Desktop Video Preview — Run clutch_v1 YOLO model on recorded video.

Usage:
    python preview_video.py <video_path> [--save output.mp4] [--export-frames dir/]

Requirements:
    pip install ultralytics opencv-python-headless numpy

This script uses Ultralytics to load the TFLite model and run inference on
each frame, drawing bounding boxes in real-time. It's designed to match the
mobile pipeline as closely as possible so you can test changes without
going to the basketball court.
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────

MODEL_PATH = Path(__file__).parent.parent / "mobile" / "assets" / "models" / "clutch_v1" / "best_float16.tflite"
INPUT_SIZE = 640
NUM_CLASSES = 3
NUM_BOXES = 8400
STRIDE = 7  # 4 box coords + 3 class scores

# Thresholds — must match tflite.service.ts
MIN_BALL_CONFIDENCE = 0.15
MIN_HOOP_CONFIDENCE = 0.15
MIN_PERSON_CONFIDENCE = 0.2
MIN_ANY_CONFIDENCE = min(MIN_BALL_CONFIDENCE, MIN_HOOP_CONFIDENCE, MIN_PERSON_CONFIDENCE)

CLASS_NAMES = {0: "basketball", 1: "hoop", 2: "person"}
CLASS_COLORS = {
    0: (0, 165, 255),   # orange — ball
    1: (0, 255, 0),     # green  — hoop
    2: (255, 255, 0),   # cyan   — person
}

# ── TFLite Inference ───────────────────────────────────────────────────

def load_tflite_model(model_path: str):
    """Load a TFLite model using the fastest available runtime.

    Priority: ai_edge_litert (instant) > tflite_runtime > tensorflow (slow).
    """
    import time as _t
    t0 = _t.time()

    interpreter = None

    # 1. ai-edge-litert — official lightweight replacement (Python 3.13 compatible)
    try:
        from ai_edge_litert import interpreter as litert
        interpreter = litert.Interpreter(model_path=str(model_path))
    except ImportError:
        pass

    # 2. tflite_runtime — standalone TFLite package
    if interpreter is None:
        try:
            import tflite_runtime.interpreter as tflite
            interpreter = tflite.Interpreter(model_path=str(model_path))
        except ImportError:
            pass

    # 3. Full tensorflow — slow (~15s+), last resort
    if interpreter is None:
        try:
            import tensorflow as tf
            interpreter = tf.lite.Interpreter(model_path=str(model_path))
        except ImportError:
            print("ERROR: No TFLite runtime found.")
            print("Install with: pip install ai-edge-litert")
            sys.exit(1)

    interpreter.allocate_tensors()
    print(f"  Loaded in {_t.time() - t0:.1f}s")
    return interpreter


def run_tflite_inference(interpreter, frame: np.ndarray) -> np.ndarray:
    """Run inference on a single frame. Returns raw output tensor."""
    input_details = interpreter.get_input_details()
    output_details = interpreter.get_output_details()

    # Preprocess: resize to 640x640, normalize
    resized = cv2.resize(frame, (INPUT_SIZE, INPUT_SIZE))
    input_data = resized.astype(np.float32) / 255.0
    input_data = np.expand_dims(input_data, axis=0)

    # Check if model expects uint8 (quantized) or float32
    if input_details[0]["dtype"] == np.uint8:
        input_data = resized.astype(np.uint8)
        input_data = np.expand_dims(input_data, axis=0)

    interpreter.set_tensor(input_details[0]["index"], input_data)
    interpreter.invoke()
    output = interpreter.get_tensor(output_details[0]["index"])
    return output


# ── IoU + NMS helpers ─────────────────────────────────────────────────

def compute_iou(ax, ay, aw, ah, bx, by, bw, bh):
    """Intersection over Union for two boxes (x, y, w, h format)."""
    x1 = max(ax, bx)
    y1 = max(ay, by)
    x2 = min(ax + aw, bx + bw)
    y2 = min(ay + ah, by + bh)
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0


NMS_IOU_THRESHOLD = 0.45


# ── YOLO Output Parsing (mirrors tflite.service.ts) ───────────────────

def parse_yolo_output(output: np.ndarray) -> dict:
    """
    Parse YOLOv8 output tensor into detections.
    Mirrors the TypeScript parseYoloOutput() logic exactly.

    Output shape: [1, 7, 8400] → data[row][col]
    Row 0-3: cx, cy, w, h (normalized 0-1)
    Row 4-6: class scores (ball, hoop, person)
    """
    data = output.flatten()
    n = NUM_BOXES

    best_ball = None
    best_hoop = None
    people = []

    for i in range(n):
        cx = data[i]
        cy = data[n + i]
        w  = data[2 * n + i]
        h  = data[3 * n + i]
        p0 = data[4 * n + i]  # ball
        p1 = data[5 * n + i]  # hoop
        p2 = data[6 * n + i]  # person

        max_cls = max(p0, p1, p2)
        if max_cls < MIN_ANY_CONFIDENCE:
            continue

        # Reject out-of-bounds boxes (matches export_training_data.py)
        if cx < 0 or cx > 1 or cy < 0 or cy > 1 or w <= 0 or h <= 0:
            continue

        # Class-winner check: only the dominant class gets the box.
        # Matches tflite.service.ts and export_training_data.py.
        if p0 > p1 and p0 > p2 and p0 >= MIN_BALL_CONFIDENCE:
            if best_ball is None or p0 > best_ball["conf"]:
                best_ball = {"cx": cx, "cy": cy, "w": w, "h": h, "conf": float(p0), "cls": 0}
        elif p1 > p0 and p1 > p2 and p1 >= MIN_HOOP_CONFIDENCE:
            if best_hoop is None or p1 > best_hoop["conf"]:
                best_hoop = {"cx": cx, "cy": cy, "w": w, "h": h, "conf": float(p1), "cls": 1}
        elif p2 >= MIN_PERSON_CONFIDENCE:
            people.append({"cx": cx, "cy": cy, "w": w, "h": h, "conf": float(p2), "cls": 2})

    # ── NMS for people (model has nms: false) ─────────────────────────
    people.sort(key=lambda p: p["conf"], reverse=True)
    kept_people = []
    for person in people:
        suppressed = False
        for kept in kept_people:
            iou = compute_iou(
                person["cx"] - person["w"] / 2, person["cy"] - person["h"] / 2, person["w"], person["h"],
                kept["cx"] - kept["w"] / 2,     kept["cy"] - kept["h"] / 2,     kept["w"],   kept["h"],
            )
            if iou > NMS_IOU_THRESHOLD:
                suppressed = True
                break
        if not suppressed:
            kept_people.append(person)

    return {"ball": best_ball, "hoop": best_hoop, "people": kept_people}


def detection_to_pixel(det: dict, frame_w: int, frame_h: int) -> dict:
    """Convert normalized detection to pixel coordinates in the original frame."""
    if det is None:
        return None

    # For ball/hoop: clamp box size (mirrors toBallDetection / toHoopDetection)
    max_size = 0.04 if det["cls"] == 0 else 0.075 if det["cls"] == 1 else 1.0
    cw = min(det["w"], max_size)
    ch = min(det["h"], max_size)

    if det["cls"] in (0, 1):
        # Ball/hoop: use right/bottom edge of predicted box
        # The model has a systematic offset — objects appear at the edge, not center
        right_edge = det["cx"] + det["w"] / 2
        bottom_edge = det["cy"] + det["h"] / 2
        x = (right_edge - cw / 2) * frame_w
        y = (bottom_edge - ch / 2) * frame_h
    else:
        # Person: shift center (mirrors toDetection)
        shift = 0.25
        adj_cx = det["cx"] + det["w"] * shift
        adj_cy = det["cy"] + det["h"] * shift
        x = (adj_cx - det["w"] / 2) * frame_w
        y = (adj_cy - det["h"] / 2) * frame_h
        cw = det["w"]
        ch = det["h"]

    return {
        "x": max(0, int(x)),
        "y": max(0, int(y)),
        "w": max(1, int(cw * frame_w)),
        "h": max(1, int(ch * frame_h)),
        "conf": det["conf"],
        "cls": det["cls"],
    }


# ── Drawing ────────────────────────────────────────────────────────────

def draw_detections(frame: np.ndarray, detections: dict) -> np.ndarray:
    """Draw bounding boxes on frame."""
    h, w = frame.shape[:2]
    annotated = frame.copy()

    # Draw people first (behind ball/hoop)
    for person in detections["people"]:
        px = detection_to_pixel(person, w, h)
        if px:
            color = CLASS_COLORS[2]
            cv2.rectangle(annotated, (px["x"], px["y"]),
                         (px["x"] + px["w"], px["y"] + px["h"]), color, 2)
            label = f'person {px["conf"]:.0%}'
            cv2.putText(annotated, label, (px["x"], px["y"] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

    # Draw hoop
    if detections["hoop"]:
        px = detection_to_pixel(detections["hoop"], w, h)
        if px:
            color = CLASS_COLORS[1]
            cv2.rectangle(annotated, (px["x"], px["y"]),
                         (px["x"] + px["w"], px["y"] + px["h"]), color, 3)
            label = f'hoop {px["conf"]:.0%}'
            cv2.putText(annotated, label, (px["x"], px["y"] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Draw ball (most prominent)
    if detections["ball"]:
        px = detection_to_pixel(detections["ball"], w, h)
        if px:
            color = CLASS_COLORS[0]
            is_ghost = detections.get("ball_is_ghost", False)
            if is_ghost:
                # Dashed rectangle for ghost predictions
                x1, y1 = px["x"], px["y"]
                x2, y2 = x1 + px["w"], y1 + px["h"]
                dash_len = 6
                # Top and bottom edges
                for edge_y in [y1, y2]:
                    x = x1
                    while x < x2:
                        cv2.line(annotated, (x, edge_y), (min(x + dash_len, x2), edge_y), color, 2)
                        x += dash_len * 2
                # Left and right edges
                for edge_x in [x1, x2]:
                    y = y1
                    while y < y2:
                        cv2.line(annotated, (edge_x, y), (edge_x, min(y + dash_len, y2)), color, 2)
                        y += dash_len * 2
                label = f'ball (ghost)'
            else:
                cv2.rectangle(annotated, (px["x"], px["y"]),
                             (px["x"] + px["w"], px["y"] + px["h"]), color, 3)
                label = f'ball {px["conf"]:.0%}'
            cv2.putText(annotated, label, (px["x"], px["y"] - 5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # Stats overlay
    is_ghost = detections.get("ball_is_ghost", False)
    if detections["ball"]:
        ball_status = f'Ball: {detections["ball"]["conf"]:.0%}' + (" (ghost)" if is_ghost else "")
    else:
        ball_status = "Ball: —"
    hoop_status = f'Hoop: {detections["hoop"]["conf"]:.0%}' if detections["hoop"] else "Hoop: —"
    people_count = f'People: {len(detections["people"])}'
    cv2.putText(annotated, f'{ball_status} | {hoop_status} | {people_count}',
               (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    return annotated


# ── Export Frames & Ground Truth ───────────────────────────────────────

def export_frames_and_detections(video_path: str, interpreter, output_dir: str, target_fps: float = 10):
    """Extract frames from video and run inference, saving results for regression testing."""
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {video_path}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    frame_interval = max(1, int(video_fps / target_fps))

    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    ground_truth = []
    frame_idx = 0
    exported = 0

    print(f"Exporting frames at ~{target_fps}fps (every {frame_interval} frames)...")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_interval == 0:
            fname = f"frame_{exported:04d}.jpg"
            cv2.imwrite(os.path.join(frames_dir, fname), frame)

            output = run_tflite_inference(interpreter, frame)
            dets = parse_yolo_output(output)
            h, w = frame.shape[:2]

            entry = {
                "frame": fname,
                "frame_index": frame_idx,
                "timestamp_ms": int(frame_idx / video_fps * 1000),
                "ball": detection_to_pixel(dets["ball"], w, h) if dets["ball"] else None,
                "hoop": detection_to_pixel(dets["hoop"], w, h) if dets["hoop"] else None,
                "people_count": len(dets["people"]),
                "people": [detection_to_pixel(p, w, h) for p in dets["people"]],
            }
            ground_truth.append(entry)
            exported += 1

            if exported % 50 == 0:
                print(f"  Exported {exported} frames...")

        frame_idx += 1

    cap.release()

    gt_path = os.path.join(output_dir, "model_output.json")
    with open(gt_path, "w") as f:
        json.dump(ground_truth, f, indent=2)

    print(f"\nDone! Exported {exported} frames to {frames_dir}/")
    print(f"Model output saved to {gt_path}")
    print(f"\nNext steps:")
    print(f"  1. Review model_output.json — correct any wrong detections")
    print(f"  2. Save as ground_truth.json for regression testing")


# ── Main ───────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Desktop video preview with clutch_v1 YOLO model")
    parser.add_argument("video", help="Path to video file (.mov, .mp4)")
    parser.add_argument("--model", default=str(MODEL_PATH), help="Path to TFLite model")
    parser.add_argument("--save", help="Save annotated video to this path")
    parser.add_argument("--export-frames", help="Export frames + detections to this directory for regression testing")
    parser.add_argument("--fps", type=float, default=10, help="Target FPS for frame export (default: 10)")
    parser.add_argument("--skip", type=int, default=1, help="Process every Nth frame (default: 1 = all frames, 2 = 2x speed, etc.)")
    parser.add_argument("--no-display", action="store_true", help="Skip live display (for headless/CI)")
    args = parser.parse_args()

    if not os.path.exists(args.video):
        print(f"ERROR: Video not found: {args.video}")
        sys.exit(1)

    if not os.path.exists(args.model):
        print(f"ERROR: Model not found: {args.model}")
        print(f"Expected at: {args.model}")
        sys.exit(1)

    print(f"Loading model: {args.model}")
    interpreter = load_tflite_model(args.model)
    print("Model loaded!")

    # Export mode: extract frames and detections for regression testing
    if args.export_frames:
        export_frames_and_detections(args.video, interpreter, args.export_frames, args.fps)
        return

    # Live preview mode
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {args.video}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    skip = max(1, args.skip)
    print(f"Video: {video_w}x{video_h} @ {video_fps:.0f}fps, {total_frames} frames (skip={skip})")

    # Setup video writer if saving
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save, fourcc, video_fps, (video_w, video_h))
        print(f"Saving to: {args.save}")

    frame_idx = 0
    start_time = time.time()

    # ── Ball Tracker (mirrors mobile Kalman+Tracker behavior) ─────────
    class BallTracker:
        """Velocity-based ball tracker with ghost prediction.
        Fills in gaps when YOLO loses the ball during shot arcs."""

        def __init__(self):
            self.cx = 0.0       # normalized center x
            self.cy = 0.0       # normalized center y
            self.vx = 0.0       # velocity x (change per frame)
            self.vy = 0.0       # velocity y (change per frame)
            self.w = 0.03       # width (normalized)
            self.h = 0.03       # height (normalized)
            self.conf = 0.0     # last confidence
            self.active = False # whether we have a tracked ball
            self.is_ghost = False
            self.missed = 0     # frames since last YOLO detection
            self.alpha = 0.4    # velocity smoothing factor

        # Tuning constants
        MAX_GHOST_FRAMES = 12   # predict for up to 12 frames (~400ms at 30fps)
        MAX_JUMP = 0.20         # reject if ball teleports > 20% of frame
        REACQUIRE_CONF = 0.35   # higher threshold to re-acquire after losing
        # Confidence threshold — allow ball-on-person only if model is very sure
        BALL_ON_PERSON_CONF = 0.6

        def update(self, raw_ball, people):
            """Process one frame. Returns (detection_dict, is_ghost) or (None, False)."""

            # Containment check: if ball center is inside any person box,
            # it's likely a false positive (head/hand/body misdetection).
            # IoU fails here because a tiny ball inside a large person box has ~0.01 IoU.
            if raw_ball and raw_ball["conf"] < self.BALL_ON_PERSON_CONF:
                bcx, bcy = raw_ball["cx"], raw_ball["cy"]
                for person in people:
                    px1 = person["cx"] - person["w"] / 2
                    py1 = person["cy"] - person["h"] / 2
                    px2 = person["cx"] + person["w"] / 2
                    py2 = person["cy"] + person["h"] / 2
                    if px1 <= bcx <= px2 and py1 <= bcy <= py2:
                        raw_ball = None  # ball center is inside a person → suppress
                        break

            if raw_ball:
                new_cx, new_cy = raw_ball["cx"], raw_ball["cy"]

                if self.active and self.missed < 15:
                    # Validate: reject teleports
                    dx = abs(new_cx - self.cx)
                    dy = abs(new_cy - self.cy)
                    if max(dx, dy) > self.MAX_JUMP:
                        # Teleport — reject and treat as missed frame
                        return self._predict_ghost()
                elif not self.active:
                    # Re-acquiring after long loss — need higher confidence
                    if raw_ball["conf"] < self.REACQUIRE_CONF:
                        return None, False

                # Good detection — update tracker
                if self.active and self.missed < 5:
                    # Smooth velocity with exponential moving average
                    raw_vx = new_cx - self.cx
                    raw_vy = new_cy - self.cy
                    self.vx = self.alpha * raw_vx + (1 - self.alpha) * self.vx
                    self.vy = self.alpha * raw_vy + (1 - self.alpha) * self.vy
                else:
                    self.vx = 0.0
                    self.vy = 0.0

                self.cx = new_cx
                self.cy = new_cy
                self.w = raw_ball["w"]
                self.h = raw_ball["h"]
                self.conf = raw_ball["conf"]
                self.active = True
                self.is_ghost = False
                self.missed = 0
                return self._as_detection(), False

            else:
                # No YOLO detection — use ghost prediction
                return self._predict_ghost()

        def _predict_ghost(self):
            """Predict ball position using last known velocity."""
            self.missed += 1
            if not self.active or self.missed > self.MAX_GHOST_FRAMES:
                if self.missed > self.MAX_GHOST_FRAMES:
                    self.active = False
                return None, False

            # Coast using velocity
            self.cx += self.vx
            self.cy += self.vy
            # Apply simple gravity (ball arcs downward)
            self.vy += 0.002  # slight downward acceleration
            self.is_ghost = True
            return self._as_detection(), True

        def _as_detection(self):
            return {
                "cx": self.cx, "cy": self.cy,
                "w": self.w, "h": self.h,
                "conf": self.conf, "cls": 0,
            }

    tracker = BallTracker()

    print("Processing... (press 'q' to quit, SPACE to pause)")
    paused = False

    while True:
        if not paused:
            # Skip frames for speedup
            for _ in range(skip - 1):
                if not cap.grab():
                    break

            ret, frame = cap.read()
            if not ret:
                break

            # Run inference
            output = run_tflite_inference(interpreter, frame)
            detections = parse_yolo_output(output)

            # ── Ball tracking ────────────────────────────────────────
            tracked_ball, is_ghost = tracker.update(
                detections["ball"], detections["people"]
            )
            detections["ball"] = tracked_ball
            detections["ball_is_ghost"] = is_ghost

            # Draw and display
            annotated = draw_detections(frame, detections)

            # Add frame counter
            elapsed = time.time() - start_time
            proc_fps = (frame_idx + 1) / elapsed if elapsed > 0 else 0
            cv2.putText(annotated, f"Frame {frame_idx}/{total_frames} | {proc_fps:.1f} fps",
                       (10, video_h - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)

            if writer:
                writer.write(annotated)

            if not args.no_display:
                # Resize for display if video is very large
                display = annotated
                if video_w > 1280:
                    scale = 1280 / video_w
                    display = cv2.resize(annotated, (1280, int(video_h * scale)))
                cv2.imshow("Clutch v1 — Desktop Preview", display)

            frame_idx += 1

        if not args.no_display:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                paused = not paused
        elif paused:
            break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"\nProcessed {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} fps)")


if __name__ == "__main__":
    main()
