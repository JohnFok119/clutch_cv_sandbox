#!/usr/bin/env python3
"""
RF-DETR PyTorch Video Preview — Run fine-tuned rf-detr-large model on recorded video.

Usage:
    python preview_video_rfdetr.py <video_path> [--model models/rf-detr-large.pth]
                                   [--save output.mp4] [--skip N] [--no-display]
                                   [--threshold 0.3]
    python preview_video_rfdetr.py videos/2v2_ideal_sunset.MOV --skip 60

Requirements:
    pip install rfdetr opencv-python numpy Pillow

This script uses the rfdetr package to load a fine-tuned RF-DETR Large checkpoint
and runs inference on each video frame, drawing bounding boxes for:
  - ball     (class 1) — orange
  - number   (class 2) — gray
  - player   (class 3) — cyan
  - referee  (class 4) — magenta
  - rim      (class 5) — green
"""

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

# ── Configuration ──────────────────────────────────────────────────────────────

DEFAULT_MODEL_PATH = Path(__file__).parent / "models" / "rf-detr-large.pth"

# Per-class confidence thresholds (tune as needed)
# Model class IDs: 1=ball, 2=number, 3=player, 4=referee, 5=rim
MIN_BALL_CONFIDENCE   = 0.25
MIN_RIM_CONFIDENCE    = 0.25
MIN_PERSON_CONFIDENCE = 0.30
MIN_OTHER_CONFIDENCE  = 0.30

CLASS_NAMES = {1: "ball", 2: "number", 3: "player", 4: "referee", 5: "rim"}
CLASS_COLORS = {
    1: (0, 165, 255),   # orange  — ball
    2: (200, 200, 200), # gray    — number
    3: (255, 255, 0),   # cyan    — player
    4: (255, 0, 255),   # magenta — referee
    5: (0, 255, 0),     # green   — rim
}
CLASS_THRESHOLDS = {
    1: MIN_BALL_CONFIDENCE,
    2: MIN_OTHER_CONFIDENCE,
    3: MIN_PERSON_CONFIDENCE,
    4: MIN_PERSON_CONFIDENCE,
    5: MIN_RIM_CONFIDENCE,
}

# Lowest threshold passed to RF-DETR; we filter further per class below.
GLOBAL_THRESHOLD = min(CLASS_THRESHOLDS.values())

# ── Model Loading ──────────────────────────────────────────────────────────────

def load_rfdetr_model(model_path: str):
    """Load the fine-tuned RF-DETR Large model from a .pth checkpoint.

    Supports two checkpoint formats:
      1. Full model object  — serialized RFDETRLarge instance (torch.save(model, ...))
      2. State-dict         — rfdetr-style checkpoint (uses pretrain_weights parameter)
    """
    import torch
    try:
        from rfdetr import RFDETRLarge
    except ImportError:
        print("ERROR: rfdetr package not found.")
        print("Install with: pip install rfdetr")
        sys.exit(1)

    print(f"Loading RF-DETR Large from: {model_path}")
    t0 = time.time()

    # Peek at the checkpoint to decide how to load it
    raw = torch.load(model_path, map_location="cpu", weights_only=False)

    if isinstance(raw, RFDETRLarge):
        # Format 1: full model object was torch.save'd directly
        model = raw
        # Determine available device and patch model state accordingly.
        # The serialized model may reference 'cuda' even when CUDA is unavailable.
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.model.device = device
        model.model.model.to(device)
        model.model.model.eval()

        # Patch: transformers 4.42+ no longer auto-exposes config._output_attentions
        # as config.output_attentions via __getattribute__. Set it explicitly.
        try:
            backbone = model.model.model.backbone[0]
            dino_cfg = backbone.encoder.encoder.config
            if not hasattr(dino_cfg, "output_attentions"):
                dino_cfg.output_attentions = getattr(dino_cfg, "_output_attentions", False)
            if not hasattr(dino_cfg, "output_hidden_states"):
                dino_cfg.output_hidden_states = getattr(dino_cfg, "_output_hidden_states", False)
        except (AttributeError, IndexError):
            pass  # Best-effort patch; if the structure differs, let it fail naturally
    else:
        # Format 2: state-dict checkpoint — use rfdetr's pretrain_weights loader
        model = RFDETRLarge(pretrain_weights=str(model_path))

    print(f"  Model loaded in {time.time() - t0:.1f}s")
    return model


# ── Inference ──────────────────────────────────────────────────────────────────

def run_rfdetr_inference(model, frame: np.ndarray):
    """
    Run RF-DETR inference on a BGR OpenCV frame.

    Returns a supervision.Detections object (or None if nothing found).
    RF-DETR handles NMS internally, so no post-processing is needed.
    """
    from PIL import Image

    # Convert BGR → RGB PIL image for the model
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(rgb)

    detections = model.predict(pil_img, threshold=GLOBAL_THRESHOLD)
    return detections


# ── Drawing ────────────────────────────────────────────────────────────────────

def draw_detections(frame: np.ndarray, detections) -> np.ndarray:
    """
    Draw bounding boxes and labels on a copy of frame.

    `detections` is a supervision.Detections object with:
      - xyxy: (N, 4) array of [x1, y1, x2, y2] in pixel coords
      - class_id: (N,) array of integer class IDs
      - confidence: (N,) array of float scores
    """
    annotated = frame.copy()

    if detections is None or len(detections) == 0:
        _draw_stats(annotated, ball_text="Ball: —", rim_text="Rim: —", people_count=0)
        return annotated

    ball_conf = None
    rim_conf = None
    people_count = 0

    # Sort by confidence descending so higher-confidence boxes paint on top
    indices = np.argsort(detections.confidence)[::-1]

    for idx in indices:
        cls_id = int(detections.class_id[idx])
        conf   = float(detections.confidence[idx])
        box    = detections.xyxy[idx]  # [x1, y1, x2, y2]

        # Apply per-class threshold
        if conf < CLASS_THRESHOLDS.get(cls_id, 0.3):
            continue

        x1, y1, x2, y2 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        color = CLASS_COLORS.get(cls_id, (255, 255, 255))
        label_name = CLASS_NAMES.get(cls_id, f"cls{cls_id}")
        label = f"{label_name} {conf:.0%}"

        thickness = 3 if cls_id in (1, 5) else 2  # thicker for ball/rim
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)
        cv2.putText(annotated, label, (x1, max(y1 - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)

        if cls_id == 1:
            ball_conf = conf
        elif cls_id == 5:
            rim_conf = conf
        elif cls_id in (3, 4):
            people_count += 1

    ball_text   = f"Ball: {ball_conf:.0%}"   if ball_conf   is not None else "Ball: —"
    rim_text    = f"Rim: {rim_conf:.0%}"     if rim_conf    is not None else "Rim: —"

    _draw_stats(annotated, ball_text, rim_text, people_count)
    return annotated


def _draw_stats(frame: np.ndarray, ball_text: str, rim_text: str, people_count: int):
    """Overlay detection summary in the top-left corner."""
    status = f"{ball_text} | {rim_text} | People: {people_count}"
    cv2.putText(frame, status, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)


# ── Main ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Desktop video preview using fine-tuned RF-DETR Large (PyTorch)"
    )
    parser.add_argument("video",    help="Path to video file (.mov, .mp4, etc.)")
    parser.add_argument("--model",  default=str(DEFAULT_MODEL_PATH),
                        help="Path to .pth model checkpoint (default: models/rf-detr-large.pth)")
    parser.add_argument("--save",   help="Save annotated video to this path (e.g. output.mp4)")
    parser.add_argument("--skip",   type=int, default=1,
                        help="Process every Nth frame for faster preview (default: 1 = all frames)")
    parser.add_argument("--no-display", action="store_true",
                        help="Skip live window display (headless mode)")
    parser.add_argument("--threshold", type=float, default=None,
                        help="Override global confidence threshold (e.g. 0.3)")
    parser.add_argument("--output-fps", type=float, default=60,
                        help="FPS for saved output video (default: 60)")
    args = parser.parse_args()

    # Validate paths
    if not os.path.exists(args.video):
        print(f"ERROR: Video not found: {args.video}")
        sys.exit(1)
    if not os.path.exists(args.model):
        print(f"ERROR: Model not found: {args.model}")
        sys.exit(1)

    # Optional global threshold override
    global GLOBAL_THRESHOLD
    if args.threshold is not None:
        GLOBAL_THRESHOLD = args.threshold
        print(f"Global threshold override: {GLOBAL_THRESHOLD}")

    # Load model
    model = load_rfdetr_model(args.model)

    # Open video
    cap = cv2.VideoCapture(args.video)
    if not cap.isOpened():
        print(f"ERROR: Cannot open video: {args.video}")
        sys.exit(1)

    video_fps    = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    video_w      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    video_h      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    skip         = max(1, args.skip)

    print(f"Video: {video_w}x{video_h} @ {video_fps:.1f}fps, {total_frames} frames (skip={skip})")

    # Setup video writer
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        output_fps = args.output_fps
        writer = cv2.VideoWriter(args.save, fourcc, output_fps, (video_w, video_h))
        print(f"Saving annotated video to: {args.save} @ {output_fps}fps")

    frame_idx  = 0
    start_time = time.time()
    paused     = False

    print("Processing... (press 'q' to quit, SPACE to pause)")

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
            detections = run_rfdetr_inference(model, frame)

            # Draw bounding boxes
            annotated = draw_detections(frame, detections)

            # Frame counter overlay
            elapsed  = time.time() - start_time
            proc_fps = (frame_idx + 1) / elapsed if elapsed > 0 else 0
            cv2.putText(
                annotated,
                f"Frame {frame_idx}/{total_frames} | {proc_fps:.1f} fps",
                (10, video_h - 10),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1,
            )

            if writer:
                writer.write(annotated)

            if not args.no_display:
                display = annotated
                if video_w > 1280:
                    scale   = 1280 / video_w
                    display = cv2.resize(annotated, (1280, int(video_h * scale)))
                cv2.imshow("RF-DETR Large — Desktop Preview", display)

            frame_idx += 1

        if not args.no_display:
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord(" "):
                paused = not paused
        else:
            if not ret:
                break

    cap.release()
    if writer:
        writer.release()
    cv2.destroyAllWindows()

    elapsed = time.time() - start_time
    print(f"\nDone. Processed {frame_idx} frames in {elapsed:.1f}s ({frame_idx/elapsed:.1f} fps avg)")


if __name__ == "__main__":
    main()
