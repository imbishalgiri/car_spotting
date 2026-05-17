import argparse
from pathlib import Path

import cv2
import torch
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
RAW_FOOTAGES = ROOT / "raw_footages"
TRACKED_FOOTAGES = ROOT / "tracked_footages"
MODELS_DIR = ROOT / "models"


def resolve_project_path(path: str, *, subdir: Path) -> Path:
    """Resolve a path under the project (absolute paths unchanged)."""
    p = Path(path)
    if p.is_absolute():
        return p
    if len(p.parts) > 1:
        return ROOT / p
    return subdir / p


def get_device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")

def color_for_id(track_id: int):
    """Deterministic BGR color from track ID."""
    r = int((track_id * 67) % 256)
    g = int((track_id * 131) % 256)
    b = int((track_id * 97) % 256)
    return (b, g, r)

def draw_hud(frame: np.ndarray, count: int, unique_ids: set, peak_active: int):
    _, w = frame.shape[:2]
    panel_w, panel_h = 280, 150
    x0, y0 = w - panel_w - 60, 60

    overlay = frame.copy()
    cv2.rectangle(overlay, (x0, y0), (x0+panel_w, y0+panel_h), (0,0,0), -1)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

    tx = x0 + 15
    cv2.putText(frame, "VEHICLE TRACKING", (tx, y0+25), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)
    cv2.line(frame, (tx, y0+40), (x0+panel_w-15, y0+40), (100,100,100), 1)

    cv2.putText(frame, str(count), (tx, y0+100), 
                cv2.FONT_HERSHEY_DUPLEX, 1.8, (0,255,100), 2, cv2.LINE_AA)
    cv2.putText(frame, "ACTIVE", (tx+5, y0+125), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,255,150), 1, cv2.LINE_AA)
    cv2.putText(frame, f"TOTAL: {len(unique_ids)}", (tx+155, y0+75), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255,200,100), 1, cv2.LINE_AA)
    cv2.putText(frame, f"PEAK: {peak_active}", (tx+155, y0+100), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200,150,200), 1, cv2.LINE_AA)

# Main tracker 
def track_vehicles(config: dict):
    """Run vehicle detection and tracking on a video."""
    
    # Setup
    model = YOLO(config["model_path"])
    device = get_device()
    
    # State
    unique_ids = set()
    active_counts = []
    peak_active = 0
    
    # Open video
    video_capture = cv2.VideoCapture(config["video_in"])
    if not video_capture.isOpened():
        raise FileNotFoundError(f"Can't open video: {config['video_in']}")
    
    fps = video_capture.get(cv2.CAP_PROP_FPS)
    width = int(video_capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(video_capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(video_capture.get(cv2.CAP_PROP_FRAME_COUNT))
    
    frames_to_process = min(config["max_frames"], total_frames) if config["max_frames"] else total_frames
    
    # Output video
    video_out = Path(config["video_out"])
    video_out.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(str(video_out), fourcc, fps, (width, height))
    
    print(f"Processing {frames_to_process} frames...\n")
    
    
    for frame_idx in range(frames_to_process):

        ret, frame = video_capture.read()

        if not ret:
            break
        
        print(f"Processing frame {frame_idx}/{frames_to_process}", end="\r")
        
        # Run YOLO + ByteTrack
        results = model.track(
            frame,
            persist=True,
            tracker="bytetrack.yaml",
            conf=config["conf_threshold"],
            iou=config["iou_threshold"],
            classes=config["car_classes"],
            device=device,
            verbose=False,
        )
        
        # Extract tracking info
        active_ids = set()
        result = results[0] if results else None


        
        if result and result.boxes and result.boxes.id is not None:
            boxes = result.boxes.xyxy.cpu().numpy()
            track_ids = result.boxes.id.cpu().numpy().astype(int).tolist()

            
            unique_ids.update(track_ids)
            active_ids = set(track_ids)
            
            # Draw each vehicle
            for box, tid in zip(boxes, track_ids):
                x1, y1, x2, y2 = map(int, box)
                color = color_for_id(tid)
                
                # Draw bounding box
                cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        
        # Update stats
        count = len(active_ids)
        active_counts.append(count)
        peak_active = max(peak_active, count)
        
        # Draw HUD
        draw_hud(frame, count, unique_ids, peak_active)
        
        out.write(frame)
    
    # Cleanup 
    video_capture.release()
    out.release()
    
    avg = sum(active_counts) / len(active_counts) if active_counts else 0
    
    print("\n" + "="*52)
    print("  TRACKING COMPLETE")
    print("="*52)
    print(f"Frames processed: {len(active_counts)}")
    print(f"Unique vehicles: {len(unique_ids)}")
    print(f"Peak in one frame: {peak_active}")
    print(f"Avg per frame: {avg:.1f}")
    print(f"Output video: {config['video_out']}")
    print("="*52)

# default config
CONFIG = {
    "video_in": str(RAW_FOOTAGES / "laramie_latest.mp4"),
    "video_out": str(TRACKED_FOOTAGES / "output_cars_bytetrack.mp4"),
    "model_path": str(MODELS_DIR / "yolov10s.pt"),
    "conf_threshold": 0.5,
    "iou_threshold": 0.5,
    "car_classes": [2, 5, 7],
    "max_frames": 5000,
}

# command line arguments
def parse_args():
    parser = argparse.ArgumentParser(description="Video tracking application powered by YOLO + ByteTrack")
    parser.add_argument(
        "--video-in",
        default=CONFIG["video_in"],
        metavar="PATH",
        help=f"Input video (default: {RAW_FOOTAGES.name}/laramie_latest.mp4)",
    )
    parser.add_argument(
        "--video-out",
        default=CONFIG["video_out"],
        metavar="PATH",
        help=f"Output video (default: {TRACKED_FOOTAGES.name}/output_cars_bytetrack.mp4)",
    )
    parser.add_argument(
        "--model",
        dest="model_path",
        default=CONFIG["model_path"],
        metavar="PATH",
        help=f"YOLO weights (default: {MODELS_DIR.name}/yolo26x.pt)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=CONFIG["max_frames"],
        help=f"Max frames to process; 0 = entire video (default: {CONFIG['max_frames']})",
    )
    return parser.parse_args()


# Main
if __name__ == "__main__":
    args = parse_args()
    config = {
        **CONFIG,
        "video_in": str(resolve_project_path(args.video_in, subdir=RAW_FOOTAGES)),
        "video_out": str(resolve_project_path(args.video_out, subdir=TRACKED_FOOTAGES)),
        "model_path": str(resolve_project_path(args.model_path, subdir=MODELS_DIR)),
        "max_frames": args.max_frames or None,
    }
    track_vehicles(config)