import argparse
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import torch
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
RAW_FOOTAGES = ROOT / "raw_footages"
TRACKED_FOOTAGES = ROOT / "tracked_footages"
MODELS_DIR = ROOT / "models"
ZONES_DIR = ROOT / "zones"

# Import parking zone utilities
import sys
_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from zone_utils import ParkingLot, load_parking_lot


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


def draw_hud(frame: np.ndarray, count: int, unique_ids: set, peak_active: int, 
             occupied: int = None, capacity: int = None, status: str = None):
    """Draw tracking HUD and optionally parking information."""
    h, w = frame.shape[:2]
    
    # Main panel (top right)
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
    
    # Parking panel (top left) - if parking data available
    if occupied is not None and capacity is not None and status is not None:
        panel2_w, panel2_h = 280, 120
        x1, y1 = 60, 60
        
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (x1, y1), (x1+panel2_w, y1+panel2_h), (0,0,0), -1)
        cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)
        
        # Status color
        if status == "FULL":
            status_color = (0, 0, 255)  # Red
        elif status == "NEARLY FULL":
            status_color = (0, 165, 255)  # Orange
        else:
            status_color = (0, 255, 0)  # Green
        
        tx2 = x1 + 15
        cv2.putText(frame, "PARKING OCCUPANCY", (tx2, y1+25), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200,200,200), 1, cv2.LINE_AA)
        cv2.line(frame, (tx2, y1+40), (x1+panel2_w-15, y1+40), (100,100,100), 1)
        
        cv2.putText(frame, f"{occupied}/{capacity}", (tx2, y1+85), 
                    cv2.FONT_HERSHEY_DUPLEX, 1.4, status_color, 2, cv2.LINE_AA)
        cv2.putText(frame, status, (tx2+130, y1+85), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2, cv2.LINE_AA)
        cv2.putText(frame, "SLOTS", (tx2+5, y1+110), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150,150,150), 1, cv2.LINE_AA)


def calculate_parking_occupancy(boxes: np.ndarray, lot: ParkingLot, 
                                 width: int, height: int) -> Tuple[List[bool], int]:
    """
    Calculate which parking slots are occupied based on vehicle centers.
    Returns: (occupancy list, count of occupied slots)
    """
    if lot is None or len(boxes) == 0:
        return [], 0
    
    occupancy = lot.slot_occupancy(boxes, width, height)
    occupied_count = sum(occupancy)
    return occupancy, occupied_count


def get_parking_status(occupied: int, capacity: int, full_ratio: float = 0.9) -> str:
    """Determine parking status based on occupancy."""
    threshold = max(1, int(capacity * full_ratio))
    if occupied >= threshold:
        return "FULL"
    if occupied >= max(1, int(threshold * 0.85)):
        return "NEARLY FULL"
    return "NOT FULL"


# Main tracker with parking occupancy
def track_vehicles(config: dict):
    """Run vehicle detection, tracking, and parking occupancy detection."""
    
    # Setup
    model = YOLO(config["model_path"])
    device = get_device()
    
    # Load parking lot zones if provided
    parking_lot = None
    if config.get("zone_file"):
        try:
            parking_lot = load_parking_lot(config["zone_file"])
            print(f"Loaded {parking_lot.num_slots} parking slots from {config['zone_file']}")
        except Exception as e:
            print(f"Warning: Could not load parking zones: {e}")
    
    # State
    unique_ids = set()
    active_counts = []
    peak_active = 0
    parking_occupancy_history = []
    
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
    
    print(f"Processing {frames_to_process} frames...")
    if parking_lot:
        print(f"Parking capacity: {parking_lot.num_slots} slots")
        print(f"Full threshold: {config['full_ratio']:.0%}")
    print()
    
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
        boxes = np.empty((0, 4))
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
                
                # Draw center point (for debugging)
                if config.get("show_centers", False):
                    cx, cy = int((x1 + x2) / 2), int((y1 + y2) / 2)
                    cv2.circle(frame, (cx, cy), 3, (0, 255, 255), -1)
        
        # Calculate parking occupancy if zones are available
        occupancy = []
        occupied_count = 0
        status = None
        
        if parking_lot is not None and len(boxes) > 0:
            occupancy, occupied_count = calculate_parking_occupancy(
                boxes, parking_lot, width, height
            )
            status = get_parking_status(occupied_count, parking_lot.num_slots, config["full_ratio"])
            parking_occupancy_history.append(occupied_count)
            
            # Draw parking slots with occupancy colors
            if config.get("draw_parking", True):
                for slot, is_occupied in zip(parking_lot.slots, occupancy):
                    if is_occupied:
                        color = (0, 0, 255)  # Red for occupied
                    else:
                        color = (0, 255, 0)  # Green for empty
                    slot.draw(frame, color, fill_alpha=0.3, label=str(slot.slot_id))
        
        # Update tracking stats
        count = len(active_ids)
        active_counts.append(count)
        peak_active = max(peak_active, count)
        
        # Draw HUD (with parking info if available)
        if parking_lot:
            draw_hud(frame, count, unique_ids, peak_active, 
                    occupied_count, parking_lot.num_slots, status)
        else:
            draw_hud(frame, count, unique_ids, peak_active)
        
        out.write(frame)
    
    # Cleanup 
    video_capture.release()
    out.release()
    
    # Calculate statistics
    avg_active = sum(active_counts) / len(active_counts) if active_counts else 0
    
    print("\n" + "="*52)
    print("  TRACKING & PARKING ANALYSIS COMPLETE")
    print("="*52)
    print(f"Frames processed: {len(active_counts)}")
    print(f"Unique vehicles tracked: {len(unique_ids)}")
    print(f"Peak vehicles in one frame: {peak_active}")
    print(f"Avg vehicles per frame: {avg_active:.1f}")
    
    if parking_lot and parking_occupancy_history:
        median_occupied = int(np.median(parking_occupancy_history))
        peak_occupied = max(parking_occupancy_history)
        final_status = get_parking_status(median_occupied, parking_lot.num_slots, config["full_ratio"])
        spots_left = max(0, parking_lot.num_slots - median_occupied)
        
        print("\n" + "-"*52)
        print("  PARKING STATISTICS")
        print("-"*52)
        print(f"Total slots: {parking_lot.num_slots}")
        print(f"Median occupancy: {median_occupied}/{parking_lot.num_slots}")
        print(f"Peak occupancy: {peak_occupied}/{parking_lot.num_slots}")
        print(f"Estimated empty spots: {spots_left}")
        print(f"Typical status: {final_status}")
    
    print(f"\nOutput video: {config['video_out']}")
    print("="*52)


# default config
DEFAULT_ZONE_FILE = "laramie_lot.json"

CONFIG = {
    "video_in": str(RAW_FOOTAGES / "laramie_lot.mp4"),
    "video_out": str(TRACKED_FOOTAGES / "laramie_parking.mp4"),
    "model_path": str(MODELS_DIR / "yolov10s.pt"),
    "conf_threshold": 0.5,
    "iou_threshold": 0.5,
    "car_classes": [2, 5, 7],
    "max_frames": 5000,
    "zone_file": str(ZONES_DIR / DEFAULT_ZONE_FILE),
    "full_ratio": 0.9,
    "draw_parking": True,
    "show_centers": False,
}


# command line arguments
def parse_args():
    parser = argparse.ArgumentParser(
        description="Video tracking + parking occupancy detection powered by YOLO + ByteTrack"
    )
    parser.add_argument(
        "--video-in",
        default=CONFIG["video_in"],
        metavar="PATH",
        help=f"Input video (default: {RAW_FOOTAGES.name}/laramie_lot.mp4)",
    )
    parser.add_argument(
        "--video-out",
        default=CONFIG["video_out"],
        metavar="PATH",
        help=f"Output video (default: {TRACKED_FOOTAGES.name}/laramie_parking.mp4)",
    )
    parser.add_argument(
        "--model",
        dest="model_path",
        default=CONFIG["model_path"],
        metavar="PATH",
        help=f"YOLO weights (default: {MODELS_DIR.name}/yolov10s.pt)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=CONFIG["max_frames"],
        help=f"Max frames to process; 0 = entire video (default: {CONFIG['max_frames']})",
    )
    parser.add_argument(
        "--zone-file",
        default=DEFAULT_ZONE_FILE,
        metavar="PATH",
        help=f"Parking slots JSON from pick_zone.py (default: {ZONES_DIR.name}/{DEFAULT_ZONE_FILE})",
    )
    parser.add_argument(
        "--no-parking",
        action="store_true",
        help="Disable parking overlay (ignore zone file)",
    )
    parser.add_argument(
        "--full-ratio",
        type=float,
        default=CONFIG["full_ratio"],
        help="Fraction of capacity that counts as FULL (default: 0.9)",
    )
    parser.add_argument(
        "--no-draw-parking",
        action="store_true",
        help="Don't draw parking slots overlay",
    )
    parser.add_argument(
        "--show-centers",
        action="store_true",
        help="Show vehicle center points (debugging)",
    )
    return parser.parse_args()


# Main
if __name__ == "__main__":
    args = parse_args()
    
    zone_file = None
    if not args.no_parking:
        zone_file = str(resolve_project_path(args.zone_file, subdir=ZONES_DIR))
        if not Path(zone_file).exists():
            print(f"Warning: Zone file not found: {zone_file}")
            print("Parking occupancy detection will be disabled.")
            zone_file = None
    
    config = {
        **CONFIG,
        "video_in": str(resolve_project_path(args.video_in, subdir=RAW_FOOTAGES)),
        "video_out": str(resolve_project_path(args.video_out, subdir=TRACKED_FOOTAGES)),
        "model_path": str(resolve_project_path(args.model_path, subdir=MODELS_DIR)),
        "max_frames": args.max_frames or None,
        "zone_file": zone_file,
        "full_ratio": args.full_ratio,
        "draw_parking": not args.no_draw_parking,
        "show_centers": args.show_centers,
    }
    
    track_vehicles(config)