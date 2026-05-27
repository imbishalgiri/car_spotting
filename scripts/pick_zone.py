"""Click 4 corners per parking slot; repeat for each stall, then save all slots."""

import argparse
import json
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np

_SCRIPT_DIR = Path(__file__).resolve().parent
if str(_SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPT_DIR))

from zone_utils import ParkingLot, ParkingZone, normalize_points_pixels

ROOT = Path(__file__).resolve().parent.parent
RAW_FOOTAGES = ROOT / "raw_footages"
ZONES_DIR = ROOT / "zones"

WINDOW = "Pick parking slots"
MAX_DISPLAY_WIDTH = 1280
CORNERS_PER_SLOT = 4


def resolve_project_path(path: str, *, subdir: Path) -> Path:
    p = Path(path)
    if p.is_absolute():
        return p
    if len(p.parts) > 1:
        return ROOT / p
    return subdir / p


def read_frame(video_path: str, frame_index: int):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise FileNotFoundError(f"Can't open video: {video_path}")

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if total > 0:
        frame_index = max(0, min(frame_index, total - 1))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    ret, frame = cap.read()
    cap.release()

    if not ret or frame is None:
        raise RuntimeError(f"Could not read frame {frame_index} from {video_path}")
    return frame, width, height, frame_index


class MultiSlotPicker:
    """Each slot = N clicks; after the last corner, that slot is saved and the next starts."""

    def __init__(self, frame, corners_per_slot: int = CORNERS_PER_SLOT):
        self.corners_per_slot = corners_per_slot
        h, w = frame.shape[:2]
        self.display, self.scale = self._fit_for_display(frame, w)
        self.completed: List[ParkingZone] = []
        self.current_disp: List[Tuple[int, int]] = []

    def _fit_for_display(self, frame, width: int):
        if width <= MAX_DISPLAY_WIDTH:
            return frame.copy(), 1.0
        scale = MAX_DISPLAY_WIDTH / width
        h, w = frame.shape[:2]
        return cv2.resize(frame, (int(w * scale), int(h * scale))), scale

    def _disp_to_frame(self, x: int, y: int) -> Tuple[int, int]:
        if self.scale == 1.0:
            return x, y
        return int(x / self.scale), int(y / self.scale)

    def _save_slot(self, width: int, height: int) -> None:
        points_px = [self._disp_to_frame(x, y) for x, y in self.current_disp]
        points_norm = normalize_points_pixels(points_px, width, height)
        slot_id = len(self.completed) + 1
        self.completed.append(ParkingZone(points_norm, slot_id=slot_id))
        self.current_disp.clear()
        print(f"  Slot {slot_id} saved ({len(points_norm)} corners).")

    def on_mouse(self, event, x, y, _flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        if len(self.current_disp) >= self.corners_per_slot:
            return
        self.current_disp.append((x, y))
        if len(self.current_disp) == self.corners_per_slot:
            self._save_slot(param["width"], param["height"])

    def _draw_polygon(self, canvas, points_disp, color, closed: bool, label: Optional[str] = None):
        for pt in points_disp:
            cv2.circle(canvas, pt, 5, color, -1)
        if len(points_disp) >= 2:
            pts = np.array(points_disp, dtype=np.int32)
            cv2.polylines(canvas, [pts], closed, color, 2, cv2.LINE_AA)
        if label and points_disp:
            cx = sum(p[0] for p in points_disp) // len(points_disp)
            cy = sum(p[1] for p in points_disp) // len(points_disp)
            cv2.putText(
                canvas, label, (cx - 10, cy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA,
            )

    def _draw_completed(self, canvas, width: int, height: int):
        for slot in self.completed:
            pts = []
            for x, y in slot.points_norm:
                px, py = int(x * width), int(y * height)
                if self.scale != 1.0:
                    px, py = int(px * self.scale), int(py * self.scale)
                pts.append((px, py))
            self._draw_polygon(canvas, pts, (255, 200, 0), True, label=str(slot.slot_id))

    def draw(self, width: int, height: int):
        canvas = self.display.copy()
        self._draw_completed(canvas, width, height)

        n = len(self.current_disp)
        if n > 0:
            self._draw_polygon(canvas, self.current_disp, (0, 255, 0), n >= 3)

        cv2.putText(
            canvas,
            f"Slot {len(self.completed) + 1}: corner {min(n + 1, self.corners_per_slot)}/{self.corners_per_slot}",
            (10, 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            f"Done: {len(self.completed)} slots  |  ENTER=finish  B=undo slot  Z=corner  Q=quit",
            (10, 56),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (200, 255, 200),
            1,
            cv2.LINE_AA,
        )
        return canvas


def pick_slots(
    video_path: str, frame_index: int, zone_out: Optional[Path], corners_per_slot: int
) -> None:
    frame, width, height, frame_index = read_frame(video_path, frame_index)

    print("One parking slot at a time — 4 corners each (follow the angled lines).")
    print("After 4 clicks, that slot is saved automatically; then click the next slot.")
    print("ENTER = done marking slots   B = remove last slot   Z = undo corner   Q = quit\n")

    picker = MultiSlotPicker(frame, corners_per_slot=corners_per_slot)
    mouse_ctx = {"width": width, "height": height}

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW, picker.on_mouse, mouse_ctx)

    try:
        while True:
            cv2.imshow(WINDOW, picker.draw(width, height))
            key = cv2.waitKey(20) & 0xFF

            if key in (13, 10):
                if len(picker.current_disp) >= 3:
                    picker._save_slot(width, height)
                if not picker.completed:
                    print("Mark at least one slot (4 clicks per slot).")
                    continue
                break
            if key in (ord("b"), ord("B")):
                if picker.completed:
                    removed = picker.completed.pop()
                    print(f"  Removed slot {removed.slot_id}.")
                else:
                    print("  No slots to remove.")
            elif key in (ord("z"), ord("Z")):
                if picker.current_disp:
                    picker.current_disp.pop()
            elif key in (ord("r"), ord("R")):
                picker.current_disp.clear()
            elif key in (27, ord("q"), ord("Q"), ord("c"), ord("C")):
                raise SystemExit("Cancelled.")
    finally:
        cv2.destroyAllWindows()

    lot = ParkingLot(picker.completed)
    out_path = zone_out or (ZONES_DIR / f"{Path(video_path).stem}.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            lot.to_json_dict(
                video_in=str(Path(video_path).resolve()),
                frame_index=frame_index,
                frame_size=[width, height],
            ),
            indent=2,
        )
        + "\n"
    )

    preview = frame.copy()
    lot.draw_slots(preview, [False] * lot.num_slots)
    preview_path = out_path.with_suffix(".jpg")
    cv2.imwrite(str(preview_path), preview)

    print("\n" + "=" * 52)
    print("  SLOTS SAVED")
    print("=" * 52)
    print(f"Total slots: {lot.num_slots}")
    print(f"Zone file: {out_path}")
    print(f"Preview image: {preview_path}")
    print(f"\n  python scripts/detect_cars.py --zone-file {out_path.name}")
    print("=" * 52)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Mark each parking slot with 4 corners (repeat per stall)"
    )
    parser.add_argument(
        "--video-in",
        default=str(RAW_FOOTAGES / "laramie_lot.mp4"),
        metavar="PATH",
        help=f"Input video (default: {RAW_FOOTAGES.name}/laramie_lot.mp4)",
    )
    parser.add_argument(
        "--frame",
        type=int,
        default=-1,
        help="Frame index to show (-1 = middle of video, default)",
    )
    parser.add_argument(
        "--corners",
        type=int,
        default=CORNERS_PER_SLOT,
        help=f"Corners per slot (default: {CORNERS_PER_SLOT})",
    )
    parser.add_argument(
        "--zone-out",
        default=None,
        metavar="PATH",
        help=f"Where to write JSON (default: {ZONES_DIR.name}/<video_stem>.json)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    video_path = str(resolve_project_path(args.video_in, subdir=RAW_FOOTAGES))

    frame_index = args.frame
    if frame_index < 0:
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        frame_index = total // 2 if total > 0 else 0

    zone_out = None
    if args.zone_out:
        zone_out = resolve_project_path(args.zone_out, subdir=ZONES_DIR)

    pick_slots(
        video_path,
        frame_index,
        zone_out,
        corners_per_slot=max(3, args.corners),
    )
