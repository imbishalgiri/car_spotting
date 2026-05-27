"""Parking slots: each slot is a polygon (typically 4 corners)."""

import json
from pathlib import Path
from typing import List, Optional, Tuple, Union

import cv2
import numpy as np

Point = Tuple[float, float]


class ParkingZone:
    def __init__(self, points_norm: List[Point], slot_id: Optional[int] = None):
        if len(points_norm) < 3:
            raise ValueError("Zone needs at least 3 points")
        self.points_norm = [(_clamp01(x), _clamp01(y)) for x, y in points_norm]
        self.slot_id = slot_id

    @classmethod
    def from_slot_dict(cls, data: dict) -> "ParkingZone":
        pts = [tuple(p) for p in data["points_norm"]]
        return cls(pts, slot_id=data.get("id"))

    def to_dict(self) -> dict:
        return {
            "id": self.slot_id,
            "points_norm": [list(p) for p in self.points_norm],
        }

    def to_pixels(self, width: int, height: int) -> np.ndarray:
        return np.array(
            [[int(x * width), int(y * height)] for x, y in self.points_norm],
            dtype=np.int32,
        )

    def centroid_px(self, width: int, height: int) -> Tuple[int, int]:
        pts = self.to_pixels(width, height)
        m = cv2.moments(pts)
        if m["m00"] == 0:
            x, y, _, _ = cv2.boundingRect(pts)
            return x, y
        return int(m["m10"] / m["m00"]), int(m["m01"] / m["m00"])

    def contains_box_center(self, box: np.ndarray, width: int, height: int) -> bool:
        pts = self.to_pixels(width, height)
        cx = float((box[0] + box[2]) / 2)
        cy = float((box[1] + box[3]) / 2)
        return cv2.pointPolygonTest(pts, (cx, cy), False) >= 0

    def draw(
        self,
        frame: np.ndarray,
        color: Tuple[int, int, int],
        *,
        fill_alpha: float = 0.35,
        label: Optional[str] = None,
    ):
        h, w = frame.shape[:2]
        pts = self.to_pixels(w, h)
        overlay = frame.copy()
        cv2.fillPoly(overlay, [pts], color)
        cv2.addWeighted(overlay, fill_alpha, frame, 1 - fill_alpha, 0, frame)
        cv2.polylines(frame, [pts], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
        if label:
            cx, cy = self.centroid_px(w, h)
            cv2.putText(
                frame,
                label,
                (cx - 12, cy + 6),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2,
                cv2.LINE_AA,
            )


class ParkingLot:
    def __init__(self, slots: List[ParkingZone]):
        if not slots:
            raise ValueError("Parking lot needs at least one slot")
        self._slots = slots
        for i, slot in enumerate(self._slots, start=1):
            if slot.slot_id is None:
                slot.slot_id = i

    @property
    def num_slots(self) -> int:
        return len(self._slots)

    @property
    def slots(self) -> List[ParkingZone]:
        return self._slots

    @classmethod
    def from_json(cls, data: dict) -> "ParkingLot":
        if data.get("zone_type") != "slots" or "slots" not in data:
            raise ValueError("Zone file must have zone_type 'slots' and a 'slots' array")
        return cls([ParkingZone.from_slot_dict(s) for s in data["slots"]])

    def to_json_dict(
        self,
        *,
        video_in: str = "",
        frame_index: int = 0,
        frame_size: Optional[List[int]] = None,
    ) -> dict:
        payload = {
            "zone_type": "slots",
            "slot_count": self.num_slots,
            "slots": [s.to_dict() for s in self.slots],
            "frame_index": frame_index,
        }
        if video_in:
            payload["video_in"] = video_in
        if frame_size:
            payload["frame_size"] = frame_size
        return payload

    def slot_occupancy(self, boxes: np.ndarray, width: int, height: int) -> List[bool]:
        if boxes is None or len(boxes) == 0:
            return [False] * self.num_slots
        occupied = []
        for slot in self.slots:
            occupied.append(
                any(slot.contains_box_center(box, width, height) for box in boxes)
            )
        return occupied

    def draw_slots(
        self,
        frame: np.ndarray,
        occupancy: List[bool],
        *,
        empty_color: Tuple[int, int, int] = (0, 255, 0),
        filled_color: Tuple[int, int, int] = (0, 0, 255),
    ):
        for slot, occ in zip(self.slots, occupancy):
            color = filled_color if occ else empty_color
            slot.draw(frame, color, fill_alpha=0.4, label=str(slot.slot_id))


def _clamp01(v: float) -> float:
    return max(0.0, min(1.0, v))


def load_parking_lot(path: Union[str, Path]) -> ParkingLot:
    zone_path = Path(path)
    if not zone_path.is_file():
        hint = _zone_files_hint(zone_path.parent)
        raise FileNotFoundError(
            f"Zone file not found: {zone_path}\n"
            f"Create it with: python scripts/pick_zone.py --video-in <your_video.mp4>\n"
            f"{hint}"
        )
    return ParkingLot.from_json(json.loads(zone_path.read_text()))


def _zone_files_hint(zones_dir: Path) -> str:
    if not zones_dir.is_dir():
        return f"Directory {zones_dir} does not exist yet."
    files = sorted(zones_dir.glob("*.json"))
    if not files:
        return f"No .json files in {zones_dir}/ yet."
    return f"Available in {zones_dir.name}/: {', '.join(f.name for f in files)}"


def normalize_points_pixels(
    points_px: List[Tuple[int, int]], width: int, height: int
) -> List[Point]:
    return [(x / width, y / height) for x, y in points_px]
