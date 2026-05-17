# Car Spotting

Detect and track vehicles in traffic footage using **Ultralytics YOLO** and **ByteTrack**. It processes your input video to track cars, buses, and trucks, saving an annotated version with live on-screen stats like active count, unique vehicles, and peak traffic.

## How to Run

From the project root, simply run:

```bash
python scripts/detect_cars.py
```

### Useful shortcuts

```bash
# Track a specific video
python scripts/detect_cars.py --video-in input_video.mp4 --video-out output_video.mp4

# Run a different model through the whole clip
python scripts/detect_cars.py --model yolov8s.pt --max-frames 0
```

:::tip[File Locations]
Input videos go in `raw_footages/`, results land in `tracked_footages/`, and models live in `models/`.
:::