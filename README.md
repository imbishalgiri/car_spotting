# Car Spotting

This project watches parking footage, finds cars with YOLO, and tracks them over time. When you’ve marked where each parking spot is on screen, it can also show which spots are empty (green) and which have a car in them (red).

## Run it on the Laramie lot

If you already have the zone file set up, you only need:

```bash
python scripts/detect_cars.py
```

That uses:

- **Input:** `raw_footages/laramie_lot.mp4`
- **Slots:** `zones/laramie_lot.json` (the spots you clicked earlier)
- **Output:** `tracked_footages/laramie_parking.mp4`

You’ll get tracking stats on the right and parking occupancy on the left when slots are loaded.

Don’t want the parking overlay? Just tracking:

```bash
python scripts/detect_cars.py --no-parking
```

## Use a different video

Point at another file in `raw_footages/` and choose where to save the result:

```bash
python scripts/detect_cars.py --video-in laramie_latest.mp4 --video-out tracked_footages/my_run.mp4 --no-parking
```

Process the whole clip (not just the first 5000 frames):

```bash
python scripts/detect_cars.py --max-frames 0
```

Try another model from `models/`:

```bash
python scripts/detect_cars.py --model yolov8s.pt
```

## First time? Mark your parking spots

Before occupancy works, you need to tell the app where each stall is. Run:

```bash
python scripts/pick_zone.py
```

A frame from `laramie_lot.mp4` opens. For **each spot**:

1. Click **four corners** around that stall (follow the angled lines on the ground).
2. The slot saves automatically — do the next one the same way.
3. When every spot is marked, press **ENTER**.

It writes `zones/laramie_lot.json` and a preview image so you can double-check the shapes.

**While clicking:** `Z` undo last corner · `B` remove the last whole slot · `R` clear the slot you’re drawing · `Q` quit

## Where things live

- `raw_footages/` — put your `.mp4` files here  
- `zones/` — slot definitions from `pick_zone.py`  
- `models/` — YOLO weights (`.pt` files)  
- `tracked_footages/` — finished videos land here  

## Options worth knowing

- `--zone-file laramie_lot.json` — use a different slot file (default is the Laramie lot)  
- `--no-parking` — cars only, no green/red slots  
- `--full-ratio 0.9` — treat the lot as “full” when 90% of spots are taken  
