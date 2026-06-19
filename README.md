# Emarabot SPS — Sports Performance System

Computer vision pipeline for analysing athlete performance across three tests: sprint, vertical jump, and shuttle run. Built on YOLOv8 pose estimation with ByteTrack multi-person tracking.

---

## Requirements

```bash
pip install ultralytics opencv-python numpy matplotlib
```

You will also need a YOLOv8 pose model weight file. Download from [Ultralytics](https://github.com/ultralytics/ultralytics):

```bash
yolo export model=yolov8m-pose.pt  # or yolov8n-pose.pt for faster inference
```

---

## Scripts

### 1. Sprint Analysis — `sprint_analysis.py`

Tracks the athlete's hip position across the sprint, detects the blue cone automatically via HSV colour segmentation, and computes sprint time, top speed, and acceleration profile.

**Usage:**
```bash
python sprint_analysis.py --input "data/Sprint.mp4" --output sprint_output --distance 10
```

**Outputs:**
| File | Description |
|------|-------------|
| `Sprint_annotated.mp4` | Annotated video with skeleton overlay and live HUD |
| `Sprint_report.png` | Speed and acceleration profile chart |
| `Sprint_report.json` | Sprint time, top speed, peak acceleration, coaching tips |

**Flags:**
| Flag | Default | Description |
|------|---------|-------------|
| `--input` | — | Path to sprint video |
| `--output` | `sprint_output` | Output folder |
| `--distance` | `10` | Real-world distance from start to cone in metres |
| `--model` | `yolov8m-pose.pt` | YOLOv8 pose model |
| `--conf` | `0.3` | Detection confidence threshold |

---

### 2. Vertical Jump Analysis — `jump_analysis.py`

Measures jump height using the flight-time method (no camera calibration required). Also detects landing imbalance from knee angle and ankle height asymmetry.

**Formula:** `h = g × T² / 8` where T = airborne time in seconds

**Usage:**
```bash
python jump_analysis.py --input "data/Vertical Jump.mov" --output jump_output
```

**Outputs:**
| File | Description |
|------|-------------|
| `Vertical Jump_annotated.mp4` | Annotated video with skeleton, phase labels, and HUD |
| `Vertical Jump_report.png` | Ankle trajectory and phase chart |
| `Vertical Jump_report.json` | Jump height, flight time, imbalance metrics, coaching tips |

**Flags:**
| Flag | Default | Description |
|------|---------|-------------|
| `--input` | — | Path to jump video |
| `--output` | `jump_output` | Output folder |
| `--model` | `yolov8m-pose.pt` | YOLOv8 pose model |
| `--conf` | `0.3` | Detection confidence threshold |

---

### 3. Shuttle Run Analysis — `shuttle_analysis.py`

Processes a pair of shuttle clips (one starting right, one starting left), detects change-of-direction events, and computes per-leg times, peak speeds, turn dwell times, and re-acceleration rates. Outputs a combined report for both clips.

**Usage:**
```bash
python shuttle_analysis.py \
    --right "data/Shuttle Right.mov" \
    --left  "data/Shuttle Left.mov"  \
    --output shuttle_output          \
    --distance 10
```

**Outputs:**
| File | Description |
|------|-------------|
| `Shuttle_Right_annotated.mp4` | Annotated video — right clip |
| `Shuttle_Left_annotated.mp4` | Annotated video — left clip |
| `shuttle_combined_report.png` | Speed profiles, leg time comparison, turn quality chart |
| `shuttle_combined_report.json` | Full metrics for both clips and coaching tips |

**Flags:**
| Flag | Default | Description |
|------|---------|-------------|
| `--right` | — | Clip where athlete first moves right |
| `--left` | — | Clip where athlete first moves left |
| `--output` | `shuttle_output` | Output folder |
| `--distance` | `10` | Total shuttle width in metres (cone to cone) |
| `--model` | `yolov8m-pose.pt` | YOLOv8 pose model |
| `--conf` | `0.3` | Detection confidence threshold |

---

## Metrics

### Sprint
| Metric | Method |
|--------|--------|
| Sprint time | Frames from first movement to cone crossing |
| Top speed | Peak smoothed hip velocity (m/s) |
| Peak acceleration | Peak of central-difference acceleration profile (m/s²) |

### Vertical Jump
| Metric | Method |
|--------|--------|
| Jump height | Flight-time formula: `h = g × T² / 8` |
| Flight time | Frames between takeoff and landing at ground level |
| Knee asymmetry | Angle difference between left and right knee at landing |
| Ankle asymmetry | Height difference between left and right ankle at landing |

### Shuttle
| Metric | Method |
|--------|--------|
| Leg time | Time between consecutive turning points |
| Peak speed | Maximum smoothed hip velocity per leg (m/s) |
| Turn dwell time | Frames below 40% of incoming speed at each turn |
| Re-acceleration | Speed gain rate out of each turn (m/s²) |

---

## Pipeline Notes

- All scripts run two passes: Pass 1 collects pose data and kinematics; Pass 2 renders the annotated video.
- 4K input videos are downscaled to half resolution for output to avoid frame drops.
- Athlete tracking uses ByteTrack. If multiple people are present, the highest-confidence detection is locked as the target.
- Calibration for sprint uses the known distance from start position to cone. Shuttle uses the full traversal range as the calibration distance.
