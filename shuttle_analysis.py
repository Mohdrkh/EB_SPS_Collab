"""
Emarabot SPS -- Shuttle Analysis
shuttle_analysis.py

Processes a pair of shuttle clips (first-go-right and first-go-left), extracts
per-leg times, peak speeds, and change-of-direction quality, then outputs:
  - One annotated video per clip (half-resolution to avoid lag)
  - One combined PNG report (speed profiles + comparison bars + coaching tips)
  - One combined JSON report

Usage:
    python shuttle_analysis.py \
        --right  "260617_Data/Shuttle Right.mov" \
        --left   "260617_Data/Shuttle Left.mov"  \
        --output shuttle_output                  \
        --distance 10

Args:
    --right    : path to the clip where athlete first moves RIGHT
    --left     : path to the clip where athlete first moves LEFT
    --output   : output folder
    --distance : total shuttle width in metres, left cone to right cone (default 10)
    --model    : YOLOv8 pose model (default yolov8m-pose.pt)
    --conf     : detection confidence (default 0.3)
"""

import cv2, json, math, argparse
import numpy as np
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec
    HAS_MPL = True
except ImportError:
    HAS_MPL = False

# ── Skeleton / keypoint indices ───────────────────────────────────────────────
YOLO_SKELETON = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]
L_HIP, R_HIP = 11, 12

# ── Visual constants ──────────────────────────────────────────────────────────
FONT        = cv2.FONT_HERSHEY_DUPLEX
JOINT_COLOR = (0, 200, 255)
BONE_COLOR  = (200, 200, 200)
SPEED_COLOR = (107, 203, 119)
GOLD        = (255, 215, 0)
RED_PHASE   = (80, 80, 255)

# ── Blue cone HSV range ───────────────────────────────────────────────────────
BLUE_LO = np.array([95,  70,  70])
BLUE_HI = np.array([135, 255, 255])

# ── Phase colours ─────────────────────────────────────────────────────────────
LEG_COLORS = [
    (119, 203, 107),   # leg 1 green
    (107, 107, 255),   # leg 2 blue
    (255, 140,  60),   # leg 3 orange
    (200,  80, 200),   # leg 4 purple
]

# ── Tracker config ────────────────────────────────────────────────────────────
def ensure_tracker_cfg():
    cfg = """tracker_type: bytetrack
track_high_thresh: 0.25
track_low_thresh: 0.05
new_track_thresh: 0.25
track_buffer: 90
match_thresh: 0.8
fuse_score: True
"""
    p = Path(__file__).parent.parent / "bytetrack_custom.yaml"
    p.write_text(cfg)
    return str(p)


# ── Geometry helpers ──────────────────────────────────────────────────────────
def smooth(vals, w=5):
    out = []
    for i, v in enumerate(vals):
        if v is None:
            out.append(None)
            continue
        lo = max(0, i - w // 2)
        hi = min(len(vals), i + w // 2 + 1)
        nb = [vals[j] for j in range(lo, hi) if vals[j] is not None]
        out.append(sum(nb) / len(nb) if nb else None)
    return out

def central_diff(vals, w=5):
    sm = smooth(vals, w)
    d  = [None] * len(sm)
    for i in range(1, len(sm) - 1):
        if sm[i-1] is not None and sm[i+1] is not None:
            d[i] = (sm[i+1] - sm[i-1]) / 2.0
    return smooth(d, w)

def get_hip_x(kpts, conf=0.35):
    pts = []
    for idx in [L_HIP, R_HIP]:
        if kpts[idx][2] > conf:
            pts.append(float(kpts[idx][0]))
    return sum(pts) / len(pts) if pts else None


# ── Turn detection ────────────────────────────────────────────────────────────
def find_start_frame(positions, fps):
    sm    = smooth(positions, w=7)
    valid = [p for p in sm if p is not None]
    if not valid:
        return 0
    rng   = max(valid) - min(valid)
    thr   = rng * 0.04
    p0    = next((p for p in sm if p is not None), None)
    for i, p in enumerate(sm):
        if p is not None and p0 is not None and abs(p - p0) > thr:
            return max(0, i - 2)
    return 0

def find_turning_points(positions, fps, min_gap_s=0.4):
    """
    Finds frames where the athlete reverses direction.
    Uses a heavily smoothed velocity signal and looks for sustained sign changes.
    Returns a list of frame indices.
    """
    # Smooth positions very aggressively to kill tracking jitter
    sm = smooth(positions, w=15)
    sm = smooth(sm, w=9)

    # Raw velocity from smoothed positions
    raw_vel = [None] * len(sm)
    for i in range(1, len(sm) - 1):
        if sm[i-1] is not None and sm[i+1] is not None:
            raw_vel[i] = sm[i+1] - sm[i-1]
    vel = smooth(raw_vel, w=11)

    min_gap = int(min_gap_s * fps)
    turns   = []
    last_t  = -min_gap
    prev_sign = None

    for i, v in enumerate(vel):
        if v is None or abs(v) < 1.5:   # dead zone: ignore near-zero velocity
            continue
        sign = 1 if v > 0 else -1
        if prev_sign is not None and sign != prev_sign and (i - last_t) >= min_gap:
            # Refine: find the actual extremum in a local window
            half_w = int(0.25 * fps)
            lo = max(0, i - half_w)
            hi = min(len(sm), i + half_w + 1)
            sub = [(j, sm[j]) for j in range(lo, hi) if sm[j] is not None]
            if sub:
                if prev_sign > 0:   # was going right -> local maximum
                    best_j = max(sub, key=lambda x: x[1])[0]
                else:               # was going left  -> local minimum
                    best_j = min(sub, key=lambda x: x[1])[0]
                turns.append(best_j)
                last_t = best_j
        prev_sign = sign

    return turns


# ── Leg / turn metrics ────────────────────────────────────────────────────────
def compute_leg_metrics(positions, vel_ms, leg_start, leg_end, fps, mpp):
    """Returns dict of metrics for one leg (start→turn or turn→finish)."""
    pos_slice = [positions[i] for i in range(leg_start, leg_end + 1)
                 if i < len(positions) and positions[i] is not None]
    vel_slice = [vel_ms[i]    for i in range(leg_start, leg_end + 1)
                 if i < len(vel_ms)]

    direction = "right" if (pos_slice and pos_slice[-1] > pos_slice[0]) else "left"
    time_s    = (leg_end - leg_start) / fps
    dist_px   = abs(pos_slice[-1] - pos_slice[0]) if len(pos_slice) >= 2 else 0
    dist_m    = dist_px * mpp if mpp else None
    peak_ms   = max((v for v in vel_slice if v and v > 0), default=0.0)
    avg_ms    = (dist_m / time_s) if (dist_m and time_s > 0) else None

    return {
        "start_frame":   leg_start,
        "end_frame":     leg_end,
        "direction":     direction,
        "time_s":        round(time_s, 3),
        "distance_m":    round(dist_m, 2) if dist_m else None,
        "peak_speed_ms": round(peak_ms, 2),
        "avg_speed_ms":  round(avg_ms, 2) if avg_ms else None,
    }

def compute_turn_metrics(vel_ms, turn_frame, fps, window_s=0.4):
    """
    Returns deceleration rate, acceleration rate, and turn dwell time
    for the turn centred at turn_frame.
    """
    w = int(window_s * fps)
    half = w // 2

    pre  = [vel_ms[i] for i in range(max(0, turn_frame - w), turn_frame)
            if i < len(vel_ms) and vel_ms[i] is not None]
    dip  = [vel_ms[i] for i in range(max(0, turn_frame - half), min(len(vel_ms), turn_frame + half))
            if vel_ms[i] is not None]
    post = [vel_ms[i] for i in range(turn_frame, min(len(vel_ms), turn_frame + w))
            if vel_ms[i] is not None]

    incoming = sum(pre[-half:])  / len(pre[-half:])  if pre  else None
    outgoing = sum(post[:half])  / len(post[:half])  if post else None
    min_spd  = min(dip) if dip else None

    decel = round((incoming - min_spd) / (window_s / 2) , 2) \
            if (incoming is not None and min_spd is not None) else None
    accel = round((outgoing - min_spd) / (window_s / 2), 2) \
            if (outgoing is not None and min_spd is not None) else None

    # Turn dwell = frames where speed < 40% of incoming
    thr   = (incoming * 0.4) if incoming else 0
    dwell = sum(1 for i in range(max(0, turn_frame - half), min(len(vel_ms), turn_frame + half))
                if i < len(vel_ms) and vel_ms[i] is not None and vel_ms[i] < thr)
    dwell_s = round(dwell / fps, 3)

    return {
        "frame":             turn_frame,
        "time_s":            round(turn_frame / fps, 3),
        "incoming_speed_ms": round(incoming, 2) if incoming else None,
        "outgoing_speed_ms": round(outgoing, 2) if outgoing else None,
        "min_speed_ms":      round(min_spd, 2) if min_spd else None,
        "decel_ms2":         decel,
        "accel_ms2":         accel,
        "dwell_s":           dwell_s,
    }


# ── Coaching feedback ─────────────────────────────────────────────────────────
def shuttle_feedback(right_res, left_res):
    tips = []

    # Direction speed bias
    r_speeds, l_speeds = [], []
    for res in [right_res, left_res]:
        for leg in res.get("legs", []):
            if leg["direction"] == "right":
                r_speeds.append(leg["peak_speed_ms"])
            else:
                l_speeds.append(leg["peak_speed_ms"])

    if r_speeds and l_speeds:
        avg_r = sum(r_speeds) / len(r_speeds)
        avg_l = sum(l_speeds) / len(l_speeds)
        diff  = abs(avg_r - avg_l)
        if diff > 0.4:
            faster = "right" if avg_r > avg_l else "left"
            slower = "left"  if avg_r > avg_l else "right"
            tips.append(
                f"Speed asymmetry: {faster.upper()} direction is {diff:.2f} m/s faster on average. "
                f"Add lateral bounds and shuffle drills to strengthen the {slower.upper()} side."
            )
        else:
            tips.append("Good directional balance — speed is similar in both directions.")

    # Turn quality
    all_turns = right_res.get("turns", []) + left_res.get("turns", [])
    if all_turns:
        avg_dwell = sum(t["dwell_s"] for t in all_turns if t["dwell_s"]) / len(all_turns)
        avg_accel = sum(t["accel_ms2"] for t in all_turns if t["accel_ms2"]) / \
                    max(1, sum(1 for t in all_turns if t["accel_ms2"]))
        avg_decel = sum(t["decel_ms2"] for t in all_turns if t["decel_ms2"]) / \
                    max(1, sum(1 for t in all_turns if t["decel_ms2"]))

        if avg_dwell > 0.35:
            tips.append(
                f"Turn dwell time is high ({avg_dwell:.2f}s avg) — work on sharp, low-COG "
                "deceleration: stick-the-cone drills and deceleration hurdles."
            )
        elif avg_dwell < 0.20:
            tips.append(f"Excellent change-of-direction speed ({avg_dwell:.2f}s avg dwell).")
        else:
            tips.append(f"Good turn efficiency ({avg_dwell:.2f}s avg dwell).")

        if avg_accel < 3.0:
            tips.append(
                f"Re-acceleration out of turns is limiting ({avg_accel:.1f} m/s2) — "
                "sled pushes and resisted starts off a cone will help."
            )
        elif avg_accel > 5.0:
            tips.append(f"Strong re-acceleration out of turns ({avg_accel:.1f} m/s2).")

    # Total time comparison
    rt = right_res.get("total_time_s")
    lt = left_res.get("total_time_s")
    rn = right_res.get("n_legs", 0)
    ln = left_res.get("n_legs", 0)
    if rt and lt and rn and ln:
        r_per_leg = rt / rn
        l_per_leg = lt / ln
        diff_pct  = abs(r_per_leg - l_per_leg) / max(r_per_leg, l_per_leg) * 100
        if diff_pct > 8:
            slower_clip = "Right" if r_per_leg > l_per_leg else "Left"
            tips.append(
                f"Shuttle {slower_clip} is {diff_pct:.0f}% slower per leg — "
                "review technique video for that clip to identify mechanical cause."
            )

    return tips


# ── Drawing helpers ───────────────────────────────────────────────────────────
def detect_all_blue_cones(frame, min_area=300, x_limit_pct=1.0):
    """Returns list of (cx, tip_y, base_y) for every blue blob, sorted left to right."""
    H_f, W_f = frame.shape[:2]
    search   = frame[:, :int(W_f * x_limit_pct)]
    hsv      = cv2.cvtColor(search, cv2.COLOR_BGR2HSV)
    mask     = cv2.inRange(hsv, BLUE_LO, BLUE_HI)
    kernel   = np.ones((5, 5), np.uint8)
    mask     = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask     = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cnts, _  = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cones = []
    for c in cnts:
        if cv2.contourArea(c) < min_area:
            continue
        M = cv2.moments(c)
        if M["m00"] == 0:
            continue
        cx     = int(M["m10"] / M["m00"])
        tip_y  = int(c[:, :, 1].min())
        base_y = int(c[:, :, 1].max())
        cones.append((cx, tip_y, base_y))
    return sorted(cones, key=lambda t: t[0])


def draw_cone_gate(frame, cones, color=(255, 200, 50)):
    """Vertical post (tip→base) for each cone, diagonal crossbar between adjacent tips."""
    for cx, tip_y, base_y in cones:
        ov = frame.copy()
        cv2.line(ov, (cx, tip_y), (cx, base_y), color, 8)
        cv2.addWeighted(ov, 0.25, frame, 0.75, 0, frame)
        cv2.line(frame, (cx, tip_y), (cx, base_y), color, 2, cv2.LINE_AA)
        cv2.circle(frame, (cx, tip_y), 6, color,           -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, tip_y), 7, (255, 255, 255),  1, cv2.LINE_AA)
    for i in range(len(cones) - 1):
        cx1, ty1, _ = cones[i]
        cx2, ty2, _ = cones[i + 1]
        ov = frame.copy()
        cv2.line(ov, (cx1, ty1), (cx2, ty2), color, 6)
        cv2.addWeighted(ov, 0.30, frame, 0.70, 0, frame)
        cv2.line(frame, (cx1, ty1), (cx2, ty2), color, 2, cv2.LINE_AA)


def draw_ref_vline(frame, x, H, color, activated=False, label=None, label_top=True):
    """Vertical reference line with soft glow. activated=True when athlete is at/crossing it."""
    ov  = frame.copy()
    gw  = 14 if activated else 7
    alp = 0.50 if activated else 0.22
    cv2.line(ov, (x, 0), (x, H), color, gw)
    cv2.addWeighted(ov, alp, frame, 1 - alp, 0, frame)
    cv2.line(frame, (x, 0), (x, H), color, 2)
    if label:
        ly = 24 if label_top else H - 10
        cv2.putText(frame, label, (x + 5, ly), FONT, 0.50, color, 1, cv2.LINE_AA)
        cv2.putText(frame, label, (x + 5, H - (H - 24 if label_top else 10)),
                    FONT, 0.50, color, 1, cv2.LINE_AA)

def draw_skeleton(frame, kpts, conf=0.35, color=None):
    jc = color or JOINT_COLOR
    for s, e in YOLO_SKELETON:
        if kpts[s][2] > conf and kpts[e][2] > conf:
            cv2.line(frame,
                     (int(kpts[s][0]), int(kpts[s][1])),
                     (int(kpts[e][0]), int(kpts[e][1])),
                     BONE_COLOR, 2, cv2.LINE_AA)
    for x, y, c in kpts:
        if c > conf:
            cv2.circle(frame, (int(x), int(y)), 4, jc, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(x), int(y)), 6, jc,  1, cv2.LINE_AA)

def draw_speed_gauge(frame, speed_ms, max_spd, W, H):
    bar_h = 22
    bar_y = H - bar_h - 5
    bar_w = W - 40
    fill  = int(bar_w * min(speed_ms / max(max_spd, 0.1), 1.0))
    cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + bar_h), (25, 25, 35), -1)
    cv2.rectangle(frame, (20, bar_y), (20 + fill,  bar_y + bar_h), SPEED_COLOR, -1)
    cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + bar_h), (70, 70, 80),  1)
    label = f"{speed_ms:.2f} m/s"
    cv2.putText(frame, label, (24, bar_y + 16), FONT, 0.45, (0,0,0),     2, cv2.LINE_AA)
    cv2.putText(frame, label, (24, bar_y + 16), FONT, 0.45, SPEED_COLOR, 1, cv2.LINE_AA)

def draw_shuttle_hud(frame, label, leg_idx, elapsed_s, speed_ms, mpp, W, H, direction=""):
    panel_w, panel_h = 270, 100
    ov = frame.copy()
    cv2.rectangle(ov, (8, 8), (8 + panel_w, 8 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
    leg_c = LEG_COLORS[leg_idx % len(LEG_COLORS)]
    cv2.rectangle(frame, (8, 8), (8 + panel_w, 8 + panel_h), leg_c, 1)
    cv2.putText(frame, f"EMARABOT  SHUTTLE  {label}", (14, 26),  FONT, 0.38, leg_c, 1)
    cv2.putText(frame, f"Leg {leg_idx + 1}  {direction.upper()}", (14, 46), FONT, 0.42, leg_c, 1)
    cv2.putText(frame, f"Leg time : {elapsed_s:.2f}s",            (14, 66), FONT, 0.40, (200, 200, 200), 1)
    if mpp:
        cv2.putText(frame, f"Speed    : {speed_ms:.2f} m/s",      (14, 86), FONT, 0.40, SPEED_COLOR, 1)

def draw_turn_flash(frame, W, H, dwell_s=None):
    cv2.putText(frame, "TURN", (W // 2 - 60, H // 2 - 20),
                FONT, 1.4, RED_PHASE, 3, cv2.LINE_AA)
    if dwell_s is not None:
        cv2.putText(frame, f"{dwell_s:.2f}s dwell", (W // 2 - 80, H // 2 + 30),
                    FONT, 0.6, (200, 200, 200), 1, cv2.LINE_AA)


# ── Per-clip processing ───────────────────────────────────────────────────────
def process_one_shuttle(input_path, distance_m, conf, model_name, label=""):
    """
    Pass 1: track hip X, detect turns, compute all metrics.
    Returns a result dict (no video rendering here).
    """
    from ultralytics import YOLO
    tracker_cfg = ensure_tracker_cfg()

    cap   = cv2.VideoCapture(input_path)
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = min(cap.get(cv2.CAP_PROP_FPS) or 60.0, 120.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"\n  [{label}] {W}x{H}  {fps:.0f}fps  {total} frames  ({total/fps:.2f}s)")
    model = YOLO(model_name)

    # Downscale for inference
    infer_scale = min(1.0, 1080.0 / max(W, H))

    print(f"  Pass 1: tracking...")
    cap        = cv2.VideoCapture(input_path)
    positions  = []
    kpts_store = {}
    target_id  = None
    last_center = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fn = len(positions)

        if infer_scale < 1.0:
            infer_frame = cv2.resize(frame, (int(W * infer_scale), int(H * infer_scale)))
        else:
            infer_frame = frame

        results = model.track(infer_frame, persist=True, verbose=False,
                              conf=conf, tracker=tracker_cfg)

        pos     = None
        has_ids = (results and results[0].keypoints is not None and
                   results[0].boxes is not None and
                   results[0].boxes.id is not None)

        if has_ids:
            kpts_all = results[0].keypoints.data.cpu().numpy()
            ids      = results[0].boxes.id.cpu().numpy().astype(int)

            if target_id is None:
                best_i    = int(np.argmax([kp[:, 2].mean() for kp in kpts_all]))
                target_id = ids[best_i]

            if target_id not in ids:
                if last_center is not None:
                    dists = []
                    for kp in kpts_all:
                        cx = float(np.nanmean(kp[kp[:, 2] > 0.3, 0])) if any(kp[:, 2] > 0.3) else 9999
                        dists.append(abs(cx - last_center))
                    bi = int(np.argmin(dists))
                    if dists[bi] < 300:
                        target_id = ids[bi]

            for i, kpts in enumerate(kpts_all):
                if ids[i] == target_id:
                    kpts_orig = kpts.copy()
                    if infer_scale < 1.0:
                        kpts_orig[:, 0] /= infer_scale
                        kpts_orig[:, 1] /= infer_scale
                    pos = get_hip_x(kpts_orig)
                    if pos is not None:
                        last_center = pos
                    kpts_store[fn] = kpts_orig
                    break

        positions.append(pos)
        if fn % int(fps) == 0:
            hx_str = f"{pos:.0f}" if pos is not None else "N/A"
            print(f"    {fn}/{total}  id={target_id}  hip_x={hx_str}")

    cap.release()

    # ── Kinematics ────────────────────────────────────────────────────────────
    times_s     = [i / fps for i in range(len(positions))]
    start_frame = find_start_frame(positions, fps)
    turn_frames = find_turning_points(positions, fps)

    # Calibration from position range (max - min = shuttle width)
    valid_pos   = [p for p in positions if p is not None]
    if valid_pos and distance_m:
        px_range = max(valid_pos) - min(valid_pos)
        mpp      = distance_m / px_range if px_range > 1 else None
    else:
        mpp = None

    # Velocity and speed
    vel_pix = central_diff(positions, w=9)
    vel_ms  = []
    for v in vel_pix:
        if v is None:
            vel_ms.append(0.0)
        else:
            vel_ms.append(round(abs(v) * fps * (mpp if mpp else 1.0), 4))

    # Determine first direction
    first_dir = "right"
    start_pos = positions[start_frame] if start_frame < len(positions) else None
    if start_pos and turn_frames:
        t1_pos = positions[turn_frames[0]] if turn_frames[0] < len(positions) else None
        if t1_pos is not None and t1_pos < start_pos:
            first_dir = "left"

    # Build leg list: start_frame → turn1 → turn2 → ... → last valid frame
    boundaries = [start_frame] + turn_frames
    last_frame  = len(positions) - 1
    # find last frame with data
    for i in range(last_frame, start_frame - 1, -1):
        if i < len(positions) and positions[i] is not None:
            last_frame = i
            break
    boundaries.append(last_frame)

    legs = []
    for i in range(len(boundaries) - 1):
        f0, f1 = boundaries[i], boundaries[i + 1]
        if f1 - f0 < int(fps * 0.3):   # skip tiny segments
            continue
        legs.append(compute_leg_metrics(positions, vel_ms, f0, f1, fps, mpp))

    turns_info = [compute_turn_metrics(vel_ms, tf, fps) for tf in turn_frames]

    total_time = round(times_s[last_frame] - times_s[start_frame], 3) \
                 if start_frame < len(times_s) and last_frame < len(times_s) else None
    top_speed  = max(vel_ms) if vel_ms else 0.0

    print(f"  Start frame  : {start_frame}  ({times_s[start_frame]:.2f}s)")
    print(f"  Turn frames  : {turn_frames}")
    print(f"  Legs         : {len(legs)}")
    print(f"  Total time   : {total_time:.2f}s" if total_time else "  Total time   : N/A")
    print(f"  Top speed    : {top_speed:.2f} {'m/s' if mpp else 'px/s'}")

    # Detect blue cone geometry from an early frame (before athlete reaches them)
    all_cones = []
    _cap_tmp = cv2.VideoCapture(input_path)
    for _ in range(min(5, total)):
        _ret_tmp, _frame_tmp = _cap_tmp.read()
        if not _ret_tmp:
            break
    if _ret_tmp:
        all_cones = detect_all_blue_cones(_frame_tmp, x_limit_pct=1.0)
    _cap_tmp.release()
    print(f"  Blue cones   : {len(all_cones)} detected  {all_cones}")

    return {
        "label":         label,
        "clip":          Path(input_path).stem,
        "fps":           fps,
        "total_frames":  len(positions),
        "first_direction": first_dir,
        "start_frame":   start_frame,
        "turn_frames":   turn_frames,
        "total_time_s":  total_time,
        "n_legs":        len(legs),
        "top_speed_ms":  round(top_speed, 2) if mpp else None,
        "legs":          legs,
        "turns":         turns_info,
        "mpp":           mpp,
        "all_cones":     all_cones,
        "positions":     positions,
        "vel_ms":        vel_ms,
        "times_s":       times_s,
        "kpts_store":    kpts_store,
        "W": W, "H": H,
    }


# ── Annotated video renderer ──────────────────────────────────────────────────
def render_shuttle_video(input_path, result, output_path):
    """
    Pass 2: render annotated video at half resolution.
    Phase = LEG 1 / LEG 2 / ... / TURN (during turn dwell).
    """
    OUT_SCALE = 0.5
    fps       = result["fps"]
    out_fps   = round(fps)
    W, H      = result["W"], result["H"]
    out_W     = int(W * OUT_SCALE)
    out_H     = int(H * OUT_SCALE)
    label     = result["label"]
    mpp       = result["mpp"]
    positions = result["positions"]
    vel_ms    = result["vel_ms"]
    kpts_store= result["kpts_store"]
    start_f   = result["start_frame"]
    turn_fs   = result["turn_frames"]
    legs      = result["legs"]
    turns_info= result["turns"]
    top_speed = result["top_speed_ms"] or (max(vel_ms) if vel_ms else 1.0)
    total     = result["total_frames"]

    # Map frame → leg index
    frame_leg = {}
    for li, leg in enumerate(legs):
        for f in range(leg["start_frame"], leg["end_frame"] + 1):
            frame_leg[f] = li

    # Turn flash window (±0.25s around each turn)
    turn_window = int(0.25 * fps)
    turn_frames_set = set()
    for tf in turn_fs:
        for f in range(tf - turn_window, tf + turn_window + 1):
            turn_frames_set.add(f)

    print(f"  Rendering {label} -> {output_path}  ({out_W}x{out_H} @ {out_fps}fps)")
    cap    = cv2.VideoCapture(input_path)
    writer = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*"mp4v"),
                             out_fps, (out_W, out_H))

    for fn in range(total):
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.resize(frame, (out_W, out_H))

        li  = frame_leg.get(fn, 0)
        leg = legs[li] if li < len(legs) else None

        speed = vel_ms[fn] if fn < len(vel_ms) else 0.0
        direction = leg["direction"] if leg else ""

        # Elapsed time within current leg
        leg_start = leg["start_frame"] if leg else start_f
        elapsed   = (fn - leg_start) / fps if fn >= leg_start else 0.0

        # Turn flash
        in_turn = fn in turn_frames_set

        # Skeleton
        kpts = kpts_store.get(fn)
        if kpts is not None:
            kpts_out = kpts.copy()
            kpts_out[:, 0] *= OUT_SCALE
            kpts_out[:, 1] *= OUT_SCALE
            color = LEG_COLORS[li % len(LEG_COLORS)] if not in_turn else RED_PHASE
            draw_skeleton(frame, kpts_out, color=color)

        # Turn flash text
        if in_turn:
            nearest_turn = min(turns_info, key=lambda t: abs(t["frame"] - fn), default=None)
            dwell = nearest_turn["dwell_s"] if nearest_turn else None
            draw_turn_flash(frame, out_W, out_H, dwell_s=dwell)

        # HUD
        draw_shuttle_hud(frame, label, li, elapsed, speed, mpp, out_W, out_H, direction)

        # Speed gauge
        draw_speed_gauge(frame, speed, (top_speed or 1.0) * 1.1, out_W, out_H)

        writer.write(frame)

    cap.release()
    writer.release()


# ── Combined PNG report ───────────────────────────────────────────────────────
def export_combined_png(right_res, left_res, tips, png_path):
    if not HAS_MPL:
        return

    fig = plt.figure(figsize=(16, 11))
    fig.patch.set_facecolor("#08090D")
    gs  = GridSpec(3, 2, figure=fig, hspace=0.55, wspace=0.38)

    def style(ax):
        ax.set_facecolor("#0D0F1A")
        ax.tick_params(colors="#5A5F7A", labelsize=8)
        ax.spines[:].set_color("#1E2030")
        ax.grid(True, color="#1E2030", linewidth=0.5, alpha=0.7)

    colors_right = ["#6BCB77", "#FFD93D", "#FF6B6B", "#C77DFF"]
    colors_left  = ["#4D96FF", "#FFD93D", "#FF6B6B", "#C77DFF"]

    for col, (res, palette, title_str) in enumerate([
        (right_res, colors_right, "Shuttle RIGHT"),
        (left_res,  colors_left,  "Shuttle LEFT"),
    ]):
        ax = fig.add_subplot(gs[0, col])
        style(ax)
        t_arr  = np.array(res["times_s"])
        v_arr  = np.array([v if v else np.nan for v in res["vel_ms"]])
        unit   = "m/s" if res.get("mpp") else "px/s"

        ax.plot(t_arr, v_arr, color=palette[0], linewidth=1.8, alpha=0.9)
        ax.fill_between(t_arr, v_arr, alpha=0.12, color=palette[0])

        for ti, tf in enumerate(res["turn_frames"]):
            if tf < len(res["times_s"]):
                ax.axvline(res["times_s"][tf], color="#FF6B6B", linewidth=1.2,
                           linestyle="--", label=f"Turn {ti+1}" if ti == 0 else "")
        if res["start_frame"] < len(res["times_s"]):
            ax.axvline(res["times_s"][res["start_frame"]], color="#FFD93D",
                       linewidth=1.0, linestyle=":", label="Start")

        top_s = res.get("top_speed_ms") or 0
        ax.set_title(f"{title_str}  |  {res['n_legs']} legs  |  "
                     f"Top: {top_s:.2f} {unit}  |  Total: {res.get('total_time_s','?'):.2f}s",
                     color="#C8CEDE", fontsize=9, fontfamily="monospace")
        ax.set_ylabel(f"Speed ({unit})", color="#5A5F7A", fontsize=8)
        ax.legend(fontsize=7, facecolor="#1A1A24", labelcolor="white")

    # ── Leg time bar comparison ───────────────────────────────────────────────
    ax3 = fig.add_subplot(gs[1, 0])
    style(ax3)
    max_legs = max(right_res["n_legs"], left_res["n_legs"])
    x      = np.arange(max_legs)
    r_times= [leg["time_s"] for leg in right_res["legs"]] + [0] * (max_legs - right_res["n_legs"])
    l_times= [leg["time_s"] for leg in left_res["legs"]]  + [0] * (max_legs - left_res["n_legs"])
    w = 0.35
    bars_r = ax3.bar(x - w/2, r_times, w, color="#6BCB77", alpha=0.8, label="Right clip")
    bars_l = ax3.bar(x + w/2, l_times, w, color="#4D96FF", alpha=0.8, label="Left clip")
    for bar, v in zip(list(bars_r) + list(bars_l), r_times + l_times):
        if v > 0:
            ax3.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                     f"{v:.2f}s", ha="center", color="white", fontsize=7,
                     fontfamily="monospace")
    ax3.set_title("Per-Leg Times", color="#C8CEDE", fontsize=9, fontfamily="monospace")
    ax3.set_xlabel("Leg #", color="#5A5F7A", fontsize=8)
    ax3.set_ylabel("Time (s)", color="#5A5F7A", fontsize=8)
    ax3.set_xticks(x)
    ax3.set_xticklabels([f"Leg {i+1}" for i in range(max_legs)])
    ax3.legend(fontsize=7, facecolor="#1A1A24", labelcolor="white")

    # ── Turn quality comparison ───────────────────────────────────────────────
    ax4 = fig.add_subplot(gs[1, 1])
    style(ax4)
    all_turns = [(f"R-T{i+1}", t) for i, t in enumerate(right_res["turns"])] + \
                [(f"L-T{i+1}", t) for i, t in enumerate(left_res["turns"])]
    if all_turns:
        labels  = [x[0] for x in all_turns]
        dwells  = [x[1]["dwell_s"]  or 0 for x in all_turns]
        accels  = [x[1]["accel_ms2"] or 0 for x in all_turns]
        x_pos   = np.arange(len(labels))
        ax4b = ax4.twinx()
        ax4.bar(x_pos - 0.2, dwells, 0.35, color="#FF6B6B", alpha=0.8, label="Dwell (s)")
        ax4b.bar(x_pos + 0.2, accels, 0.35, color="#6BCB77", alpha=0.8, label="Accel (m/s2)")
        ax4.set_title("Turn Quality", color="#C8CEDE", fontsize=9, fontfamily="monospace")
        ax4.set_ylabel("Dwell (s)", color="#FF6B6B", fontsize=8)
        ax4b.set_ylabel("Re-accel (m/s2)", color="#6BCB77", fontsize=8)
        ax4.set_xticks(x_pos)
        ax4.set_xticklabels(labels, fontsize=7)
        ax4.tick_params(colors="#5A5F7A", labelsize=7)
        ax4b.tick_params(colors="#5A5F7A", labelsize=7)
        ax4.set_facecolor("#0D0F1A")
        ax4.spines[:].set_color("#1E2030")
        ax4b.spines[:].set_color("#1E2030")
        lines1, lbl1 = ax4.get_legend_handles_labels()
        lines2, lbl2 = ax4b.get_legend_handles_labels()
        ax4.legend(lines1 + lines2, lbl1 + lbl2, fontsize=7,
                   facecolor="#1A1A24", labelcolor="white")

    # ── Coaching tips ─────────────────────────────────────────────────────────
    ax5 = fig.add_subplot(gs[2, :])
    ax5.set_facecolor("#0D0F1A")
    ax5.axis("off")
    ax5.text(0.01, 0.98, "Coaching Feedback", color="#FFD700", fontsize=10,
             fontweight="bold", fontfamily="monospace", transform=ax5.transAxes, va="top")
    for i, tip in enumerate(tips[:5]):
        ax5.text(0.01, 0.78 - i * 0.18, f"  {tip}",
                 color="#C8CEDE", fontsize=8.5, fontfamily="monospace",
                 transform=ax5.transAxes, va="top", wrap=True)
    try:
        ax5.grid(False)
    except Exception:
        pass

    plt.savefig(png_path, dpi=140, bbox_inches="tight", facecolor="#08090D")
    plt.close()
    print(f"  Combined PNG  -> {png_path}")


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Emarabot Shuttle Analysis")
    p.add_argument("--right",    required=True, help="Clip where athlete first moves RIGHT")
    p.add_argument("--left",     required=True, help="Clip where athlete first moves LEFT")
    p.add_argument("--output",   default="shuttle_output")
    p.add_argument("--distance", type=float, default=10.0,
                   help="Total shuttle width in metres (default 10)")
    p.add_argument("--model",    default="yolov8m-pose.pt")
    p.add_argument("--conf",     type=float, default=0.3)
    args = p.parse_args()

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== Shuttle Right ===")
    right_res = process_one_shuttle(args.right, args.distance, args.conf, args.model,
                                    label="RIGHT")
    print("\n=== Shuttle Left ===")
    left_res  = process_one_shuttle(args.left,  args.distance, args.conf, args.model,
                                    label="LEFT")

    print("\n=== Rendering videos ===")
    render_shuttle_video(args.right, right_res,
                         str(out_dir / "Shuttle_Right_annotated.mp4"))
    render_shuttle_video(args.left,  left_res,
                         str(out_dir / "Shuttle_Left_annotated.mp4"))

    print("\n=== Combined report ===")
    tips = shuttle_feedback(right_res, left_res)
    for t in tips:
        print(f"  -> {t}")

    png_path  = str(out_dir / "shuttle_combined_report.png")
    json_path = str(out_dir / "shuttle_combined_report.json")

    export_combined_png(right_res, left_res, tips, png_path)

    # Strip non-serialisable data before saving JSON
    def clean(res):
        return {k: v for k, v in res.items()
                if k not in ("positions", "vel_ms", "times_s", "kpts_store")}

    report = {
        "shuttle_right": clean(right_res),
        "shuttle_left":  clean(left_res),
        "tips":          tips,
    }
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  Combined JSON -> {json_path}")

    print("\n=== Done ===")
