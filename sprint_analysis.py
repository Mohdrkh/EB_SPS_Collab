"""
Emarabot SPS — Sprint Analysis
sprint_analysis.py

Detects the blue cone automatically, tracks the athlete via YOLOv8 pose,
and computes sprint time, top speed, and acceleration profile.

Usage:
    python sprint_analysis.py --input "260617_Data/Sprint.mp4" --output sprint_output --distance 10

Args:
    --input       : path to sprint video
    --output      : output folder
    --distance    : real-world distance from start to blue cone in metres (default 10)
    --model       : YOLOv8 pose model (default yolov8m-pose.pt)
    --conf        : detection confidence (default 0.3)
"""

import cv2, csv, json, math, os, argparse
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

# ── Skeleton config (YOLOv8 17-keypoint) ─────────────────────────────────────
YOLO_SKELETON = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]
L_HIP, R_HIP   = 11, 12
L_ANKLE, R_ANKLE = 15, 16

# ── Visual constants ──────────────────────────────────────────────────────────
FONT         = cv2.FONT_HERSHEY_DUPLEX
JOINT_COLOR  = (0, 200, 255)
BONE_COLOR   = (200, 200, 200)
CONE_COLOR   = (255, 120, 0)    # BGR orange for cone marker
SPEED_COLOR  = (107, 203, 119)  # green speed bar
BG_DARK      = (12, 12, 18)

# ── Blue cone HSV range ───────────────────────────────────────────────────────
BLUE_LO = np.array([95,  70,  70])
BLUE_HI = np.array([135, 255, 255])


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
    """Smoothed first derivative via central differences."""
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

def get_ankle_y(kpts, conf=0.35):
    pts = []
    for idx in [L_ANKLE, R_ANKLE]:
        if kpts[idx][2] > conf:
            pts.append(float(kpts[idx][1]))
    return max(pts) if pts else None   # lowest ankle = highest Y (ground level)


# ── Blue cone detection ───────────────────────────────────────────────────────
def detect_all_blue_cones(frame, min_area=300, x_limit_pct=0.65):
    """
    Returns a list of (cx, tip_y, base_y) for every blue blob in the left
    portion of the frame, sorted left to right.
    tip_y  = topmost pixel of blob (top of cone)
    base_y = bottommost pixel of blob (cone sitting on ground)
    """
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
    """
    For each cone: draw a vertical post from tip to base.
    Between adjacent cones: draw a diagonal crossbar tip-to-tip.
    Matches the visual in the reference image (yellow connecting line).
    """
    for cx, tip_y, base_y in cones:
        # Glow post
        ov = frame.copy()
        cv2.line(ov, (cx, tip_y), (cx, base_y), color, 8)
        cv2.addWeighted(ov, 0.25, frame, 0.75, 0, frame)
        cv2.line(frame, (cx, tip_y), (cx, base_y), color, 2, cv2.LINE_AA)
        # Tip dot
        cv2.circle(frame, (cx, tip_y), 6,  color,          -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, tip_y), 7,  (255, 255, 255), 1, cv2.LINE_AA)

    # Crossbar between adjacent pairs
    for i in range(len(cones) - 1):
        cx1, ty1, _ = cones[i]
        cx2, ty2, _ = cones[i + 1]
        ov = frame.copy()
        cv2.line(ov, (cx1, ty1), (cx2, ty2), color, 6)
        cv2.addWeighted(ov, 0.30, frame, 0.70, 0, frame)
        cv2.line(frame, (cx1, ty1), (cx2, ty2), color, 2, cv2.LINE_AA)


def detect_blue_cone(frame, min_area=300):
    """
    Returns (cx, cy) of the leftmost blue region in the left half of the frame.
    Athlete runs right→left; the target cone is on the left side of the frame.
    Restricting to the left half avoids false positives near the start position.
    """
    H_f, W_f = frame.shape[:2]
    # Only search in the left 60% of the frame where the target cone lives
    search_frame = frame[:, :int(W_f * 0.6)]
    hsv      = cv2.cvtColor(search_frame, cv2.COLOR_BGR2HSV)
    mask     = cv2.inRange(hsv, BLUE_LO, BLUE_HI)
    kernel   = np.ones((5, 5), np.uint8)
    mask     = cv2.morphologyEx(mask, cv2.MORPH_OPEN,  kernel)
    mask     = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    cnts, _  = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    candidates = [(c, cv2.contourArea(c)) for c in cnts if cv2.contourArea(c) > min_area]
    if not candidates:
        return None

    # Leftmost = min X of centroid (athlete runs toward this cone)
    best = min(candidates, key=lambda x: cv2.moments(x[0])["m10"] /
                                          max(cv2.moments(x[0])["m00"], 1))
    c, _ = best
    M    = cv2.moments(c)
    if M["m00"] == 0:
        return None
    return int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])


# ── Key event detection ───────────────────────────────────────────────────────
def find_start_frame(positions, fps, still_frames=10):
    """
    Returns the frame where the athlete begins moving, defined as the first
    frame where their smoothed speed exceeds 5% of their eventual range.
    """
    sm    = smooth(positions, w=5)
    valid = [p for p in sm if p is not None]
    if not valid:
        return 0
    total_range = max(valid) - min(valid)
    threshold   = total_range * 0.05
    p0          = next((p for p in sm if p is not None), None)
    for i, p in enumerate(sm):
        if p is not None and p0 is not None and abs(p - p0) > threshold:
            return max(0, i - 2)
    return 0

def find_cone_frame(positions, cone_x):
    """Returns the frame of closest approach to the cone x position."""
    valid = [(i, p) for i, p in enumerate(positions) if p is not None]
    if not valid:
        return len(positions) - 1
    return min(valid, key=lambda ip: abs(ip[1] - cone_x))[0]


# ── Coaching feedback ─────────────────────────────────────────────────────────
def sprint_feedback(sprint_time_s, top_speed_ms, peak_acc, distance_m):
    tips = []
    if sprint_time_s and distance_m:
        if sprint_time_s < 1.55:
            tips.append("Elite sprint time — maintain explosiveness with overspeed training.")
        elif sprint_time_s < 1.80:
            tips.append("Good sprint time — refine first-step explosion to push below 1.55s.")
        elif sprint_time_s < 2.10:
            tips.append("Average time — focus on drive-phase mechanics: shin angle and arm drive.")
        else:
            tips.append("Sprint time needs work — prioritise hip extension strength and reactive starts.")

    if top_speed_ms:
        if top_speed_ms > 9.0:
            tips.append("Excellent top speed — maintain with flying 20m repeats.")
        elif top_speed_ms > 7.5:
            tips.append("Good top speed — interval sprints at 95% max to raise your ceiling.")
        elif top_speed_ms > 6.0:
            tips.append("Moderate top speed — add stride-frequency drills and A/B-skips.")
        else:
            tips.append("Top speed is low — overspeed treadmill and wicket runs will help.")

    if peak_acc:
        if peak_acc > 4.5:
            tips.append("Strong acceleration — keep heavy sled work to maintain it.")
        elif peak_acc > 3.0:
            tips.append("Decent acceleration — add resisted sprint pulls (10-15% body weight).")
        else:
            tips.append("Acceleration is the limiting factor — box jumps, power cleans, sled pushes.")

    return tips


# ── Drawing helpers ───────────────────────────────────────────────────────────
def draw_skeleton(frame, kpts, conf=0.35):
    for s, e in YOLO_SKELETON:
        if kpts[s][2] > conf and kpts[e][2] > conf:
            cv2.line(frame,
                     (int(kpts[s][0]), int(kpts[s][1])),
                     (int(kpts[e][0]), int(kpts[e][1])),
                     BONE_COLOR, 2, cv2.LINE_AA)
    for x, y, c in kpts:
        if c > conf:
            cv2.circle(frame, (int(x), int(y)), 5,  JOINT_COLOR, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(x), int(y)), 7,  JOINT_COLOR,  1, cv2.LINE_AA)

def draw_speed_gauge(frame, speed_ms, max_speed_ms, h, w):
    """Horizontal speed bar at bottom of frame."""
    bar_h  = 28
    bar_y  = h - bar_h - 6
    bar_w  = w - 40
    fill   = int(bar_w * min(speed_ms / max(max_speed_ms, 0.1), 1.0))
    cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + bar_h), (30, 30, 40), -1)
    cv2.rectangle(frame, (20, bar_y), (20 + fill,  bar_y + bar_h), SPEED_COLOR, -1)
    cv2.rectangle(frame, (20, bar_y), (20 + bar_w, bar_y + bar_h), (80, 80, 90),  1)
    label = f"{speed_ms:.1f} m/s"
    cv2.putText(frame, label, (24, bar_y + 20), FONT, 0.55, (0, 0, 0),   2, cv2.LINE_AA)
    cv2.putText(frame, label, (24, bar_y + 20), FONT, 0.55, SPEED_COLOR, 1, cv2.LINE_AA)

def draw_ref_vline(frame, x, H, color, activated=False, label=None, label_top=True):
    """Vertical reference line with a soft glow. activated=True when athlete is crossing."""
    # Semi-transparent glow layer
    ov  = frame.copy()
    gw  = 14 if activated else 7
    alp = 0.45 if activated else 0.20
    cv2.line(ov, (x, 0), (x, H), color, gw)
    cv2.addWeighted(ov, alp, frame, 1 - alp, 0, frame)
    # Solid centre line
    cv2.line(frame, (x, 0), (x, H), color, 2)
    # Label
    if label:
        ly = 22 if label_top else H - 8
        cv2.putText(frame, label, (x + 5, ly), FONT, 0.45, color, 1, cv2.LINE_AA)

def draw_hud(frame, phase, elapsed_s, speed_ms, acc_ms2, mpp):
    panel_w, panel_h = 260, 110
    ov = frame.copy()
    cv2.rectangle(ov, (8, 8), (8 + panel_w, 8 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(frame, (8, 8), (8 + panel_w, 8 + panel_h), JOINT_COLOR, 1)
    cv2.putText(frame, f"EMARABOT  SPRINT", (14, 28),  FONT, 0.42, JOINT_COLOR, 1)
    cv2.putText(frame, f"Phase  : {phase}",           (14, 50),  FONT, 0.40, (200,200,200), 1)
    cv2.putText(frame, f"Time   : {elapsed_s:.2f}s",  (14, 68),  FONT, 0.40, (200,200,200), 1)
    if mpp:
        cv2.putText(frame, f"Speed  : {speed_ms:.2f} m/s",  (14, 86),  FONT, 0.40, SPEED_COLOR, 1)
        cv2.putText(frame, f"Accel  : {acc_ms2:.2f} m/s2",  (14, 104), FONT, 0.40, (107,107,255), 1)


# ── PNG report ────────────────────────────────────────────────────────────────
def export_png(times, vel_ms, acc_ms2, start_t, cone_t, sprint_time,
               top_speed, peak_acc, tips, png_path, mpp):
    if not HAS_MPL:
        return
    fig = plt.figure(figsize=(14, 9))
    fig.patch.set_facecolor("#08090D")
    gs  = GridSpec(3, 1, figure=fig, hspace=0.55)

    unit  = "m/s" if mpp else "px/frame"
    unit2 = "m/s2" if mpp else "px/frame2"

    # Speed
    ax1 = fig.add_subplot(gs[0])
    ax1.set_facecolor("#0D0F1A")
    sm_vel = smooth(vel_ms, w=3)
    t_arr  = np.array(times)
    v_arr  = np.array([v if v is not None else np.nan for v in sm_vel])
    ax1.plot(t_arr, v_arr, color="#6BCB77", linewidth=2)
    ax1.fill_between(t_arr, v_arr, alpha=0.15, color="#6BCB77")
    if start_t is not None:
        ax1.axvline(start_t, color="#FFD93D", linewidth=1.2, linestyle="--", label="Start")
    if cone_t is not None:
        ax1.axvline(cone_t, color="#FF6B6B", linewidth=1.5, linestyle="--", label="Cone")
    ax1.set_title(f"Speed Profile  |  Top: {top_speed:.2f} {unit}",
                  color="#C8CEDE", fontsize=10, fontfamily="monospace")
    ax1.set_ylabel(f"Speed ({unit})", color="#5A5F7A", fontsize=9)
    ax1.legend(fontsize=8, facecolor="#1A1A24", labelcolor="white")
    _style_ax(ax1)

    # Acceleration
    ax2 = fig.add_subplot(gs[1])
    ax2.set_facecolor("#0D0F1A")
    a_arr = np.array([a if a is not None else np.nan for a in acc_ms2])
    ax2.plot(t_arr, a_arr, color="#4D96FF", linewidth=2)
    ax2.axhline(0, color="#444466", linewidth=0.8, linestyle="--")
    ax2.fill_between(t_arr, a_arr, where=a_arr > 0, alpha=0.15, color="#4D96FF")
    if start_t is not None:
        ax2.axvline(start_t, color="#FFD93D", linewidth=1.2, linestyle="--")
    if cone_t is not None:
        ax2.axvline(cone_t, color="#FF6B6B", linewidth=1.5, linestyle="--")
    ax2.set_title(f"Acceleration  |  Peak: {peak_acc:.2f} {unit2}",
                  color="#C8CEDE", fontsize=10, fontfamily="monospace")
    ax2.set_ylabel(f"Accel ({unit2})", color="#5A5F7A", fontsize=9)
    _style_ax(ax2)

    # Coaching tips
    ax3 = fig.add_subplot(gs[2])
    ax3.set_facecolor("#0D0F1A")
    ax3.axis("off")
    header = f"Sprint Analysis"
    if sprint_time:
        header += f"  |  Time: {sprint_time:.2f}s  |  Top Speed: {top_speed:.2f} {unit}"
    ax3.text(0.01, 0.95, header, color="#FFD700", fontsize=10,
             fontweight="bold", fontfamily="monospace", transform=ax3.transAxes, va="top")
    for i, tip in enumerate(tips):
        ax3.text(0.01, 0.72 - i * 0.22, f"  {tip}",
                 color="#C8CEDE", fontsize=9, fontfamily="monospace",
                 transform=ax3.transAxes, va="top", wrap=True)
    _style_ax(ax3)

    ax2.set_xlabel("Time (s)", color="#5A5F7A", fontsize=9)
    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="#08090D")
    plt.close()
    print(f"  PNG  -> {png_path}")

def _style_ax(ax):
    ax.tick_params(colors="#5A5F7A", labelsize=8)
    ax.spines[:].set_color("#1E2030")
    ax.grid(True, color="#1E2030", linewidth=0.6, alpha=0.7)


# ── Main pipeline ─────────────────────────────────────────────────────────────
def process_sprint(input_path, output_dir, distance_m, conf, model_name):
    from ultralytics import YOLO

    tracker_cfg = ensure_tracker_cfg()
    out_dir     = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem        = Path(input_path).stem

    cap    = cv2.VideoCapture(input_path)
    W      = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H      = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps    = min(cap.get(cv2.CAP_PROP_FPS) or 30.0, 120.0)
    total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"\n  Video  : {W}x{H}  {fps:.0f}fps  {total} frames  ({total/fps:.2f}s)")
    print(f"  Model  : {model_name}")
    print(f"  Dist   : {distance_m}m")

    model = YOLO(model_name)

    # ── Pass 1 — collect positions and detect cone ────────────────────────────
    print("  Pass 1/2: Pose + cone detection...")
    cap       = cv2.VideoCapture(input_path)
    positions = []     # hip midpoint X per frame
    kpts_store= {}
    cone_pos  = None
    target_id = None
    last_center = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fn = len(positions)

        # Keep refreshing cone for first second, then lock
        if cone_pos is None or fn < int(fps):
            det = detect_blue_cone(frame)
            if det:
                cone_pos = det

        results = model.track(frame, persist=True, verbose=False,
                              conf=conf, tracker=tracker_cfg)
        pos = None
        has_ids = (results and results[0].keypoints is not None and
                   results[0].boxes is not None and
                   results[0].boxes.id is not None)

        if has_ids:
            kpts_all = results[0].keypoints.data.cpu().numpy()
            ids      = results[0].boxes.id.cpu().numpy().astype(int)

            if target_id is None:
                best_i    = int(np.argmax([kp[:,2].mean() for kp in kpts_all]))
                target_id = ids[best_i]

            if target_id not in ids:
                # Re-acquire by proximity
                if last_center is not None:
                    dists = []
                    for kp in kpts_all:
                        cx = float(np.nanmean(kp[kp[:,2]>0.3, 0])) if any(kp[:,2]>0.3) else 9999
                        dists.append(abs(cx - last_center))
                    best_i = int(np.argmin(dists))
                    if dists[best_i] < 200:
                        target_id = ids[best_i]

            for i, kpts in enumerate(kpts_all):
                if ids[i] == target_id:
                    hx = get_hip_x(kpts)
                    if hx is not None:
                        pos = hx
                        last_center = hx
                    kpts_store[fn] = kpts.copy()
                    break

        positions.append(pos)
        if fn % 30 == 0:
            print(f"    {fn}/{total}  cone={cone_pos}  id={target_id}")

    cap.release()

    if cone_pos is None:
        print("  WARNING: Blue cone not detected — using frame centre as reference")
        cone_pos = (W // 2, H // 2)

    print(f"  Cone locked at x={cone_pos[0]}, y={cone_pos[1]}")

    # ── Compute kinematics ────────────────────────────────────────────────────
    times_s = [i / fps for i in range(len(positions))]

    # Direction: -1 if running left (decreasing X)
    valid = [p for p in positions if p is not None]
    direction = -1 if (valid and valid[-1] < valid[0]) else 1

    # Key events (needed before calibration to get start position)
    start_frame = find_start_frame(positions, fps)
    cone_frame  = find_cone_frame(positions, cone_pos[0])

    # Detect full cone geometry from frame 0 (cones unoccluded before athlete arrives)
    _cap_tmp = cv2.VideoCapture(input_path)
    _ret_tmp, _frame_tmp = _cap_tmp.read()
    _cap_tmp.release()
    all_cones = detect_all_blue_cones(_frame_tmp) if _ret_tmp else []
    print(f"  All cones     : {len(all_cones)} detected  {all_cones}")

    # Velocity in pixels/frame (raw) → m/s if calibrated
    vel_pix = central_diff(positions, w=7)

    # Calibration: use athlete position at start_frame vs cone position
    start_pos = None
    for p in positions[start_frame:start_frame + 10]:
        if p is not None:
            start_pos = p
            break
    if start_pos is None:
        start_pos = next((p for p in positions if p is not None), None)
    if distance_m and start_pos is not None:
        pixel_dist = abs(cone_pos[0] - start_pos)
        mpp = distance_m / pixel_dist if pixel_dist > 50 else None
    else:
        mpp = None

    # Speed (always positive, in m/s if calibrated else px/frame)
    vel_ms = []
    for v in vel_pix:
        if v is None:
            vel_ms.append(0.0)
        else:
            spd = abs(v) * fps * (mpp if mpp else 1.0)
            vel_ms.append(round(spd, 4))

    acc_ms2_raw = central_diff(vel_ms, w=5)
    # central_diff gives change-per-frame; multiply by fps to get m/s²
    acc_ms2     = [a * fps if a is not None else 0.0 for a in acc_ms2_raw]

    start_t     = times_s[start_frame] if start_frame < len(times_s) else None
    cone_t      = times_s[cone_frame]  if cone_frame  < len(times_s) else None
    sprint_time = round(cone_t - start_t, 3) if (start_t is not None and cone_t is not None) else None
    top_speed   = max(vel_ms) if vel_ms else 0.0
    peak_acc    = max((a for a in acc_ms2 if a > 0), default=0.0)

    print(f"\n  Sprint time  : {sprint_time:.3f}s" if sprint_time else "  Sprint time  : --")
    print(f"  Top speed    : {top_speed:.2f} {'m/s  (' + str(round(top_speed*3.6,1)) + ' km/h)' if mpp else 'px/s (no distance given)'}")
    print(f"  Peak accel   : {peak_acc:.2f} {'m/s2' if mpp else 'px/s2'}")

    tips = sprint_feedback(sprint_time, top_speed if mpp else None,
                           peak_acc if mpp else None, distance_m)
    for t in tips:
        print(f"  -> {t}")

    # ── Export PNG ────────────────────────────────────────────────────────────
    png_path = str(out_dir / f"{stem}_report.png")
    export_png(times_s, vel_ms, acc_ms2, start_t, cone_t, sprint_time,
               top_speed, peak_acc, tips, png_path, mpp)

    # ── Export JSON ───────────────────────────────────────────────────────────
    report = {
        "clip":             stem,
        "distance_m":       distance_m,
        "sprint_time_s":    sprint_time,
        "top_speed_ms":     round(top_speed, 2) if mpp else None,
        "top_speed_kmh":    round(top_speed * 3.6, 1) if mpp else None,
        "peak_acc_ms2":     round(peak_acc, 2) if mpp else None,
        "start_frame":      start_frame,
        "cone_frame":       cone_frame,
        "cone_pixel_x":     cone_pos[0],
        "calibrated":       mpp is not None,
        "tips":             tips,
    }
    json_path = str(out_dir / f"{stem}_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  JSON -> {json_path}")

    # ── Pass 2 — render annotated video ──────────────────────────────────────
    print("  Pass 2/2: Rendering video...")
    cap    = cv2.VideoCapture(input_path)
    writer = cv2.VideoWriter(
        str(out_dir / f"{stem}_annotated.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (W, H)
    )

    for fn in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        current_t  = fn / fps
        speed      = vel_ms[fn]  if fn < len(vel_ms)  else 0.0
        acc        = acc_ms2[fn] if fn < len(acc_ms2) else 0.0
        elapsed    = max(0.0, current_t - start_t) if start_t else current_t

        # Phase label
        if fn < start_frame:
            phase = "READY"
        elif cone_frame and fn < cone_frame:
            phase = "SPRINT"
        else:
            phase = "DONE"

        # Skeleton
        kpts = kpts_store.get(fn)
        if kpts is not None:
            draw_skeleton(frame, kpts)

        # Finish flash
        if cone_frame and abs(fn - cone_frame) <= int(fps * 0.4):
            cv2.putText(frame, f"TIME: {sprint_time:.2f}s" if sprint_time else "CONE!",
                        (W // 2 - 120, H // 2), FONT, 1.4, (80, 80, 255), 3, cv2.LINE_AA)

        # HUD and speed gauge
        draw_hud(frame, phase, elapsed, speed, acc, mpp)
        if mpp:
            draw_speed_gauge(frame, speed, top_speed * 1.1, H, W)

        writer.write(frame)

    cap.release()
    writer.release()
    out_video = str(out_dir / f"{stem}_annotated.mp4")
    print(f"  Video -> {out_video}")
    print(f"\n  Done.")
    return report


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Emarabot Sprint Analysis")
    p.add_argument("--input",    required=True,  help="Path to sprint video")
    p.add_argument("--output",   default="sprint_output", help="Output folder")
    p.add_argument("--distance", type=float, default=10.0,
                   help="Real-world distance from start to blue cone in metres (default 10)")
    p.add_argument("--model",    default="yolov8m-pose.pt")
    p.add_argument("--conf",     type=float, default=0.3)
    args = p.parse_args()

    process_sprint(args.input, args.output, args.distance, args.conf, args.model)
