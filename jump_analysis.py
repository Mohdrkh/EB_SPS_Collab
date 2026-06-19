"""
Emarabot SPS — Vertical Jump Analysis
jump_analysis.py

Uses the flight-time method to measure jump height (no camera calibration needed).
Also detects landing imbalance from knee and ankle symmetry.

Formula: h = g * T^2 / 8   where T = airborne time in seconds
         g = 9.81 m/s^2

Usage:
    python jump_analysis.py --input "260617_Data/Vertical Jump.mov" --output jump_output

Args:
    --input  : path to vertical jump video
    --output : output folder
    --model  : YOLOv8 pose model (default yolov8m-pose.pt)
    --conf   : detection confidence (default 0.3)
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

# ── Skeleton config ───────────────────────────────────────────────────────────
YOLO_SKELETON = [
    (0,1),(0,2),(1,3),(2,4),
    (5,6),(5,7),(7,9),(6,8),(8,10),
    (5,11),(6,12),(11,12),
    (11,13),(13,15),(12,14),(14,16),
]
L_SHOULDER, R_SHOULDER = 5,  6
L_HIP,      R_HIP      = 11, 12
L_KNEE,     R_KNEE     = 13, 14
L_ANKLE,    R_ANKLE    = 15, 16

GRAVITY = 9.81   # m/s²

# ── Visual constants ──────────────────────────────────────────────────────────
FONT        = cv2.FONT_HERSHEY_DUPLEX
JOINT_COLOR = (0, 200, 255)
BONE_COLOR  = (200, 200, 200)
BG_DARK     = (12, 12, 18)

PHASE_COLORS = {
    "PREP":     (160, 160, 160),
    "LOADING":  (107, 107, 255),
    "AIRBORNE": (119, 203, 107),
    "LANDING":  (80,  80,  255),
    "ABSORB":   (77,  150, 255),
    "DONE":     (160, 160, 160),
}

IMBALANCE_THRESH_WARN  = 8.0   # degrees — notable asymmetry
IMBALANCE_THRESH_ALERT = 15.0  # degrees — significant asymmetry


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

def calc_angle(a, b, c):
    """Angle at vertex b formed by points a, b, c."""
    ba = np.array(a) - np.array(b)
    bc = np.array(c) - np.array(b)
    cos = np.dot(ba, bc) / (np.linalg.norm(ba) * np.linalg.norm(bc) + 1e-8)
    return round(math.degrees(math.acos(np.clip(cos, -1.0, 1.0))), 1)

def get_kpt(kpts, idx, conf=0.30):
    """Returns (x, y) of keypoint if confident, else None."""
    if kpts[idx][2] > conf:
        return float(kpts[idx][0]), float(kpts[idx][1])
    return None

def get_ankle_mid_y(kpts, conf=0.30):
    """Midpoint Y of both ankles. Lower in frame = higher Y = on ground."""
    pts = []
    for idx in [L_ANKLE, R_ANKLE]:
        p = get_kpt(kpts, idx, conf)
        if p:
            pts.append(p[1])
    return sum(pts) / len(pts) if pts else None

def get_ankle_ys(kpts, conf=0.30):
    """Returns (left_y, right_y) of ankles, None if not detected."""
    la = get_kpt(kpts, L_ANKLE, conf)
    ra = get_kpt(kpts, R_ANKLE, conf)
    return (la[1] if la else None, ra[1] if ra else None)

def get_knee_angle(kpts, side, conf=0.30):
    """Knee flexion angle. side='L' or 'R'."""
    if side == "L":
        hip, knee, ankle = L_HIP, L_KNEE, L_ANKLE
    else:
        hip, knee, ankle = R_HIP, R_KNEE, R_ANKLE
    h = get_kpt(kpts, hip,   conf)
    k = get_kpt(kpts, knee,  conf)
    a = get_kpt(kpts, ankle, conf)
    if h and k and a:
        return calc_angle(h, k, a)
    return None

def get_hip_y(kpts, conf=0.30):
    """Returns (left_hip_y, right_hip_y)."""
    lh = get_kpt(kpts, L_HIP, conf)
    rh = get_kpt(kpts, R_HIP, conf)
    return (lh[1] if lh else None, rh[1] if rh else None)

def body_height_px(kpts, conf=0.30):
    """Rough body height in pixels from ankle to shoulder midpoint."""
    ankles = [get_kpt(kpts, i, conf) for i in [L_ANKLE, R_ANKLE]]
    shoulders = [get_kpt(kpts, i, conf) for i in [L_SHOULDER, R_SHOULDER]]
    a_ys = [p[1] for p in ankles if p]
    s_ys = [p[1] for p in shoulders if p]
    if a_ys and s_ys:
        return max(a_ys) - min(s_ys)
    return None


# ── Flight detection ──────────────────────────────────────────────────────────
def estimate_ground_level(ankle_y_series, n_frames=40):
    """
    Ground-level Y = median of ankle Y in the first n_frames of valid data.
    Higher Y value = lower in frame = on the ground.
    """
    valid = [y for y in ankle_y_series[:n_frames] if y is not None]
    return float(np.median(valid)) if valid else None

def detect_takeoff(ankle_y_series, ground_y, fps, rise_threshold_pct=0.03):
    """
    First frame where ankle Y is significantly above ground (lower Y value).
    rise_threshold_pct: fraction of frame height to consider 'lifted'.
    """
    sm        = smooth(ankle_y_series, w=3)
    threshold = ground_y * rise_threshold_pct  # pixels above ground
    consec    = 0
    for i, y in enumerate(sm):
        if y is not None and (ground_y - y) > threshold:
            consec += 1
            if consec >= 3:   # 3 consecutive frames above threshold
                return i - 2
        else:
            consec = 0
    return None

def detect_landing(ankle_y_series, takeoff_idx, ground_y, fps, land_threshold_pct=0.04):
    """
    First frame after takeoff where ankle Y returns near ground level.
    """
    sm        = smooth(ankle_y_series, w=3)
    threshold = ground_y * land_threshold_pct
    for i in range(takeoff_idx + int(fps * 0.1), len(sm)):
        if sm[i] is not None and abs(sm[i] - ground_y) < threshold:
            return i
    # Fallback: lowest point of ankle (closest to ground) after peak
    valid_after = [(i, sm[i]) for i in range(takeoff_idx, len(sm))
                   if sm[i] is not None]
    if valid_after:
        return max(valid_after, key=lambda x: x[1])[0]
    return len(ankle_y_series) - 1

def jump_height_cm(takeoff_frame, landing_frame, fps):
    """h = g * T^2 / 8 (flight-time method)."""
    T = (landing_frame - takeoff_frame) / fps
    h = GRAVITY * T ** 2 / 8
    return round(h * 100, 1), round(T, 3)   # cm, seconds


# ── Landing imbalance ─────────────────────────────────────────────────────────
def compute_landing_imbalance(kpts_at_landing):
    if kpts_at_landing is None:
        return {}

    l_knee = get_knee_angle(kpts_at_landing, "L")
    r_knee = get_knee_angle(kpts_at_landing, "R")
    knee_diff = abs(l_knee - r_knee) if (l_knee and r_knee) else None

    l_ankle_y, r_ankle_y = get_ankle_ys(kpts_at_landing)
    ankle_diff_px = abs(l_ankle_y - r_ankle_y) if (l_ankle_y and r_ankle_y) else None

    l_hip_y, r_hip_y = get_hip_y(kpts_at_landing)
    hip_diff_px = abs(l_hip_y - r_hip_y) if (l_hip_y and r_hip_y) else None

    bh = body_height_px(kpts_at_landing)
    ankle_diff_pct = round(ankle_diff_px / bh * 100, 1) if (ankle_diff_px and bh) else None
    hip_diff_pct   = round(hip_diff_px   / bh * 100, 1) if (hip_diff_px and bh)   else None

    return {
        "L_knee_angle":      l_knee,
        "R_knee_angle":      r_knee,
        "knee_diff_deg":     round(knee_diff, 1) if knee_diff else None,
        "ankle_diff_pct":    ankle_diff_pct,
        "hip_diff_pct":      hip_diff_pct,
    }


# ── Phase labelling ───────────────────────────────────────────────────────────
def get_phase(fn, takeoff, landing, ground_y, ankle_y):
    if takeoff is None:
        return "PREP"
    absorb_end = landing + 20 if landing else None  # ~0.33s post-landing
    if fn < takeoff - 15:
        return "PREP"
    if fn < takeoff:
        return "LOADING"
    if fn < landing if landing else False:
        return "AIRBORNE"
    if absorb_end and fn <= absorb_end:
        return "ABSORB"
    return "DONE"


# ── Coaching feedback ─────────────────────────────────────────────────────────
def jump_feedback(height_cm, knee_diff, ankle_diff_pct, flight_time_s):
    tips = []

    if height_cm:
        if height_cm >= 70:
            tips.append(f"Elite jump height ({height_cm:.1f} cm) — maintain with max-effort jump training.")
        elif height_cm >= 55:
            tips.append(f"Excellent height ({height_cm:.1f} cm) — depth jumps and hang cleans to push higher.")
        elif height_cm >= 40:
            tips.append(f"Good height ({height_cm:.1f} cm) — add reactive jump training and hip flexor work.")
        elif height_cm >= 25:
            tips.append(f"Moderate height ({height_cm:.1f} cm) — prioritise explosive squats and box jumps.")
        else:
            tips.append(f"Low height ({height_cm:.1f} cm) — work on lower-body power: squats, RDLs, plyometrics.")

    if flight_time_s:
        if flight_time_s < 0.35:
            tips.append("Short flight time — improve rate of force development with jump squats.")
        elif flight_time_s > 0.6:
            tips.append("Good air time — maintain elasticity with bounding and hurdle hops.")

    if knee_diff is not None:
        if knee_diff >= IMBALANCE_THRESH_ALERT:
            tips.append(f"Significant knee asymmetry at landing ({knee_diff:.0f} deg difference) — "
                        f"single-leg squat and hip abductor strengthening needed.")
        elif knee_diff >= IMBALANCE_THRESH_WARN:
            tips.append(f"Mild knee asymmetry at landing ({knee_diff:.0f} deg) — "
                        f"monitor with single-leg work and landing mechanics drills.")
        else:
            tips.append(f"Good knee symmetry at landing ({knee_diff:.0f} deg difference).")

    if ankle_diff_pct is not None:
        if ankle_diff_pct > 5.0:
            tips.append(f"Uneven foot strike ({ankle_diff_pct:.1f}% body height) — "
                        f"bilateral landing drills and ankle mobility work.")
        elif ankle_diff_pct > 2.0:
            tips.append(f"Slight ankle asymmetry on landing ({ankle_diff_pct:.1f}%) — "
                        f"single-leg balance training to correct.")

    return tips


# ── Drawing helpers ───────────────────────────────────────────────────────────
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
            cv2.circle(frame, (int(x), int(y)), 5, jc, -1, cv2.LINE_AA)
            cv2.circle(frame, (int(x), int(y)), 7, jc,  1, cv2.LINE_AA)

def draw_jump_hud(frame, phase, height_cm, flight_t, fn, takeoff, landing, W, H, fps=60.0):
    color = PHASE_COLORS.get(phase, (160, 160, 160))

    # Phase banner
    cv2.putText(frame, phase, (W // 2 - 80, 44),
                FONT, 1.1, color, 2, cv2.LINE_AA)

    # HUD panel
    panel_w, panel_h = 260, 90
    ov = frame.copy()
    cv2.rectangle(ov, (8, 8), (8 + panel_w, 8 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.6, frame, 0.4, 0, frame)
    cv2.rectangle(frame, (8, 8), (8 + panel_w, 8 + panel_h), JOINT_COLOR, 1)
    cv2.putText(frame, "EMARABOT  VERTICAL JUMP", (14, 26), FONT, 0.38, JOINT_COLOR, 1)

    if phase == "AIRBORNE" and takeoff is not None:
        elapsed_air = (fn - takeoff) / max(fps, 1.0)
        cv2.putText(frame, f"Airborne : {elapsed_air:.2f}s", (14, 48), FONT, 0.40, (119, 203, 107), 1)

    if height_cm is not None and phase in ("ABSORB", "DONE", "LANDING"):
        cv2.putText(frame, f"Height   : {height_cm:.1f} cm", (14, 68), FONT, 0.42, (255, 215, 0), 1)
        if flight_t:
            cv2.putText(frame, f"Air time : {flight_t:.3f}s", (14, 86), FONT, 0.38, (200, 200, 200), 1)


def draw_height_counter(frame, current_cm, max_cm, W, H, phase):
    """
    Live jump height counter shown during AIRBORNE, final result during ABSORB/DONE.
    Includes a vertical bar gauge on the right side and a large cm readout.
    """
    if current_cm is None or max_cm is None or max_cm < 1:
        return

    gold   = (255, 215, 0)
    shadow = (0,   0,   0)
    green  = (119, 203, 107)

    # ── Vertical bar gauge (right side) ──────────────────────────────────────
    bar_x   = W - 55
    bar_top = H // 5
    bar_bot = 4 * H // 5
    bar_w   = 22
    bar_h   = bar_bot - bar_top

    fill_frac = min(current_cm / max_cm, 1.0)
    fill_h    = int(bar_h * fill_frac)
    fill_top  = bar_bot - fill_h

    # Background
    cv2.rectangle(frame, (bar_x, bar_top), (bar_x + bar_w, bar_bot), (20, 20, 30), -1)
    # Fill
    bar_color = gold if phase in ("ABSORB", "DONE") else green
    cv2.rectangle(frame, (bar_x, fill_top), (bar_x + bar_w, bar_bot), bar_color, -1)
    # Border
    cv2.rectangle(frame, (bar_x, bar_top), (bar_x + bar_w, bar_bot), (90, 90, 100), 1)
    # Max marker line
    cv2.line(frame, (bar_x - 4, bar_top), (bar_x + bar_w + 4, bar_top), (255, 100, 100), 1)
    cv2.putText(frame, f"{max_cm:.0f}cm",
                (bar_x - 48, bar_top + 10), FONT, 0.30, (255, 100, 100), 1, cv2.LINE_AA)
    # Current tick
    if fill_top > bar_top + 6:
        cv2.line(frame, (bar_x - 4, fill_top), (bar_x + bar_w + 4, fill_top), gold, 1)

    # ── Large cm readout (center-top area, above athlete) ─────────────────────
    counter_str = f"{current_cm:.0f}"
    unit_str    = "cm"

    # Shadow + colored text for the number
    font_scale = 3.0
    thickness  = 4
    (tw, th), _ = cv2.getTextSize(counter_str, FONT, font_scale, thickness)
    tx = (W - tw) // 2
    ty = H // 6

    cv2.putText(frame, counter_str, (tx + 2, ty + 2), FONT, font_scale, shadow, thickness + 2, cv2.LINE_AA)
    cv2.putText(frame, counter_str, (tx,     ty),     FONT, font_scale, bar_color, thickness, cv2.LINE_AA)

    # Unit label right of number
    cv2.putText(frame, unit_str, (tx + tw + 8, ty), FONT, 1.0, bar_color, 2, cv2.LINE_AA)

    # "HEIGHT" label above the number
    label = "JUMP HEIGHT" if phase in ("ABSORB", "DONE") else "HEIGHT"
    (lw, _), _ = cv2.getTextSize(label, FONT, 0.45, 1)
    cv2.putText(frame, label, ((W - lw) // 2, ty - th - 6),
                FONT, 0.45, (200, 200, 200), 1, cv2.LINE_AA)

def draw_ground_line(frame, ground_y, W, activated=False):
    """
    Dashed amber ground reference line.
    activated=True (during AIRBORNE) pulses the line brighter.
    """
    if ground_y is None:
        return
    gy  = int(ground_y)
    col = (255, 210, 50)   # amber/gold
    alp = 0.40 if activated else 0.18

    # Semi-transparent glow band
    ov = frame.copy()
    cv2.rectangle(ov, (0, gy - 4), (W, gy + 4), col, -1)
    cv2.addWeighted(ov, alp, frame, 1 - alp, 0, frame)

    # Dashed solid line on top
    dash, gap, x = 18, 9, 0
    while x < W:
        cv2.line(frame, (x, gy), (min(x + dash, W), gy), col, 2)
        x += dash + gap

    lbl = "GROUND" if not activated else "GROUND (airborne)"
    cv2.putText(frame, lbl, (6, gy - 6), FONT, 0.32, col, 1, cv2.LINE_AA)

def draw_takeoff_marker(frame, takeoff_kpts, ground_y_out, OUT_SCALE, conf=0.30):
    """
    Persistent upward arrow at the athlete's foot position when they left the ground.
    Drawn from frame 0 so viewers always see the reference point.
    """
    if takeoff_kpts is None or ground_y_out is None:
        return
    # Use midpoint of both ankles at takeoff
    foot_xs = []
    for idx in [15, 16]:  # L_ANKLE, R_ANKLE
        if takeoff_kpts[idx][2] > conf:
            foot_xs.append(float(takeoff_kpts[idx][0]) * OUT_SCALE)
    if not foot_xs:
        return
    tx  = int(sum(foot_xs) / len(foot_xs))
    gy  = int(ground_y_out)
    col = (80, 220, 120)   # bright green

    # Upward triangle
    pts = np.array([[tx, gy - 22], [tx - 11, gy + 2], [tx + 11, gy + 2]], dtype=np.int32)
    cv2.fillPoly(frame, [pts], col)
    cv2.polylines(frame, [pts], True, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(frame, "JUMP", (tx - 16, gy - 26), FONT, 0.28, col, 1, cv2.LINE_AA)

def draw_height_indicator(frame, ankle_y_orig, ground_y_orig, ankle_kpts,
                          OUT_SCALE, conf=0.30):
    """
    During AIRBORNE: vertical double-headed arrow from ground to ankle,
    showing live clearance height.
    """
    if ankle_y_orig is None or ground_y_orig is None:
        return
    gy  = int(ground_y_orig  * OUT_SCALE)
    ay  = int(ankle_y_orig   * OUT_SCALE)
    if ay >= gy - 5:   # not visibly airborne
        return

    # Horizontal centre from ankle kpts if available
    ax = None
    if ankle_kpts is not None:
        foot_xs = [float(ankle_kpts[idx][0]) * OUT_SCALE
                   for idx in [15, 16] if ankle_kpts[idx][2] > conf]
        if foot_xs:
            ax = int(sum(foot_xs) / len(foot_xs))
    if ax is None:
        return

    col = (80, 220, 120)
    # Vertical line
    cv2.line(frame, (ax, ay), (ax, gy), col, 2, cv2.LINE_AA)
    # Arrowheads
    cv2.arrowedLine(frame, (ax, gy - 2), (ax, ay + 2), col, 2,
                    tipLength=0.18, line_type=cv2.LINE_AA)
    cv2.arrowedLine(frame, (ax, ay + 2), (ax, gy - 2), col, 2,
                    tipLength=0.06, line_type=cv2.LINE_AA)

def draw_imbalance_panel(frame, imbalance, W, H):
    if not imbalance:
        return
    knee_diff   = imbalance.get("knee_diff_deg")
    ankle_diff  = imbalance.get("ankle_diff_pct")
    l_knee      = imbalance.get("L_knee_angle")
    r_knee      = imbalance.get("R_knee_angle")

    panel_w, panel_h = 290, 110
    x0, y0 = W - panel_w - 8, 8
    ov = frame.copy()
    cv2.rectangle(ov, (x0, y0), (x0 + panel_w, y0 + panel_h), (0, 0, 0), -1)
    cv2.addWeighted(ov, 0.65, frame, 0.35, 0, frame)

    warn_color = (80, 80, 255)
    ok_color   = (119, 203, 107)

    cv2.rectangle(frame, (x0, y0), (x0 + panel_w, y0 + panel_h), (200, 180, 60), 1)
    cv2.putText(frame, "LANDING ANALYSIS", (x0 + 6, y0 + 18), FONT, 0.38, (200, 180, 60), 1)

    if l_knee and r_knee:
        cv2.putText(frame, f"L Knee: {l_knee:.0f}  R Knee: {r_knee:.0f}",
                    (x0 + 6, y0 + 38), FONT, 0.38, (200, 200, 200), 1)

    if knee_diff is not None:
        kc = warn_color if knee_diff >= IMBALANCE_THRESH_WARN else ok_color
        cv2.putText(frame, f"Knee diff : {knee_diff:.1f} deg",
                    (x0 + 6, y0 + 58), FONT, 0.40, kc, 1)

    if ankle_diff is not None:
        ac = warn_color if ankle_diff > 3.0 else ok_color
        cv2.putText(frame, f"Ankle diff: {ankle_diff:.1f}% body ht",
                    (x0 + 6, y0 + 78), FONT, 0.40, ac, 1)

    sym = "ASYMMETRIC" if (knee_diff and knee_diff >= IMBALANCE_THRESH_WARN) else "SYMMETRIC"
    sym_color = warn_color if sym == "ASYMMETRIC" else ok_color
    cv2.putText(frame, sym, (x0 + 6, y0 + 100), FONT, 0.42, sym_color, 1)


# ── PNG report ────────────────────────────────────────────────────────────────
def export_png(times_s, ankle_ys, takeoff_idx, landing_idx, ground_y,
               height_cm, flight_t, imbalance, tips, png_path):
    if not HAS_MPL:
        return

    fig = plt.figure(figsize=(14, 10))
    fig.patch.set_facecolor("#08090D")
    gs  = GridSpec(3, 2, figure=fig, hspace=0.6, wspace=0.4)

    t_arr = np.array(times_s)
    y_arr = np.array([y if y is not None else np.nan for y in ankle_ys])
    # Invert Y so up = positive on chart
    if ground_y:
        y_inv = np.where(np.isnan(y_arr), np.nan, ground_y - y_arr)
    else:
        y_inv = -y_arr  # fallback

    # ── Ankle height over time ──
    ax1 = fig.add_subplot(gs[0, :])
    ax1.set_facecolor("#0D0F1A")
    ax1.plot(t_arr, y_inv, color="#6BCB77", linewidth=2, label="Ankle height (px above ground)")
    ax1.axhline(0, color="#444466", linewidth=1.0, linestyle="--", label="Ground")

    if takeoff_idx is not None and takeoff_idx < len(times_s):
        ax1.axvline(times_s[takeoff_idx], color="#FFD93D", linewidth=1.5,
                    linestyle="--", label="Takeoff")
    if landing_idx is not None and landing_idx < len(times_s):
        ax1.axvline(times_s[landing_idx], color="#FF6B6B", linewidth=1.5,
                    linestyle="--", label="Landing")

    peak_txt = f"Height: {height_cm:.1f} cm  |  Air time: {flight_t:.3f}s" if height_cm else ""
    ax1.set_title(f"Ankle Trajectory  —  {peak_txt}",
                  color="#C8CEDE", fontsize=10, fontfamily="monospace")
    ax1.set_ylabel("Height above ground (px)", color="#5A5F7A", fontsize=9)
    ax1.set_xlabel("Time (s)", color="#5A5F7A", fontsize=9)
    ax1.legend(fontsize=8, facecolor="#1A1A24", labelcolor="white")
    ax1.fill_between(t_arr, y_inv, 0,
                     where=(y_inv > 0) if not np.all(np.isnan(y_inv)) else [False]*len(t_arr),
                     alpha=0.15, color="#6BCB77")
    _style_ax(ax1)

    # ── Landing imbalance bars ──
    ax2 = fig.add_subplot(gs[1, 0])
    ax2.set_facecolor("#0D0F1A")
    if imbalance:
        labels = []
        values = []
        colors = []
        if imbalance.get("L_knee_angle") and imbalance.get("R_knee_angle"):
            labels += ["L Knee", "R Knee"]
            values += [imbalance["L_knee_angle"], imbalance["R_knee_angle"]]
            colors += ["#4D96FF", "#FF6B6B"]
        ax2.bar(labels, values, color=colors, alpha=0.8, width=0.5)
        ax2.set_title("Knee Angles at Landing", color="#C8CEDE",
                      fontsize=10, fontfamily="monospace")
        ax2.set_ylabel("Angle (deg)", color="#5A5F7A", fontsize=9)
        for i, (l, v) in enumerate(zip(labels, values)):
            ax2.text(i, v + 1, f"{v:.0f}°", ha="center", color="white",
                     fontsize=9, fontfamily="monospace")
    _style_ax(ax2)

    # ── Symmetry summary ──
    ax3 = fig.add_subplot(gs[1, 1])
    ax3.set_facecolor("#0D0F1A")
    ax3.axis("off")
    metrics = [
        ("Jump Height",  f"{height_cm:.1f} cm"  if height_cm  else "N/A"),
        ("Air Time",     f"{flight_t:.3f} s"     if flight_t   else "N/A"),
        ("Knee Diff",    f"{imbalance.get('knee_diff_deg', 'N/A'):.1f} deg"
                         if imbalance and imbalance.get("knee_diff_deg") else "N/A"),
        ("Ankle Diff",   f"{imbalance.get('ankle_diff_pct', 'N/A'):.1f}% body ht"
                         if imbalance and imbalance.get("ankle_diff_pct") else "N/A"),
    ]
    ax3.text(0.05, 0.95, "Key Metrics", color="#FFD700", fontsize=11,
             fontweight="bold", fontfamily="monospace", transform=ax3.transAxes, va="top")
    for i, (label, val) in enumerate(metrics):
        ax3.text(0.05, 0.75 - i * 0.18, f"{label:<14} {val}",
                 color="#C8CEDE", fontsize=10, fontfamily="monospace",
                 transform=ax3.transAxes, va="top")
    _style_ax(ax3)

    # ── Coaching tips ──
    ax4 = fig.add_subplot(gs[2, :])
    ax4.set_facecolor("#0D0F1A")
    ax4.axis("off")
    ax4.text(0.01, 0.98, "Coaching Feedback", color="#FFD700", fontsize=10,
             fontweight="bold", fontfamily="monospace", transform=ax4.transAxes, va="top")
    for i, tip in enumerate(tips[:4]):
        ax4.text(0.01, 0.75 - i * 0.22, f"  {tip}",
                 color="#C8CEDE", fontsize=9, fontfamily="monospace",
                 transform=ax4.transAxes, va="top", wrap=True)
    _style_ax(ax4)

    plt.savefig(png_path, dpi=150, bbox_inches="tight", facecolor="#08090D")
    plt.close()
    print(f"  PNG  -> {png_path}")

def _style_ax(ax):
    ax.tick_params(colors="#5A5F7A", labelsize=8)
    ax.spines[:].set_color("#1E2030")
    try:
        ax.grid(True, color="#1E2030", linewidth=0.6, alpha=0.7)
    except Exception:
        pass


# ── Main pipeline ─────────────────────────────────────────────────────────────
def process_jump(input_path, output_dir, conf, model_name):
    from ultralytics import YOLO

    tracker_cfg = ensure_tracker_cfg()
    out_dir     = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    stem        = Path(input_path).stem

    cap   = cv2.VideoCapture(input_path)
    W     = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    H     = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps   = min(cap.get(cv2.CAP_PROP_FPS) or 60.0, 120.0)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    print(f"\n  Video  : {W}x{H}  {fps:.0f}fps  {total} frames  ({total/fps:.2f}s)")
    print(f"  Model  : {model_name}")

    model = YOLO(model_name)

    # Scale factor for YOLO inference (4K → 1080p for speed)
    infer_scale = min(1.0, 1080.0 / max(W, H))

    # ── Pass 1 — pose tracking ────────────────────────────────────────────────
    print("  Pass 1/2: Pose tracking...")
    cap        = cv2.VideoCapture(input_path)
    ankle_ys   = []     # ankle midpoint Y per frame
    kpts_store = {}
    target_id  = None

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        fn = len(ankle_ys)

        # Downscale for inference if needed
        if infer_scale < 1.0:
            infer_frame = cv2.resize(frame, (int(W * infer_scale), int(H * infer_scale)))
        else:
            infer_frame = frame

        results = model.track(infer_frame, persist=True, verbose=False,
                              conf=conf, tracker=tracker_cfg)

        ay = None
        has_ids = (results and results[0].keypoints is not None and
                   results[0].boxes is not None and
                   results[0].boxes.id is not None)

        if has_ids:
            kpts_all = results[0].keypoints.data.cpu().numpy()
            ids      = results[0].boxes.id.cpu().numpy().astype(int)

            if target_id is None:
                best_i    = int(np.argmax([kp[:,2].mean() for kp in kpts_all]))
                target_id = ids[best_i]

            for i, kpts in enumerate(kpts_all):
                if ids[i] == target_id:
                    # Scale keypoints back to original resolution
                    kpts_orig = kpts.copy()
                    if infer_scale < 1.0:
                        kpts_orig[:, 0] /= infer_scale
                        kpts_orig[:, 1] /= infer_scale
                    ay = get_ankle_mid_y(kpts_orig)
                    kpts_store[fn] = kpts_orig
                    break

        ankle_ys.append(ay)
        if fn % 60 == 0:
            ay_str = f"{ay:.1f}" if ay is not None else "N/A"
            print(f"    {fn}/{total}  id={target_id}  ankle_y={ay_str}")

    cap.release()

    # ── Compute jump metrics ──────────────────────────────────────────────────
    times_s  = [i / fps for i in range(len(ankle_ys))]
    ground_y = estimate_ground_level(ankle_ys, n_frames=int(fps * 0.5))
    print(f"  Ground level Y = {ground_y:.1f}px" if ground_y else "  Ground level: not found")

    sm_ankle = smooth(ankle_ys, w=5)

    takeoff_idx = detect_takeoff(ankle_ys, ground_y, fps) if ground_y else None
    landing_idx = detect_landing(ankle_ys, takeoff_idx, ground_y, fps) \
                  if (takeoff_idx is not None and ground_y) else None

    height_cm, flight_time_s = None, None
    if takeoff_idx is not None and landing_idx is not None:
        height_cm, flight_time_s = jump_height_cm(takeoff_idx, landing_idx, fps)

    # Landing imbalance from keypoints at landing frame
    landing_kpts  = kpts_store.get(landing_idx) if landing_idx else None
    imbalance     = compute_landing_imbalance(landing_kpts)

    print(f"\n  Takeoff frame : {takeoff_idx}  ({times_s[takeoff_idx]:.3f}s)" if takeoff_idx else "  Takeoff: not found")
    print(f"  Landing frame : {landing_idx}  ({times_s[landing_idx]:.3f}s)" if landing_idx else "  Landing: not found")
    print(f"  Flight time   : {flight_time_s:.3f}s" if flight_time_s else "  Flight time: N/A")
    print(f"  Jump height   : {height_cm:.1f} cm" if height_cm else "  Jump height: N/A")
    if imbalance:
        print(f"  L/R knee      : {imbalance.get('L_knee_angle','?')}/{imbalance.get('R_knee_angle','?')} deg")
        print(f"  Knee diff     : {imbalance.get('knee_diff_deg','?')} deg")
        print(f"  Ankle diff    : {imbalance.get('ankle_diff_pct','?')}% body height")

    tips = jump_feedback(height_cm, imbalance.get("knee_diff_deg"),
                         imbalance.get("ankle_diff_pct"), flight_time_s)
    for t in tips:
        print(f"  -> {t}")

    # ── Export PNG ────────────────────────────────────────────────────────────
    png_path = str(out_dir / f"{stem}_report.png")
    export_png(times_s, sm_ankle, takeoff_idx, landing_idx, ground_y,
               height_cm, flight_time_s, imbalance, tips, png_path)

    # ── Export JSON ───────────────────────────────────────────────────────────
    report = {
        "clip":              stem,
        "fps":               fps,
        "takeoff_frame":     takeoff_idx,
        "landing_frame":     landing_idx,
        "takeoff_time_s":    round(times_s[takeoff_idx], 3) if takeoff_idx else None,
        "landing_time_s":    round(times_s[landing_idx], 3) if landing_idx else None,
        "flight_time_s":     flight_time_s,
        "jump_height_cm":    height_cm,
        "landing_imbalance": imbalance,
        "tips":              tips,
    }
    json_path = str(out_dir / f"{stem}_report.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"  JSON -> {json_path}")

    # ── Pass 2 — render annotated video ──────────────────────────────────────
    # Downscale output to 1080p-equivalent (prevents frame drops at 4K @ 60fps)
    OUT_SCALE = 0.5
    out_W     = int(W * OUT_SCALE)
    out_H     = int(H * OUT_SCALE)
    out_fps   = round(fps)  # integer fps avoids MPEG4 codec issues

    # Takeoff keypoints used for the persistent foot marker
    takeoff_kpts_raw = kpts_store.get(takeoff_idx) if takeoff_idx is not None else None
    ground_y_out     = ground_y * OUT_SCALE if ground_y else None

    print(f"  Pass 2/2: Rendering video...  ({out_W}x{out_H} @ {out_fps}fps)")
    cap    = cv2.VideoCapture(input_path)
    writer = cv2.VideoWriter(
        str(out_dir / f"{stem}_annotated.mp4"),
        cv2.VideoWriter_fourcc(*"mp4v"),
        out_fps, (out_W, out_H)
    )

    for fn in range(total):
        ret, frame = cap.read()
        if not ret:
            break

        # Downscale immediately — all drawing happens in output-res coordinates
        frame = cv2.resize(frame, (out_W, out_H))

        phase = get_phase(fn, takeoff_idx, landing_idx, ground_y,
                          ankle_ys[fn] if fn < len(ankle_ys) else None)

        # Skeleton — scale kpts to output resolution
        kpts = kpts_store.get(fn)
        skel_color = PHASE_COLORS.get(phase)
        if kpts is not None:
            kpts_out = kpts.copy()
            kpts_out[:, 0] *= OUT_SCALE
            kpts_out[:, 1] *= OUT_SCALE
            draw_skeleton(frame, kpts_out, color=skel_color)

        # Takeoff / landing flash text
        if takeoff_idx is not None and fn == takeoff_idx:
            cv2.putText(frame, "TAKEOFF", (out_W // 2 - 90, out_H // 2),
                        FONT, 1.2, (119, 203, 107), 2, cv2.LINE_AA)
        if landing_idx is not None and fn == landing_idx:
            cv2.putText(frame, "LANDING", (out_W // 2 - 90, out_H // 2),
                        FONT, 1.2, (80, 80, 255), 2, cv2.LINE_AA)

        # HUD
        draw_jump_hud(frame, phase, height_cm, flight_time_s,
                      fn, takeoff_idx, landing_idx, out_W, out_H, fps=fps)

        # Imbalance panel for ~2s after landing
        if (landing_idx is not None and
                landing_idx <= fn <= landing_idx + int(fps * 2)):
            draw_imbalance_panel(frame, imbalance, out_W, out_H)

        writer.write(frame)

    cap.release()
    writer.release()
    out_video = str(out_dir / f"{stem}_annotated.mp4")
    print(f"  Video -> {out_video}")
    print(f"\n  Done.")
    return report


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Emarabot Vertical Jump Analysis")
    p.add_argument("--input",  required=True, help="Path to vertical jump video")
    p.add_argument("--output", default="jump_output", help="Output folder")
    p.add_argument("--model",  default="yolov8m-pose.pt")
    p.add_argument("--conf",   type=float, default=0.3)
    args = p.parse_args()

    process_jump(args.input, args.output, args.conf, args.model)
