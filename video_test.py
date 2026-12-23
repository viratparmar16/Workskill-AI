import cv2
import numpy as np
from ultralytics import YOLO
from collections import defaultdict, deque

# ─── Config ───────────────────────────────────────────────────────────────────
MODEL_PATH     = "runs/detect/train8/weights/best.pt"
INPUT_VIDEO    = "input.mp4"
OUTPUT_VIDEO   = "output_interaction.mp4"
CONF_THRESHOLD = 0.25
DIST_THRESHOLD = 250
PERSIST_FRAMES = 15
IMGSZ          = 960

CLASS_NAMES = {0: "Hand", 1: "Hammer", 2: "Screwdriver", 3: "Wrench"}
COLORS      = {0: (255, 100, 0), 1: (0, 255, 0), 2: (0, 200, 255), 3: (255, 0, 255)}

# ─── Motion Config ────────────────────────────────────────────────────────────
MOTION_WINDOW   = 30
MIN_MOVEMENT    = 15
MIN_DIR_CHANGES = 2
MOTION_PERSIST  = 6

# ─── Score Smoothing Config ───────────────────────────────────────────────────
SCORE_HISTORY      = deque(maxlen=45)
DECAY_RATE         = 0.97
RISE_RATE          = 0.25
smoothed_score     = [0.0]
peak_session_score = [0]
# ──────────────────────────────────────────────────────────────────────────────

model = YOLO(MODEL_PATH)

cap    = cv2.VideoCapture(INPUT_VIDEO)
width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fps    = int(cap.get(cv2.CAP_PROP_FPS))
total  = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

out = cv2.VideoWriter(OUTPUT_VIDEO, cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))

# ─── Helpers ──────────────────────────────────────────────────────────────────
def get_center(box):
    x1, y1, x2, y2 = box
    return (int((x1 + x2) // 2), int((y1 + y2) // 2))

def boxes_overlap(box1, box2):
    x1a, y1a, x2a, y2a = box1
    x1b, y1b, x2b, y2b = box2
    return x1a < x2b and x2a > x1b and y1a < y2b and y2a > y1b

def draw_label_with_bg(frame, text, pos, font_scale=0.6, thickness=2,
                        text_color=(255, 255, 255), bg_color=(0, 0, 0)):
    x, y = pos
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
    cv2.rectangle(frame, (x, y - th - baseline - 4), (x + tw + 4, y + baseline), bg_color, -1)
    cv2.putText(frame, text, (x + 2, y - 2), cv2.FONT_HERSHEY_SIMPLEX, font_scale, text_color, thickness)

def analyze_motion(y_history):
    y_values = list(y_history)
    if len(y_values) < 10:
        return "..."
    movement = max(y_values) - min(y_values)
    if movement < MIN_MOVEMENT:
        return "holding"
    direction_changes = 0
    for i in range(1, len(y_values) - 1):
        is_peak   = y_values[i] > y_values[i-1] and y_values[i] > y_values[i+1]
        is_trough = y_values[i] < y_values[i-1] and y_values[i] < y_values[i+1]
        if is_peak or is_trough:
            direction_changes += 1
    if direction_changes >= MIN_DIR_CHANGES:
        return "hammering"
    return "moving"

def get_motion_color(state):
    return {
        "hammering": (0, 220, 255),
        "holding":   (180, 180, 180),
        "moving":    (0, 165, 255),
        "...":       (100, 100, 100),
    }.get(state, (255, 255, 255))

def get_score_color(score):
    if score >= 75: return (0, 220, 100)
    elif score >= 50: return (0, 165, 255)
    else: return (0, 60, 255)

def get_consistency(hammering_frames, interaction_frames):
    if interaction_frames == 0:
        return "N/A"
    ratio = hammering_frames / interaction_frames
    if ratio >= 0.65:   return "Good"
    elif ratio >= 0.35: return "Average"
    else:               return "Poor"

def calculate_final_score(hammering_frames, interaction_frames, consistency):
    if interaction_frames == 0:
        return 0
    hammering_ratio   = hammering_frames / interaction_frames
    consistency_bonus = 10 if consistency == "Good" else 5 if consistency == "Average" else 0
    return min(int(hammering_ratio * 100) + consistency_bonus, 100)

def draw_score_panel(frame, live_score, session_score, interaction_frames,
                     hammering_frames, fps, consistency):
    px, py  = width - 230, 10
    panel_h = 155

    cv2.rectangle(frame, (px - 8, py), (px + 220, py + panel_h), (20, 20, 20), -1)
    cv2.rectangle(frame, (px - 8, py), (px + 220, py + panel_h), (80, 80, 80),  1)

    score_color     = get_score_color(live_score)
    interaction_sec = round(interaction_frames / max(fps, 1), 1)
    hammering_sec   = round(hammering_frames   / max(fps, 1), 1)

    # Live score
    cv2.putText(frame, f"LIVE SCORE:  {live_score}/100",
                (px, py + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.65, score_color, 2)

    # Live score bar
    bar_x, bar_y, bar_w, bar_h = px, py + 30, 200, 12
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (50, 50, 50), -1)
    filled = int(bar_w * live_score / 100)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + filled, bar_y + bar_h), score_color, -1)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (120, 120, 120), 1)

    # Session score
    session_color = get_score_color(session_score)
    cv2.putText(frame, f"SESSION:     {session_score}/100",
                (px, py + 62), cv2.FONT_HERSHEY_SIMPLEX, 0.55, session_color, 1)

    # Session score bar
    bar2_y = py + 70
    cv2.rectangle(frame, (bar_x, bar2_y), (bar_x + bar_w, bar2_y + 8), (50, 50, 50), -1)
    filled2 = int(bar_w * session_score / 100)
    cv2.rectangle(frame, (bar_x, bar2_y), (bar_x + filled2, bar2_y + 8), session_color, -1)
    cv2.rectangle(frame, (bar_x, bar2_y), (bar_x + bar_w, bar2_y + 8), (120, 120, 120), 1)

    # Stats
    cv2.putText(frame, f"Interaction : {interaction_sec}s",
                (px, py + 95), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)
    cv2.putText(frame, f"Hammering  : {hammering_sec}s",
                (px, py + 111), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (200, 200, 200), 1)

    c_color = get_motion_color("hammering") if consistency == "Good" else \
              get_motion_color("moving")    if consistency == "Average" else (0, 60, 255)
    cv2.putText(frame, f"Consistency: {consistency}",
                (px, py + 127), cv2.FONT_HERSHEY_SIMPLEX, 0.42, c_color, 1)

    if session_score >= 75:   level, l_color = "GOOD",    (0, 220, 100)
    elif session_score >= 50: level, l_color = "AVERAGE", (0, 165, 255)
    else:                     level, l_color = "POOR",    (0, 60, 255)
    cv2.putText(frame, f"Level: {level}",
                (px, py + 148), cv2.FONT_HERSHEY_SIMPLEX, 0.55, l_color, 2)

def draw_motion_graph(frame, y_history, anchor, color):
    y_vals = list(y_history)
    if len(y_vals) < 2:
        return
    gx, gy       = anchor
    gw, gh       = 120, 50
    y_min, y_max = min(y_vals), max(y_vals)
    y_range      = max(y_max - y_min, 1)
    cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (30, 30, 30), -1)
    cv2.rectangle(frame, (gx, gy), (gx + gw, gy + gh), (80, 80, 80),  1)
    pts = []
    for i, yv in enumerate(y_vals):
        px = gx + int(i * gw / len(y_vals))
        py = gy + gh - int((yv - y_min) / y_range * gh)
        pts.append((px, py))
    for i in range(1, len(pts)):
        cv2.line(frame, pts[i-1], pts[i], color, 1)

# ─── State ────────────────────────────────────────────────────────────────────
interaction_buffer   = {}
hand_y_history       = defaultdict(lambda: deque(maxlen=MOTION_WINDOW))
motion_state_buffer  = defaultdict(lambda: "...")
motion_state_counter = defaultdict(int)
hand_motion_state    = {}

# ─── Skill Score Counters ─────────────────────────────────────────────────────
total_frames       = 0
interaction_frames = 0
hammering_frames   = 0

frame_count = 0
print(f"Processing {total} frames...")

# ─── Main Loop ────────────────────────────────────────────────────────────────
while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    frame_count  += 1
    total_frames += 1

    results = model.track(frame, persist=True, conf=CONF_THRESHOLD,
                          imgsz=IMGSZ, verbose=False)

    hands = []
    tools = []

    for r in results:
        if r.boxes is None:
            continue
        boxes   = r.boxes.xyxy.cpu().numpy()
        classes = r.boxes.cls.cpu().numpy()
        confs   = r.boxes.conf.cpu().numpy()
        ids     = r.boxes.id
        if ids is None:
            continue
        ids = ids.cpu().numpy()

        for box, cls, conf, tid in zip(boxes, classes, confs, ids):
            x1, y1, x2, y2 = map(int, box)
            cls_id = int(cls)
            obj_id = int(tid)
            color  = COLORS.get(cls_id, (255, 255, 255))
            label  = CLASS_NAMES.get(cls_id, "Unknown")

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            draw_label_with_bg(frame, f"{label} #{obj_id} {conf:.2f}",
                               (x1, y1 - 5), text_color=color, bg_color=(20, 20, 20))

            if cls_id == 0:
                hands.append((box, obj_id))
                cy = get_center(box)[1]
                hand_y_history[obj_id].append(cy)

                new_state = analyze_motion(hand_y_history[obj_id])

                if new_state == motion_state_buffer[obj_id]:
                    motion_state_counter[obj_id] += 1
                else:
                    motion_state_buffer[obj_id]  = new_state
                    motion_state_counter[obj_id] = 1

                if motion_state_counter[obj_id] >= MOTION_PERSIST:
                    hand_motion_state[obj_id] = new_state

                if hand_motion_state.get(obj_id) == "hammering":
                    hammering_frames += 1
            else:
                tools.append((box, obj_id, label))

    # ── Motion badge + graph per hand ─────────────────────────────────────────
    for i, (box, h_id) in enumerate(hands):
        x1, y1, x2, y2 = map(int, box)
        state = hand_motion_state.get(h_id, "...")
        color = get_motion_color(state)
        draw_label_with_bg(frame, f"[{state.upper()}]",
                           (x1, y2 + 20), font_scale=0.65,
                           text_color=color, bg_color=(20, 20, 20))
        graph_anchor = (width - 140, height - 70 - i * 70)
        draw_motion_graph(frame, hand_y_history[h_id], graph_anchor, color)
        draw_label_with_bg(frame, f"H#{h_id} Y-motion",
                           (graph_anchor[0], graph_anchor[1] - 5),
                           font_scale=0.4, text_color=(200, 200, 200),
                           bg_color=(20, 20, 20))

    # ── Decay interaction buffer ───────────────────────────────────────────────
    interaction_buffer = {k: v for k, v in interaction_buffer.items()
                          if v["frames_left"] > 0}
    for k in interaction_buffer:
        interaction_buffer[k]["frames_left"] -= 1

    # ── Detect new interactions ────────────────────────────────────────────────
    frame_has_interaction = False
    for h_box, h_id in hands:
        hc = get_center(h_box)
        for t_box, t_id, t_label in tools:
            tc   = get_center(t_box)
            dist = np.linalg.norm(np.array(hc) - np.array(tc))
            if dist < DIST_THRESHOLD or boxes_overlap(h_box, t_box):
                frame_has_interaction = True
                interaction_buffer[(h_id, t_id)] = {
                    "frames_left": PERSIST_FRAMES,
                    "h_box": h_box, "t_box": t_box,
                    "t_label": t_label, "h_id": h_id, "t_id": t_id,
                }

    if frame_has_interaction or len(interaction_buffer) > 0:
        interaction_frames += 1

    # ── Draw active interactions ───────────────────────────────────────────────
    for i, ((h_id, t_id), data) in enumerate(interaction_buffer.items()):
        h_box   = data["h_box"]
        t_box   = data["t_box"]
        t_label = data["t_label"]
        hc = get_center(h_box)
        tc = get_center(t_box)

        cv2.line(frame, hc, tc, (0, 0, 255), 2)
        x1, y1, x2, y2 = map(int, h_box)
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)

        motion  = hand_motion_state.get(h_id, "...")
        m_color = get_motion_color(motion)
        draw_label_with_bg(frame,
                           f"Hand#{h_id} + {t_label}#{t_id} -> {motion.upper()}",
                           (10, 100 + i * 35), font_scale=0.65,
                           text_color=m_color, bg_color=(30, 30, 30))

    # ── Rolling live score ────────────────────────────────────────────────────
    current_hammering = any(
        hand_motion_state.get(h_id) == "hammering"
        for _, h_id in hands
    )
    SCORE_HISTORY.append(100 if current_hammering else 0)
    raw_rolling = sum(SCORE_HISTORY) / len(SCORE_HISTORY) if SCORE_HISTORY else 0

    if raw_rolling > smoothed_score[0]:
        smoothed_score[0] = smoothed_score[0] * (1 - RISE_RATE) + raw_rolling * RISE_RATE
    else:
        smoothed_score[0] = smoothed_score[0] * DECAY_RATE + raw_rolling * (1 - DECAY_RATE)

    # Floor: live score never drops below 40% of peak session score
    floor      = peak_session_score[0] * 0.4
    live_score = max(int(smoothed_score[0]), int(floor))
    live_score = min(live_score, 100)

    # ── Session score (never drops) ───────────────────────────────────────────
    consistency   = get_consistency(hammering_frames, interaction_frames)
    session_score = calculate_final_score(hammering_frames, interaction_frames, consistency)
    if session_score > peak_session_score[0]:
        peak_session_score[0] = session_score
    session_score = peak_session_score[0]

    draw_score_panel(frame, live_score, session_score, interaction_frames,
                     hammering_frames, fps, consistency)

    # ── HUD ───────────────────────────────────────────────────────────────────
    progress = int((frame_count / total) * 100) if total > 0 else 0
    hud_lines = [
        f"Frame: {frame_count}/{total} ({progress}%)",
        f"Hands: {len(hands)}  Tools: {len(tools)}  Active: {len(interaction_buffer)}",
    ]
    for i, line in enumerate(hud_lines):
        draw_label_with_bg(frame, line, (10, 28 + i * 32),
                           font_scale=0.7, text_color=(255, 255, 255),
                           bg_color=(40, 40, 40))

    cv2.imshow("Live Tracking", frame)
    out.write(frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
out.release()
cv2.destroyAllWindows()

# ─── Final Score Report ───────────────────────────────────────────────────────
consistency = get_consistency(hammering_frames, interaction_frames)
final_score = peak_session_score[0]

if   final_score >= 75: skill_level = "GOOD"
elif final_score >= 50: skill_level = "AVERAGE"
else:                   skill_level = "POOR"

print("\n" + "=" * 35)
print("      SKILL ANALYSIS REPORT")
print("=" * 35)
print(f"  Total Frames     : {total_frames}")
print(f"  Video Duration   : {round(total_frames / max(fps, 1), 1)}s")
print(f"  Interaction Time : {round(interaction_frames / max(fps, 1), 1)}s")
print(f"  Hammering Time   : {round(hammering_frames / max(fps, 1), 1)}s")
print(f"  Interaction Ratio: {round((interaction_frames / max(total_frames, 1)) * 100, 1)}%")
print(f"  Hammering Ratio  : {round((hammering_frames / max(interaction_frames, 1)) * 100, 1)}%")
print(f"  Consistency      : {consistency}")
print(f"  Final Score      : {final_score}/100")
print(f"  Skill Level      : {skill_level}")
print("=" * 35)
print(f"  Saved to         : {OUTPUT_VIDEO}")
print("=" * 35)