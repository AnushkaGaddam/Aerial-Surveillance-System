"""
SMART AI SURVEILLANCE SYSTEM
==============================
Controls:
  R          → Enable restricted-area drawing mode (click + drag a rectangle)
  C          → Clear the restricted area
  ESC        → Quit

Restricted area:
  • Click and drag to draw a rectangle zone.
  • Red rectangle with "RESTRICTED AREA" label is shown on screen.
  • Press C to remove it, R to draw a new one.

Alerts (only fire when genuinely abnormal):
  1. INTRUSION   – person enters the drawn rectangle
  2. COLLAPSE    – person is horizontal AND stationary for multiple frames
  3. ACCIDENT    – two vehicles overlap/collide while at speed
  4. FIGHTING    – two persons very close + very fast movement
  5. CHASE       – two persons both fast + same direction + moderate distance
"""

import cv2
import numpy as np
import time
import threading
import pygame
import pywhatkit
from ultralytics import YOLO
from datetime import datetime

# ==========================================
# CONFIGURATION
# ==========================================
MODEL_PATH          = "yolov8n.pt"
PHONE_NUMBER        = "+919182384287"

FRAME_SKIP          = 2       # process every 2nd frame
WHATSAPP_COOLDOWN   = 90      # seconds between any WhatsApp message
SIREN_COOLDOWN      = 15
DETECTION_CONF      = 0.45
SMOOTHING_FRAMES    = 8       # frames kept for speed/velocity history

# Alert priority list
ALERT_PRIORITY = ["INTRUSION", "COLLAPSE", "ACCIDENT", "FIGHTING", "CHASE"]

ALERT_MESSAGES = {
    "INTRUSION": "Person entered restricted area",
    "COLLAPSE":  "Person collapsed detected",
    "ACCIDENT":  "Accident detected",
    "FIGHTING":  "Fighting detected",
    "CHASE":     "Chasing detected",
}

EVENT_COOLDOWN = {
    "INTRUSION": 30,
    "COLLAPSE":  25,
    "ACCIDENT":  30,
    "FIGHTING":  25,
    "CHASE":     25,
}

# Detection thresholds (tuned to avoid false positives on normal people)
COLLAPSE_ASPECT_RATIO  = 1.8    # w/h ratio; lying down is typically 2-3
COLLAPSE_MAX_SPEED     = 1.5    # pixels/frame – practically motionless
COLLAPSE_MIN_FRAMES    = 6      # must stay collapsed for N consecutive frames

ACCIDENT_IOU_MIN       = 0.15
ACCIDENT_DIST_MAX      = 45     # pixels
ACCIDENT_MIN_SPEED     = 8      # at least one vehicle moving

FIGHT_DIST_MAX         = 60     # pixels
FIGHT_MIN_SPEED        = 18     # pixels/frame – vigorous movement

CHASE_DIST_MAX         = 150
CHASE_MIN_SPEED        = 10     # both persons must exceed this
CHASE_ANGLE_MAX        = 30     # degrees between velocity vectors

ALERT_DISPLAY_SECS     = 5

# ==========================================
# AUDIO INIT
# ==========================================
try:
    pygame.mixer.init()
    AUDIO_OK = True
except Exception:
    print("[WARN] Audio device not found - siren disabled.")
    AUDIO_OK = False

# ==========================================
# GLOBAL STATE
# ==========================================
last_whatsapp_time = 0.0
last_siren_time    = 0.0

rect_zone      = None      # finalised rectangle (x1, y1, x2, y2) or None
rect_start     = None      # drag start point
drawing_mode   = False     # True when R has been pressed
dragging       = False

last_event_time = {k: 0.0 for k in ALERT_PRIORITY}

# ==========================================
# HELPERS
# ==========================================

def play_siren():
    global last_siren_time
    if not AUDIO_OK:
        return
    if time.time() - last_siren_time > SIREN_COOLDOWN:
        try:
            pygame.mixer.music.load("siren.mp3")
            pygame.mixer.music.play()
            last_siren_time = time.time()
        except Exception as e:
            print(f"[WARN] Siren: {e}")


def send_whatsapp_alert(message):
    global last_whatsapp_time
    now = time.time()
    if now - last_whatsapp_time < WHATSAPP_COOLDOWN:
        return
    last_whatsapp_time = now
    ts = datetime.now().strftime("%H:%M:%S")
    full_msg = f"--- SMART AI ALERT ---\nTime: {ts}\nEvent: {message}"
    def _send():
        try:
            pywhatkit.sendwhatmsg_instantly(
                PHONE_NUMBER, full_msg,
                wait_time=15, tab_close=True, close_time=3
            )
        except Exception as e:
            print(f"[WARN] WhatsApp: {e}")
    threading.Thread(target=_send, daemon=True).start()


def get_iou(bA, bB):
    xA = max(bA[0], bB[0]);  yA = max(bA[1], bB[1])
    xB = min(bA[2], bB[2]);  yB = min(bA[3], bB[3])
    inter = max(0, xB-xA+1) * max(0, yB-yA+1)
    aA = (bA[2]-bA[0]+1) * (bA[3]-bA[1]+1)
    aB = (bB[2]-bB[0]+1) * (bB[3]-bB[1]+1)
    return inter / float(aA + aB - inter + 1e-5)


def is_inside_rect(point, zone):
    if zone is None:
        return False
    x1, y1, x2, y2 = zone
    px, py = point
    return x1 <= px <= x2 and y1 <= py <= y2


def angle_between(v1, v2):
    n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
    if n1 < 1e-3 or n2 < 1e-3:
        return 180.0
    cos_a = np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
    return float(np.degrees(np.arccos(cos_a)))


def cooldown_ok(key):
    return time.time() - last_event_time[key] >= EVENT_COOLDOWN[key]


def mark_fired(key):
    last_event_time[key] = time.time()


# ==========================================
# MOUSE CALLBACK
# ==========================================
def mouse_callback(event, x, y, flags, param):
    global rect_zone, rect_start, dragging, drawing_mode
    if not drawing_mode:
        return
    if event == cv2.EVENT_LBUTTONDOWN:
        rect_start = (x, y)
        dragging   = True
        rect_zone  = None
    elif event == cv2.EVENT_MOUSEMOVE and dragging:
        rect_zone = (
            min(rect_start[0], x), min(rect_start[1], y),
            max(rect_start[0], x), max(rect_start[1], y)
        )
    elif event == cv2.EVENT_LBUTTONUP and dragging:
        dragging = False
        if rect_start:
            rect_zone = (
                min(rect_start[0], x), min(rect_start[1], y),
                max(rect_start[0], x), max(rect_start[1], y)
            )
            # Reject tiny accidental clicks
            if (rect_zone[2]-rect_zone[0]) < 20 or (rect_zone[3]-rect_zone[1]) < 20:
                rect_zone = None
            else:
                drawing_mode = False   # done drawing


# ==========================================
# SURVEILLANCE SYSTEM
# ==========================================

class SurveillanceSystem:
    VEHICLE_LABELS = {'car', 'bus', 'truck'}
    TRACKED_LABELS = {'person', 'car', 'motorcycle', 'bus', 'truck'}

    def __init__(self, source=0):
        self.model           = YOLO(MODEL_PATH)
        self.cap             = cv2.VideoCapture(source)
        self.frame_count     = 0
        self.tracked_objects = {}
        self.next_obj_id     = 0
        self._active_alert   = None
        self._alert_until    = 0.0
        self._collapse_count = {}   # obj_id -> consecutive collapsed frames

    # MAIN LOOP
    def process(self):
        WIN = "SMART AI SURVEILLANCE"
        cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
        cv2.setWindowProperty(WIN, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)
        cv2.setMouseCallback(WIN, mouse_callback)

        while self.cap.isOpened():
            ret, frame = self.cap.read()
            if not ret:
                break

            self.frame_count += 1
            if self.frame_count % FRAME_SKIP != 0:
                continue

            # YOLO inference
            results = self.model(frame, verbose=False, conf=DETECTION_CONF)[0]

            detections = []
            for box in results.boxes:
                label = self.model.names[int(box.cls[0])]
                if label not in self.TRACKED_LABELS:
                    continue
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                cx, cy = (x1+x2)//2, (y1+y2)//2
                detections.append({'box':(x1,y1,x2,y2), 'label':label, 'center':(cx,cy)})

            self.update_tracks(detections)
            triggered = self.analyze_events()
            self.update_active_alert(triggered)

            # Draw bounding boxes
            for oid, obj in self.tracked_objects.items():
                x1,y1,x2,y2 = obj['box']
                cv2.rectangle(frame, (x1,y1), (x2,y2), (0,200,80), 2)
                cv2.putText(frame, f"{obj['label']}#{oid}", (x1, y1-7),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0,200,80), 1, cv2.LINE_AA)

            self.draw_zone(frame)
            self.draw_alert_overlay(frame)
            self.draw_status_bar(frame)

            cv2.imshow(WIN, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
            elif key in (ord('r'), ord('R')):
                self.enable_drawing()
            elif key in (ord('c'), ord('C')):
                self.clear_zone()

        self.cap.release()
        cv2.destroyAllWindows()

    # ZONE CONTROLS
    def enable_drawing(self):
        global drawing_mode, rect_zone, rect_start, dragging
        drawing_mode = True
        rect_zone    = None
        rect_start   = None
        dragging     = False

    def clear_zone(self):
        global rect_zone, drawing_mode, dragging
        rect_zone    = None
        drawing_mode = False
        dragging     = False

    def draw_zone(self, frame):
        global drawing_mode, rect_zone
        h, w = frame.shape[:2]

        if drawing_mode and rect_zone is None:
            # Instruction hint
            overlay = frame.copy()
            cv2.rectangle(overlay, (0, h-40), (w, h), (20,20,20), -1)
            cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
            cv2.putText(frame,
                "DRAW MODE: Click and drag to define restricted rectangle  |  ESC = cancel",
                (10, h-12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,220,255), 1, cv2.LINE_AA)

        if rect_zone is not None:
            x1, y1, x2, y2 = rect_zone

            # Semi-transparent red fill
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1,y1), (x2,y2), (0,0,180), -1)
            cv2.addWeighted(overlay, 0.18, frame, 0.82, 0, frame)

            # Border
            cv2.rectangle(frame, (x1,y1), (x2,y2), (0,0,255), 2)

            # "RESTRICTED AREA" banner above the rectangle
            label = "RESTRICTED AREA"
            font  = cv2.FONT_HERSHEY_DUPLEX
            fscale, thick = 0.55, 1
            (tw, th), _ = cv2.getTextSize(label, font, fscale, thick)
            bx1 = x1
            by1 = max(0, y1 - th - 10)
            bx2 = x1 + tw + 12
            by2 = y1
            cv2.rectangle(frame, (bx1, by1), (bx2, by2), (0,0,220), -1)
            cv2.putText(frame, label, (bx1+6, by2-4),
                        font, fscale, (255,255,255), thick, cv2.LINE_AA)

    # TRACKING
    def update_tracks(self, detections):
        new_tracked = {}
        used_ids    = set()

        for det in detections:
            best_dist, best_id = 80, None
            for oid, obj in self.tracked_objects.items():
                if oid in used_ids:
                    continue
                d = float(np.linalg.norm(
                    np.array(det['center']) - np.array(obj['center'])
                ))
                if d < best_dist:
                    best_dist, best_id = d, oid

            if best_id is not None:
                used_ids.add(best_id)
                history = self.tracked_objects[best_id]['history']
                history.append(det['center'])
                if len(history) > SMOOTHING_FRAMES:
                    history.pop(0)
                speed = float(np.linalg.norm(
                    np.array(history[-1]) - np.array(history[-2])
                )) if len(history) >= 2 else 0.0
                velocity = (np.array(history[-1], float) - np.array(history[-2], float)
                            ) if len(history) >= 2 else np.zeros(2)
                new_tracked[best_id] = {
                    'box': det['box'], 'label': det['label'],
                    'center': det['center'], 'history': history,
                    'speed': speed, 'velocity': velocity,
                }
            else:
                nid = self.next_obj_id
                self.next_obj_id += 1
                new_tracked[nid] = {
                    'box': det['box'], 'label': det['label'],
                    'center': det['center'], 'history': [det['center']],
                    'speed': 0.0, 'velocity': np.zeros(2),
                }

        for oid in list(self._collapse_count):
            if oid not in new_tracked:
                del self._collapse_count[oid]

        self.tracked_objects = new_tracked

    # EVENT ANALYSIS
    def analyze_events(self):
        triggered = set()
        ids = list(self.tracked_objects.keys())

        for i, oid1 in enumerate(ids):
            obj1 = self.tracked_objects[oid1]

            # 1. INTRUSION
            if (rect_zone is not None
                    and obj1['label'] == 'person'
                    and is_inside_rect(obj1['center'], rect_zone)
                    and cooldown_ok("INTRUSION")):
                triggered.add("INTRUSION")

            # 2. COLLAPSE
            if obj1['label'] == 'person':
                bx1,by1,bx2,by2 = obj1['box']
                w = bx2-bx1;  h = max(1, by2-by1)
                if (w/h) > COLLAPSE_ASPECT_RATIO and obj1['speed'] < COLLAPSE_MAX_SPEED:
                    self._collapse_count[oid1] = self._collapse_count.get(oid1,0) + 1
                else:
                    self._collapse_count[oid1] = 0
                if (self._collapse_count.get(oid1,0) >= COLLAPSE_MIN_FRAMES
                        and cooldown_ok("COLLAPSE")):
                    triggered.add("COLLAPSE")

            # Pairwise
            for oid2 in ids[i+1:]:
                obj2 = self.tracked_objects[oid2]
                dist = float(np.linalg.norm(
                    np.array(obj1['center']) - np.array(obj2['center'])
                ))
                iou = get_iou(obj1['box'], obj2['box'])

                # 3. ACCIDENT
                if (obj1['label'] in self.VEHICLE_LABELS
                        and obj2['label'] in self.VEHICLE_LABELS):
                    collision = (iou > ACCIDENT_IOU_MIN) or (dist < ACCIDENT_DIST_MAX)
                    moving    = (obj1['speed'] > ACCIDENT_MIN_SPEED
                                 or obj2['speed'] > ACCIDENT_MIN_SPEED)
                    if collision and moving and cooldown_ok("ACCIDENT"):
                        triggered.add("ACCIDENT")

                # 4. FIGHTING
                if obj1['label'] == 'person' and obj2['label'] == 'person':
                    if (dist < FIGHT_DIST_MAX
                            and (obj1['speed'] > FIGHT_MIN_SPEED
                                 or obj2['speed'] > FIGHT_MIN_SPEED)
                            and cooldown_ok("FIGHTING")):
                        triggered.add("FIGHTING")

                # 5. CHASE
                if obj1['label'] == 'person' and obj2['label'] == 'person':
                    both_fast = (obj1['speed'] > CHASE_MIN_SPEED
                                 and obj2['speed'] > CHASE_MIN_SPEED)
                    in_range  = FIGHT_DIST_MAX <= dist <= CHASE_DIST_MAX
                    parallel  = angle_between(obj1['velocity'], obj2['velocity']) < CHASE_ANGLE_MAX
                    if both_fast and in_range and parallel and cooldown_ok("CHASE"):
                        triggered.add("CHASE")

        return triggered

    # ALERT DISPATCH
    def update_active_alert(self, triggered):
        chosen = next((k for k in ALERT_PRIORITY if k in triggered), None)
        if chosen is None:
            return
        mark_fired(chosen)
        if chosen != self._active_alert or time.time() > self._alert_until:
            self._active_alert = chosen
            self._alert_until  = time.time() + ALERT_DISPLAY_SECS
            threading.Thread(target=play_siren, daemon=True).start()
            send_whatsapp_alert(ALERT_MESSAGES[chosen])

    # ALERT OVERLAY
    def draw_alert_overlay(self, frame):
        if self._active_alert is None or time.time() > self._alert_until:
            self._active_alert = None
            return
        h, w = frame.shape[:2]
        overlay = frame.copy()
        cv2.rectangle(overlay, (0,0), (w,58), (0,0,210), -1)
        cv2.addWeighted(overlay, 0.88, frame, 0.12, 0, frame)
        if int(time.time() * 2) % 2 == 0:   # blink
            cv2.putText(frame,
                f"!! ALERT: {ALERT_MESSAGES[self._active_alert].upper()} !!",
                (16, 38), cv2.FONT_HERSHEY_DUPLEX, 0.78,
                (255,255,255), 2, cv2.LINE_AA)
        remaining = max(0.0, self._alert_until - time.time())
        bar_w = int(w * remaining / ALERT_DISPLAY_SECS)
        cv2.rectangle(frame, (0,55), (bar_w,58), (0,255,80), -1)

    # STATUS BAR
    def draw_status_bar(self, frame):
        global drawing_mode, rect_zone
        h, w = frame.shape[:2]
        if drawing_mode:
            status = "[DRAW MODE]  Drag rectangle  |  [C] Cancel"
        elif rect_zone is not None:
            status = "Zone: ACTIVE  |  [C] Clear  |  [R] Redraw  |  [ESC] Quit"
        else:
            status = "[R] Draw Restricted Zone  |  [ESC] Quit"
        status += f"    |    Objects detected: {len(self.tracked_objects)}"
        overlay = frame.copy()
        cv2.rectangle(overlay, (0, h-28), (w, h), (15,15,15), -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        cv2.putText(frame, status, (10, h-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180,180,180), 1, cv2.LINE_AA)


# ==========================================
# ENTRY POINT
# ==========================================
if __name__ == "__main__":
    import sys
    source = sys.argv[1] if len(sys.argv) > 1 else 0
    system = SurveillanceSystem(source=source)
    system.process()