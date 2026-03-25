import cv2
import numpy as np
from ultralytics import YOLO
import time
import webbrowser
import pyautogui
import threading
import queue
import os
from datetime import datetime
from collections import deque
import urllib.parse

# ══════════════════════════════════════════════════════════════════════════════
# 1. CONFIGURATION & USER INPUT
# ══════════════════════════════════════════════════════════════════════════════
VIDEO_PATH = r"C:\Users\Gaddam Anushka\Downloads\Robotics projectzip (1)\Robotics project\Cam1.mp4"

print("\033[96m" + "═"*55)
print("   🎯  AI SURVEILLANCE — WHATSAPP ALERT SYSTEM  🎯")
print("═"*55 + "\033[0m")
USER_PHONE = input("\033[93m📱 Enter Phone (+country code, e.g. +919876543210): \033[0m").strip()

ZONE_PCT = [0.05, 0.05, 0.45, 0.50]

# ══════════════════════════════════════════════════════════════════════════════
# 2. DESIGN TOKENS  (change colours here only)
# ══════════════════════════════════════════════════════════════════════════════
# All colours are BGR
C_ACCENT   = (0,   215, 255)   # gold-yellow  — header / titles
C_GREEN    = (0,   230, 100)   # lime-green   — normal person box
C_RED      = (30,  30,  220)   # vivid red    — alerts / danger
C_ORANGE   = (0,   140, 255)   # amber        — zone border
C_PURPLE   = (220, 80,  180)   # violet       — restricted flash
C_CYAN     = (255, 210, 0  )   # cyan         — IDs / info
C_WHITE    = (240, 240, 240)
C_DARK     = (18,  18,  18 )   # near-black panel background
C_PANEL    = (28,  28,  38 )   # panel background

FONT       = cv2.FONT_HERSHEY_DUPLEX
FONT_SM    = cv2.FONT_HERSHEY_SIMPLEX

# Event type → colour mapping
EVT_COLOR  = {
    "FALL":       (50,  50,  255),
    "FIGHT":      (30,  30,  220),
    "INTRUSION":  (0,   80,  255),
}

# ══════════════════════════════════════════════════════════════════════════════
# 3. DRAWING UTILITIES
# ══════════════════════════════════════════════════════════════════════════════

def alpha_rect(img, x1, y1, x2, y2, color, alpha=0.55, radius=0):
    """Filled semi-transparent rectangle, optionally rounded."""
    sub   = img[y1:y2, x1:x2]
    rect  = np.full(sub.shape, color, dtype=np.uint8)
    blended = cv2.addWeighted(rect, alpha, sub, 1 - alpha, 0)
    img[y1:y2, x1:x2] = blended


def rounded_rect(img, x1, y1, x2, y2, color, thickness=2, r=10):
    """Draw a rectangle with rounded corners."""
    cv2.line(img,  (x1+r, y1), (x2-r, y1), color, thickness)
    cv2.line(img,  (x1+r, y2), (x2-r, y2), color, thickness)
    cv2.line(img,  (x1, y1+r), (x1, y2-r), color, thickness)
    cv2.line(img,  (x2, y1+r), (x2, y2-r), color, thickness)
    cv2.ellipse(img, (x1+r, y1+r), (r,r), 180, 0, 90,  color, thickness)
    cv2.ellipse(img, (x2-r, y1+r), (r,r), 270, 0, 90,  color, thickness)
    cv2.ellipse(img, (x1+r, y2-r), (r,r),  90, 0, 90,  color, thickness)
    cv2.ellipse(img, (x2-r, y2-r), (r,r),   0, 0, 90,  color, thickness)


def draw_corner_box(img, x1, y1, x2, y2, color, thickness=2, length=18):
    """Draw only the four corner L-shapes of a bounding box."""
    for (px, py, dx, dy) in [
        (x1, y1,  1,  1),
        (x2, y1, -1,  1),
        (x1, y2,  1, -1),
        (x2, y2, -1, -1),
    ]:
        cv2.line(img, (px, py), (px + dx*length, py),          color, thickness)
        cv2.line(img, (px, py), (px,             py + dy*length), color, thickness)


def put_text_shadow(img, text, org, font, scale, color, thickness=1):
    """Text with a dark drop-shadow for readability."""
    cv2.putText(img, text, (org[0]+1, org[1]+1), font, scale, (0,0,0), thickness+1, cv2.LINE_AA)
    cv2.putText(img, text, org,                  font, scale, color,   thickness,   cv2.LINE_AA)


def draw_label_pill(img, text, x, y, bg_color, txt_color=C_WHITE, scale=0.45, pad=5):
    """Draw a filled pill-shaped label."""
    (tw, th), _ = cv2.getTextSize(text, FONT_SM, scale, 1)
    x2, y2 = x + tw + pad*2, y + th + pad*2
    alpha_rect(img, x, y, x2, y2, bg_color, alpha=0.85)
    rounded_rect(img, x, y, x2, y2, bg_color, thickness=1, r=4)
    cv2.putText(img, text, (x+pad, y+th+pad-1), FONT_SM, scale, txt_color, 1, cv2.LINE_AA)
    return x2, y2


def animated_border(img, frame_no, color, thickness=3):
    """Flashing red border when an alert is active."""
    if (frame_no // 6) % 2 == 0:
        h, w = img.shape[:2]
        cv2.rectangle(img, (0, 0), (w-1, h-1), color, thickness)


# ══════════════════════════════════════════════════════════════════════════════
# 4. HUD COMPONENTS
# ══════════════════════════════════════════════════════════════════════════════

class HUD:
    """All on-screen overlay elements."""

    def __init__(self, W, H):
        self.W = W
        self.H = H
        self.alert_log   = deque(maxlen=4)     # recent alert strings
        self.alert_flash = 0                   # frames remaining for flash
        self.frame_no    = 0
        self.fps         = 0.0
        self.people_count= 0
        self.total_alerts= 0
        self.start_time  = time.time()
        self._fps_buf    = deque(maxlen=20)
        self._t_prev     = time.time()

    def tick(self, people_count):
        self.frame_no    += 1
        now               = time.time()
        self._fps_buf.append(1.0 / max(now - self._t_prev, 1e-6))
        self._t_prev      = now
        self.fps          = sum(self._fps_buf) / len(self._fps_buf)
        self.people_count = people_count
        if self.alert_flash > 0:
            self.alert_flash -= 1

    def add_alert(self, msg, evt_type=""):
        ts = datetime.now().strftime("%H:%M:%S")
        self.alert_log.appendleft(f"[{ts}] {msg}")
        self.total_alerts += 1
        self.alert_flash   = 40

    # ── Top header bar ─────────────────────────────────────────────────────
    def draw_header(self, img):
        W = self.W
        alpha_rect(img, 0, 0, W, 48, C_PANEL, alpha=0.82)
        cv2.line(img, (0, 48), (W, 48), C_ACCENT, 1)

        # Logo text
        put_text_shadow(img, "AI SURVEILLANCE", (14, 32), FONT, 0.70, C_ACCENT, 1)

        # Live badge
        badge_x = 230
        alpha_rect(img, badge_x, 10, badge_x+52, 38, (30,120,30), alpha=0.90)
        rounded_rect(img, badge_x, 10, badge_x+52, 38, (0,220,80), thickness=1, r=5)
        put_text_shadow(img, "● LIVE", (badge_x+6, 30), FONT_SM, 0.44, (100,255,100), 1)

        # Stats strip on right
        elapsed = int(time.time() - self.start_time)
        hh, mm, ss = elapsed//3600, (elapsed%3600)//60, elapsed%60
        stats = [
            (f"FPS  {self.fps:5.1f}", C_WHITE),
            (f"PPL  {self.people_count:3d}",  C_GREEN),
            (f"ALRT {self.total_alerts:3d}",  C_RED if self.total_alerts else C_WHITE),
            (f"{hh:02d}:{mm:02d}:{ss:02d}",  C_CYAN),
        ]
        rx = W - 14
        for txt, col in reversed(stats):
            (tw, _), _ = cv2.getTextSize(txt, FONT_SM, 0.46, 1)
            rx -= tw + 18
            put_text_shadow(img, txt, (rx, 31), FONT_SM, 0.46, col, 1)
            cv2.line(img, (rx - 9, 14), (rx - 9, 36), (80,80,80), 1)

    # ── Bottom status bar ──────────────────────────────────────────────────
    def draw_footer(self, img):
        W, H = self.W, self.H
        alpha_rect(img, 0, H-36, W, H, C_PANEL, alpha=0.82)
        cv2.line(img, (0, H-36), (W, H-36), C_ACCENT, 1)
        ts = datetime.now().strftime("%A, %d %b %Y   %I:%M:%S %p")
        put_text_shadow(img, ts, (14, H-12), FONT_SM, 0.44, (160,160,160), 1)
        status_txt = "● MONITORING ACTIVE"
        (tw, _), _ = cv2.getTextSize(status_txt, FONT_SM, 0.44, 1)
        put_text_shadow(img, status_txt, (W - tw - 14, H-12), FONT_SM, 0.44, (80,220,80), 1)

    # ── Right-side alert log panel ─────────────────────────────────────────
    def draw_alert_panel(self, img):
        if not self.alert_log:
            return
        W, H = self.W, self.H
        pw, ph = 300, min(len(self.alert_log)*40 + 44, H - 100)
        px1 = W - pw - 10
        py1 = 58
        px2 = W - 10
        py2 = py1 + ph

        alpha_rect(img, px1, py1, px2, py2, C_PANEL, alpha=0.82)
        rounded_rect(img, px1, py1, px2, py2, C_ACCENT, thickness=1, r=6)

        # Title
        put_text_shadow(img, "⚠  RECENT ALERTS", (px1+10, py1+22), FONT_SM, 0.46, C_ACCENT, 1)
        cv2.line(img, (px1+6, py1+30), (px2-6, py1+30), (80,80,60), 1)

        for i, entry in enumerate(self.alert_log):
            ty = py1 + 50 + i*38
            if ty + 30 > py2:
                break
            # Row background alternating
            row_col = (35,35,50) if i%2==0 else (28,28,42)
            alpha_rect(img, px1+4, ty-16, px2-4, ty+18, row_col, alpha=0.70)
            # Coloured left bar
            ev_col = C_RED if any(k in entry for k in ["FALL","FIGHT","VIOLENCE"]) else C_ORANGE
            cv2.rectangle(img, (px1+4, ty-16), (px1+7, ty+18), ev_col, -1)
            put_text_shadow(img, entry[:36], (px1+14, ty+4), FONT_SM, 0.36, C_WHITE, 1)

    # ── Mini people counter badge ──────────────────────────────────────────
    def draw_counter_badge(self, img):
        bx, by = 14, 58
        bw, bh = 110, 54
        alpha_rect(img, bx, by, bx+bw, by+bh, C_PANEL, alpha=0.80)
        rounded_rect(img, bx, by, bx+bw, by+bh, C_GREEN, thickness=1, r=6)
        put_text_shadow(img, "PEOPLE", (bx+10, by+20), FONT_SM, 0.40, (140,200,140), 1)
        put_text_shadow(img, str(self.people_count), (bx+22, by+46), FONT, 0.90, C_GREEN, 2)

    # ── Flash overlay when alert fires ────────────────────────────────────
    def draw_flash(self, img):
        if self.alert_flash > 20:
            animated_border(img, self.frame_no, C_RED, thickness=5)
            # Big centred alert text
            txt = "!!! ALERT DETECTED !!!"
            (tw, th), _ = cv2.getTextSize(txt, FONT, 0.90, 2)
            cx = (self.W - tw) // 2
            cy = self.H // 2
            alpha_rect(img, cx-16, cy-th-10, cx+tw+16, cy+14, (0,0,160), alpha=0.70)
            put_text_shadow(img, txt, (cx, cy), FONT, 0.90, (80,80,255), 2)

    def draw_all(self, img, people_count):
        self.tick(people_count)
        self.draw_header(img)
        self.draw_footer(img)
        self.draw_counter_badge(img)
        self.draw_alert_panel(img)
        self.draw_flash(img)


# ══════════════════════════════════════════════════════════════════════════════
# 5. WHATSAPP SENDER  (unchanged logic)
# ══════════════════════════════════════════════════════════════════════════════
whatsapp_queue = queue.Queue()

def whatsapp_worker():
    while True:
        msg = whatsapp_queue.get()
        if msg is None:
            break
        try:
            print(f"\033[93m[WHATSAPP] Sending alert...\033[0m")
            encoded_msg = urllib.parse.quote(msg)
            url = f"https://web.whatsapp.com/send?phone={USER_PHONE}&text={encoded_msg}"
            webbrowser.open(url)
            time.sleep(18)
            pyautogui.press('enter')
            print("\033[92m[WHATSAPP] Message sent!\033[0m")
            time.sleep(2)
        except Exception as e:
            print(f"\033[91m[WHATSAPP ERROR] {e}\033[0m")
        whatsapp_queue.task_done()
        time.sleep(5)

threading.Thread(target=whatsapp_worker, daemon=True).start()


# ══════════════════════════════════════════════════════════════════════════════
# 6. SURVEILLANCE ENGINE
# ══════════════════════════════════════════════════════════════════════════════

class IntelligentSurveillance:
    def __init__(self):
        print("\033[96m[AI] Loading YOLOv8 model...\033[0m")
        self.model          = YOLO('yolov8n.pt')
        self.memory         = {}
        self.last_alert_time= 0
        self.alert_cooldown = 20
        print("\033[92m[AI] Model loaded and ready!\033[0m\n")

    def trigger_alert(self, activity_desc, hud: HUD):
        now = time.time()
        if now - self.last_alert_time > self.alert_cooldown:
            timestamp = datetime.now().strftime("%I:%M:%S %p")
            alert_msg = (
                f"🚨 *AI SECURITY ALERT*\n"
                f"⚠️ *EVENT:* {activity_desc}\n"
                f"⏰ *TIME:* {timestamp}"
            )
            print(f"\033[91m\n[!!!] ALERT: {activity_desc} @ {timestamp}\033[0m")
            whatsapp_queue.put(alert_msg)
            hud.add_alert(activity_desc)
            self.last_alert_time = now

    def run(self):
        if not os.path.exists(VIDEO_PATH):
            print(f"\033[91m[ERROR] Video not found: {VIDEO_PATH}\033[0m")
            return

        cap   = cv2.VideoCapture(VIDEO_PATH)
        W, H  = int(cap.get(3)), int(cap.get(4))
        zx1   = int(ZONE_PCT[0]*W);  zy1 = int(ZONE_PCT[1]*H)
        zx2   = int(ZONE_PCT[2]*W);  zy2 = int(ZONE_PCT[3]*H)

        # Scale display to fit most screens
        DISP_W, DISP_H = 1024, 576

        hud = HUD(DISP_W, DISP_H)

        print("\033[96m[SYS] Monitoring started — press Q to quit\033[0m\n")

        while cap.isOpened():
            ret, frame = cap.read()
            if not ret:
                break

            if int(cap.get(cv2.CAP_PROP_POS_FRAMES)) % 4 != 0:
                continue

            results = self.model.track(frame, persist=True, verbose=False)[0]

            # ── Scale frame to display size ──────────────────────────────
            disp = cv2.resize(frame, (DISP_W, DISP_H))
            sx   = DISP_W / W
            sy   = DISP_H / H

            # ── Scale zone coordinates ───────────────────────────────────
            dzx1, dzy1 = int(zx1*sx), int(zy1*sy)
            dzx2, dzy2 = int(zx2*sx), int(zy2*sy)

            # ── Draw restricted zone (hatched + border) ──────────────────
            # Hatch fill
            zone_overlay = disp.copy()
            cv2.rectangle(zone_overlay, (dzx1,dzy1), (dzx2,dzy2), (0,0,80), -1)
            cv2.addWeighted(zone_overlay, 0.18, disp, 0.82, 0, disp)
            # Dashed-style border using short line segments
            dash, gap = 14, 6
            for x in range(dzx1, dzx2, dash+gap):
                cv2.line(disp,(x,dzy1),(min(x+dash,dzx2),dzy1),(0,80,255),2)
                cv2.line(disp,(x,dzy2),(min(x+dash,dzx2),dzy2),(0,80,255),2)
            for y in range(dzy1, dzy2, dash+gap):
                cv2.line(disp,(dzx1,y),(dzx1,min(y+dash,dzy2)),(0,80,255),2)
                cv2.line(disp,(dzx2,y),(dzx2,min(y+dash,dzy2)),(0,80,255),2)
            draw_label_pill(disp, "⛔ RESTRICTED ZONE", dzx1, dzy1-26,
                            (0,0,160), txt_color=(100,100,255), scale=0.44)

            people = []

            if results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy()
                ids   = results.boxes.id.cpu().numpy().astype(int)
                cls   = results.boxes.cls.cpu().numpy().astype(int)

                for i, obj_id in enumerate(ids):
                    x1,y1,x2,y2 = map(int, boxes[i])
                    # Scale to display
                    dx1 = int(x1*sx); dy1 = int(y1*sy)
                    dx2 = int(x2*sx); dy2 = int(y2*sy)
                    label = self.model.names[cls[i]]
                    cx, cy = (dx1+dx2)//2, (dy1+dy2)//2

                    in_zone = dzx1 <= cx <= dzx2 and dzy1 <= cy <= dzy2

                    # ── Colour logic ─────────────────────────────────────
                    if in_zone:
                        box_col = C_RED
                        self.trigger_alert(f"RESTRICTED ACCESS (ID:{obj_id})", hud)
                    else:
                        box_col = C_GREEN

                    # ── Fancy bounding box ───────────────────────────────
                    # Subtle fill
                    alpha_rect(disp, dx1, dy1, dx2, dy2,
                               box_col if in_zone else (30,30,30), alpha=0.10)
                    # Corner brackets
                    draw_corner_box(disp, dx1, dy1, dx2, dy2, box_col, thickness=2)

                    # ── ID + label pill ──────────────────────────────────
                    pill_txt = f"{label.upper()}  #{obj_id}"
                    draw_label_pill(disp, pill_txt, dx1, dy1-24,
                                    box_col, txt_color=C_WHITE, scale=0.40)

                    # ── Person-specific logic ────────────────────────────
                    if label == 'person':
                        h_box = max(1, dy2-dy1)
                        w_box = max(1, dx2-dx1)
                        if obj_id not in self.memory:
                            self.memory[obj_id] = deque(maxlen=10)
                        self.memory[obj_id].append((cx, cy))

                        speed = 0
                        if len(self.memory[obj_id]) > 1:
                            p1 = self.memory[obj_id][-1]
                            p2 = self.memory[obj_id][-2]
                            speed = np.sqrt((p1[0]-p2[0])**2+(p1[1]-p2[1])**2)

                        people.append({'id':obj_id,'pos':(cx,cy),'speed':speed,
                                       'box':(dx1,dy1,dx2,dy2)})

                        # Speed indicator bar (small bar below bbox)
                        bar_max = 60
                        bar_len = int(min(speed, bar_max) / bar_max * (dx2-dx1))
                        bar_col = (0,80,255) if speed > 30 else (0,180,255) if speed>15 else C_GREEN
                        cv2.rectangle(disp,(dx1,dy2+2),(dx1+bar_len,dy2+5), bar_col,-1)
                        cv2.rectangle(disp,(dx1,dy2+2),(dx2,dy2+5),(60,60,60),1)

                        # Draw motion trail
                        pts = list(self.memory[obj_id])
                        for k in range(1, len(pts)):
                            alpha_t = k / len(pts)
                            tc = tuple(int(v*alpha_t) for v in C_CYAN)
                            cv2.line(disp, pts[k-1], pts[k], tc, 1, cv2.LINE_AA)

                        # Fall detection
                        if h_box / w_box < 0.8 and speed > 5:
                            self.trigger_alert(f"FALL DETECTED (ID:{obj_id})", hud)
                            # Big warning overlay on bbox
                            alpha_rect(disp, dx1, dy1, dx2, dy2, (0,0,200), alpha=0.30)
                            draw_corner_box(disp,dx1,dy1,dx2,dy2,(0,0,255),thickness=3)
                            put_text_shadow(disp,"FALL",(cx-18,cy+8),FONT,0.65,(80,80,255),2)

                # ── Fight detection ──────────────────────────────────────
                for pi in range(len(people)):
                    for pj in range(pi+1, len(people)):
                        pa, pb = people[pi], people[pj]
                        dist   = np.sqrt((pa['pos'][0]-pb['pos'][0])**2 +
                                         (pa['pos'][1]-pb['pos'][1])**2)
                        if dist < 80 and (pa['speed'] > 12 or pb['speed'] > 12):
                            self.trigger_alert(
                                f"VIOLENCE/FIGHT (IDs {pa['id']},{pb['id']})", hud)
                            # Draw connection line between fighters
                            cv2.line(disp, pa['pos'], pb['pos'], C_RED, 2, cv2.LINE_AA)
                            # Pulse circle at midpoint
                            mid = ((pa['pos'][0]+pb['pos'][0])//2,
                                   (pa['pos'][1]+pb['pos'][1])//2)
                            cv2.circle(disp, mid, 22, C_RED, 2)
                            put_text_shadow(disp,"FIGHT",
                                            (mid[0]-22, mid[1]-28),FONT,0.55,(80,80,255),1)

            # ── HUD overlay ──────────────────────────────────────────────
            hud.draw_all(disp, len(people))

            cv2.imshow("🎯 AI Surveillance System", disp)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        cap.release()
        cv2.destroyAllWindows()
        print("\033[96m[SYS] Surveillance ended.\033[0m")


# ══════════════════════════════════════════════════════════════════════════════
# 7. ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    system = IntelligentSurveillance()
    system.run()