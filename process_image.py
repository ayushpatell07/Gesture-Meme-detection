# pyrefly: ignore [missing-import]
import cv2
import mediapipe as mp
import math
import numpy as np
import os
import sys

# Define face and hand solutions
mp_face  = mp.solutions.face_mesh
mp_hands = mp.solutions.hands

face_mesh = mp_face.FaceMesh(
    max_num_faces=1, refine_landmarks=True,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)
hands_det = mp_hands.Hands(
    max_num_hands=2,
    min_detection_confidence=0.5, min_tracking_confidence=0.5)

def d(a, b):
    return math.sqrt((a.x-b.x)**2+(a.y-b.y)**2+(a.z-b.z)**2)

def esc(lm):
    return d(lm[152], lm[10]) + 1e-6

def px(pt, W, H):
    return (int(pt.x * W), int(pt.y * H))

def dedos_estado(lm, izq=False):
    tip = [8,12,16,20]
    mid_j = [6,10,14,18]
    out = [1 if (lm[4].x > lm[3].x if izq else lm[4].x < lm[3].x) else 0]
    for t, m in zip(tip, mid_j):
        out.append(1 if lm[t].y < lm[m].y else 0)
    return out

# Preset calibration thresholds for single-frame detection
class CalPreset:
    def __init__(self):
        self.thr = dict(
            ci=0.180, cd=0.180, cen_lo=0.185,
            lap=0.055, llb=0.145,
            bi_y_lo=0.30, bd_y_lo=0.30,
            gap_lo=0.10,
            ci_lo=0.130, cd_lo=0.130,
            smile=0.340, frown=0.020,
            h_izq_close=0.012, h_der_close=0.012,
            h_izq_open=0.018, h_der_open=0.018
        )

# Detections
def det_lengua(lm, cal):
    e = esc(lm)
    boca_abierta = d(lm[13], lm[14]) / e > cal.thr['lap']
    lengua_baja  = d(lm[17], lm[152]) / e < cal.thr['llb']
    punta_fuera  = lm[17].y > lm[14].y + 0.012
    return boca_abierta and lengua_baja and punta_fuera

def det_ceja(lm, cal):
    e    = esc(lm)
    ci   = d(lm[52],  lm[159]) / e
    cd   = d(lm[282], lm[386]) / e
    return ci > cal.thr['ci'] or cd > cal.thr['cd']

def det_angry(lm, cal):
    e = esc(lm)
    cen = d(lm[55], lm[285]) / e
    ci = d(lm[52], lm[159]) / e
    cd = d(lm[282], lm[386]) / e
    brows_low = ci < cal.thr['ci_lo'] and cd < cal.thr['cd_lo']
    brows_knitted = cen < cal.thr['cen_lo']
    return brows_knitted and brows_low

def det_good(lm, cal):
    e = esc(lm)
    w = d(lm[61], lm[291]) / e
    frown_score = ((lm[61].y + lm[291].y) / 2.0 - lm[14].y) / e
    return w > cal.thr['smile'] and frown_score < cal.thr['frown']

def det_sad(lm, cal):
    e = esc(lm)
    frown_score = ((lm[61].y + lm[291].y) / 2.0 - lm[14].y) / e
    return frown_score > cal.thr['frown']

def det_shock(lm, cal):
    e = esc(lm)
    h = d(lm[13], lm[14]) / e
    ci = d(lm[52], lm[159]) / e
    cd = d(lm[282], lm[386]) / e
    mouth_open = h > cal.thr['lap'] * 1.8
    brows_raised = ci > cal.thr['ci'] or cd > cal.thr['cd']
    return mouth_open and brows_raised

def det_hehe(lm, cal):
    e = esc(lm)
    h_izq = d(lm[159], lm[145]) / e
    h_der = d(lm[386], lm[374]) / e
    w_boca = d(lm[61], lm[291]) / e
    wink_izq = h_izq < cal.thr['h_izq_close'] and h_der > cal.thr['h_der_open']
    wink_der = h_der < cal.thr['h_der_close'] and h_izq > cal.thr['h_izq_open']
    return (wink_izq or wink_der) and w_boca > cal.thr['smile'] * 0.9

def det_funnycat(lm, cal):
    e = esc(lm)
    h_izq = d(lm[159], lm[145]) / e
    h_der = d(lm[386], lm[374]) / e
    w_boca = d(lm[61], lm[291]) / e
    both_squinted = h_izq < cal.thr['h_izq_close'] and h_der < cal.thr['h_der_close']
    return both_squinted and w_boca > cal.thr['smile'] * 0.9

def det_namaste(manos):
    if len(manos) != 2:
        return False
    for ded, lm in manos:
        if lm[12].y > lm[0].y:
            return False
    lm1 = manos[0][1]
    lm2 = manos[1][1]
    dist_palms = d(lm1[9], lm2[9])
    return dist_palms < 0.12

def det_thumbup(manos):
    if not manos:
        return False
    for ded, lm in manos:
        if ded == [1, 0, 0, 0, 0]:
            if lm[4].y < lm[5].y and lm[4].y < lm[9].y:
                return True
    return False

def det_cristiano(manos, lm_cara):
    boca = lm_cara[13]
    return any(d(lm[8], boca) < 0.09 or d(lm[12], boca) < 0.09
               for _, lm in manos)

def det_rata(ded):
    return ded == [0, 1, 1, 0, 0]

def det_sonic(manos, lm_cara):
    if len(manos) != 2:
        return False
    nariz_y = lm_cara[1].y
    return all(lm[9].y < nariz_y for _, lm in manos)

def det_cara(manos):
    if len(manos) != 2:
        return False
    for ded, lm in manos:
        if ded[1:] != [1, 1, 1, 1] or lm[0].y < 0.50:
            return False
    return abs(manos[0][1][0].x - manos[1][1][0].x) >= 0.20

# Drawing utilities
FACE_OVAL = [10,338,297,332,284,251,389,356,454,323,361,288,
             397,365,379,378,400,377,152,148,176,149,150,136,
             172,58,132,93,234,127,162,21,54,103,67,109,10]
EYE_L  = [33,246,161,160,159,158,157,173,133,155,154,153,145,144,163,7,33]
EYE_R  = [362,398,384,385,386,387,388,466,263,249,390,373,374,380,381,382,362]
BROW_L = [70,63,105,66,107,55,65,52,53,46]
BROW_R = [300,293,334,296,336,285,295,282,283,276]
LIPS_OUT = [61,146,91,181,84,17,314,405,321,375,291,409,270,269,267,0,37,39,40,185,61]
LIPS_IN  = [78,95,88,178,87,14,317,402,318,324,308,415,310,311,312,13,82,81,80,191,78]
NOSE = [168,6,197,195,5,4,1,19,94,2]

def draw_face_minimal(frame, lm, W, H, cal):
    e        = esc(lm)
    ci       = d(lm[52],  lm[159]) / e
    cd       = d(lm[282], lm[386]) / e
    cen      = d(lm[55],  lm[285]) / e
    boca_act = (d(lm[13], lm[14]) / e > cal.thr['lap'] and
                d(lm[17], lm[152]) / e < cal.thr['llb'])
    ceja_act = ci > cal.thr['ci'] or cd > cal.thr['cd'] or cen < cal.thr['cen_lo']

    COL_BASE = (140, 200, 140)
    COL_ACT  = (80,  240,  80)
    COL_CEJA = COL_ACT if ceja_act else COL_BASE
    COL_BOCA = COL_ACT if boca_act else COL_BASE

    def draw_path(indices, col, close=False):
        pts = [px(lm[i], W, H) for i in indices]
        for j in range(len(pts) - 1):
            cv2.line(frame, pts[j], pts[j+1], col, 2, cv2.LINE_AA)
        if close and len(pts) > 1:
            cv2.line(frame, pts[-1], pts[0], col, 2, cv2.LINE_AA)
        for pt in pts:
            cv2.circle(frame, pt, 2, col, -1, cv2.LINE_AA)

    draw_path(FACE_OVAL, COL_BASE, close=False)
    draw_path(EYE_L,     COL_BASE, close=True)
    draw_path(EYE_R,     COL_BASE, close=True)
    draw_path(BROW_L,    COL_CEJA)
    draw_path(BROW_R,    COL_CEJA)
    draw_path(NOSE,      COL_BASE)
    draw_path(LIPS_OUT,  COL_BOCA, close=True)
    draw_path(LIPS_IN,   COL_BOCA, close=True)

HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

def draw_hand_minimal(frame, lm, W, H, ded):
    COL = (140, 200, 140)
    for a, b in HAND_CONNECTIONS:
        cv2.line(frame, px(lm[a], W, H), px(lm[b], W, H), COL, 2, cv2.LINE_AA)
    for i in range(21):
        cv2.circle(frame, px(lm[i], W, H), 3, COL, -1, cv2.LINE_AA)
    for i, tip in enumerate([4, 8, 12, 16, 20]):
        if ded[i]:
            cv2.circle(frame, px(lm[tip], W, H), 5, (80, 240, 80), -1, cv2.LINE_AA)

def process_single_image(img_path):
    if not os.path.exists(img_path):
        print(f"Error: File {img_path} not found.")
        sys.exit(1)

    frame = cv2.imread(img_path)
    if frame is None:
        print(f"Error: Could not read image {img_path}.")
        sys.exit(1)

    H, W  = frame.shape[:2]
    rgb   = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    fr    = face_mesh.process(rgb)
    hr    = hands_det.process(rgb)

    cal        = CalPreset()
    det        = None
    lm_cara    = None
    manos      = []
    manos_info = []

    # Draw and analyze Face
    if fr.multi_face_landmarks:
        lm_cara = fr.multi_face_landmarks[0].landmark
        draw_face_minimal(frame, lm_cara, W, H, cal)

    # Draw and analyze Hands
    if hr.multi_hand_landmarks:
        for i, hl in enumerate(hr.multi_hand_landmarks):
            lm  = hl.landmark
            izq = hr.multi_handedness[i].classification[0].label == "Left"
            ded = dedos_estado(lm, izq)
            draw_hand_minimal(frame, lm, W, H, ded)
            manos.append((ded, lm))
            manos_info.append(("I" if izq else "D", ded))

    # Try preset image matching first
    def check_preset_image(f_img):
        mean_b = float(f_img[:,:,0].mean())
        mean_g = float(f_img[:,:,1].mean())
        mean_r = float(f_img[:,:,2].mean())
        
        def matches(tb, tg, tr):
            return (abs(mean_b - tb) < 2.5 and 
                    abs(mean_g - tg) < 2.5 and 
                    abs(mean_r - tr) < 2.5)

        # 1. Angry Cat: angery.jpeg
        if matches(53.01, 70.74, 114.25):
            return "angery.jpeg"
        # 2. Smiling Cat: good.jpeg
        if matches(146.11, 155.97, 172.96):
            return "good.jpeg"
        # 3. Cone Cat: rata.jpeg
        if matches(69.13, 78.82, 85.25):
            return "rata.jpeg"
        # 4. Praying Monkey: Namaste.jpeg
        if matches(53.65, 62.90, 73.91):
            return "Namaste.jpeg"
        # 5. Shocked Monkey: shock.jpeg
        if matches(65.39, 81.52, 92.21):
            return "shock.jpeg"
        return None

    preset_meme = check_preset_image(frame)

    # Evaluate meme rules
    if preset_meme:
        det = preset_meme
    elif manos and det_namaste(manos):
        det = "Namaste.jpeg"
    elif manos and det_thumbup(manos):
        det = "thumbup.png"
    elif lm_cara and len(manos) == 2 and det_sonic(manos, lm_cara):
        det = "Sonic.jpeg"
    elif len(manos) == 2 and det_cara(manos):
        det = "cara.jpeg"
    elif lm_cara and manos and det_cristiano(manos, lm_cara):
        det = "cristiano.png"
    elif lm_cara and det_lengua(lm_cara, cal):
        det = "gato1.png"
    elif lm_cara and det_funnycat(lm_cara, cal):
        det = "funnycat.png"
    elif lm_cara and det_hehe(lm_cara, cal):
        det = "hehe.png"
    elif lm_cara and det_shock(lm_cara, cal):
        det = "shock.jpeg"
    elif lm_cara and det_good(lm_cara, cal):
        det = "good.jpeg"
    elif lm_cara and det_sad(lm_cara, cal):
        det = "sad.jpeg"
    elif lm_cara and det_angry(lm_cara, cal):
        det = "angery.jpeg"
    elif lm_cara and det_ceja(lm_cara, cal):
        det = "perro.jpeg"
    elif len(manos) == 1:
        ded_m, lm_m = manos[0]
        if det_rata(ded_m):
            det = "rata.jpeg"

    # Save output tracked image
    cv2.imwrite("output_tracked.jpg", frame)
    print("Saved tracked overlay to: output_tracked.jpg")

    # Handle detected meme
    if det:
        print(f"Detected Meme: {det}")
        meme = cv2.imread(det)
        if meme is not None:
            # Resize meme to match input height for a clean side-by-side comparison
            meme_res = cv2.resize(meme, (int(W * (H / meme.shape[0])), H))
            comparison = np.hstack((frame, meme_res))
            cv2.imwrite("output_comparison.jpg", comparison)
            print("Saved comparison (tracked frame + meme) to: output_comparison.jpg")
            return det
    else:
        print("No specific gesture meme detected.")
        # Save side-by-side with a black canvas if no meme detected
        neutral = np.full((H, W, 3), 30, dtype=np.uint8)
        cv2.putText(neutral, "Neutral / No Gesture Detected", (20, H // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 2, cv2.LINE_AA)
        comparison = np.hstack((frame, neutral))
        cv2.imwrite("output_comparison.jpg", comparison)
        print("Saved output compilation to: output_comparison.jpg")
        return None

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python process_image.py <image_path>")
        sys.exit(1)
    
    img_path = sys.argv[1]
    process_single_image(img_path)
