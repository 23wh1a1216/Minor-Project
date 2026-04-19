"""
app.py — Handwriting Feedback App  (v4.2 — Final)
Fixes:
  1. Script detection works BOTH ways (Telugu in English mode AND English in Telugu mode).
     Uses horizontal-stroke ratio + solidity — works at any image resolution.
  2. Line counting fixed — horizontal-only morphological smear (no vertical dilation
     that was merging adjacent lines). Counts every written line correctly.
  3. Character counting fixed — adaptive thresholds based on estimated char height
     so count is correct at any resolution.
"""
import os, sys, base64, traceback
import cv2, numpy as np
from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS

_HERE        = os.path.dirname(os.path.abspath(__file__))
BASE         = os.path.dirname(_HERE)
FRONTEND_DIR = os.path.join(BASE, "frontend")
MODELS_DIR   = os.path.join(BASE, "models")

if not os.path.isdir(FRONTEND_DIR):
    print(f"WARNING: frontend/ not found at {FRONTEND_DIR}")

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
CORS(app)

# ── Optional: PyTorch CNN ─────────────────────────────────────────
try:
    import torch, torch.nn as nn, torch.nn.functional as F
    from torchvision import transforms
    from PIL import Image as PILImage
    TORCH_OK = True
except ImportError:
    TORCH_OK = False

try:
    import pytesseract
    TESS_OK = True
except ImportError:
    TESS_OK = False

# ── CNN architectures ─────────────────────────────────────────────
class EnglishCNN(nn.Module):
    def __init__(self, num_classes=47):
        super().__init__()
        self.conv1a=nn.Conv2d(1,32,3,padding=1);self.bn1a=nn.BatchNorm2d(32)
        self.conv1b=nn.Conv2d(32,32,3,padding=1);self.bn1b=nn.BatchNorm2d(32)
        self.pool1=nn.MaxPool2d(2,2);self.drop1=nn.Dropout2d(0.25)
        self.conv2a=nn.Conv2d(32,64,3,padding=1);self.bn2a=nn.BatchNorm2d(64)
        self.conv2b=nn.Conv2d(64,64,3,padding=1);self.bn2b=nn.BatchNorm2d(64)
        self.pool2=nn.MaxPool2d(2,2);self.drop2=nn.Dropout2d(0.25)
        self.conv3a=nn.Conv2d(64,128,3,padding=1);self.bn3a=nn.BatchNorm2d(128)
        self.conv3b=nn.Conv2d(128,128,3,padding=1);self.bn3b=nn.BatchNorm2d(128)
        self.pool3=nn.MaxPool2d(2,2);self.drop3=nn.Dropout2d(0.25)
        self.fc1=nn.Linear(128*4*4,256);self.bn_fc=nn.BatchNorm1d(256)
        self.drop_fc=nn.Dropout(0.5);self.fc2=nn.Linear(256,num_classes)
    def forward(self,x):
        x=F.relu(self.bn1a(self.conv1a(x)));x=F.relu(self.bn1b(self.conv1b(x)));x=self.drop1(self.pool1(x))
        x=F.relu(self.bn2a(self.conv2a(x)));x=F.relu(self.bn2b(self.conv2b(x)));x=self.drop2(self.pool2(x))
        x=F.relu(self.bn3a(self.conv3a(x)));x=F.relu(self.bn3b(self.conv3b(x)));x=self.drop3(self.pool3(x))
        x=x.view(x.size(0),-1);x=F.relu(self.bn_fc(self.fc1(x)));x=self.drop_fc(x);return self.fc2(x)

class TeluguCNN(nn.Module):
    def __init__(self, num_classes=631):
        super().__init__()
        self.conv1a=nn.Conv2d(1,32,3,padding=1);self.bn1a=nn.BatchNorm2d(32)
        self.conv1b=nn.Conv2d(32,32,3,padding=1);self.bn1b=nn.BatchNorm2d(32)
        self.pool1=nn.MaxPool2d(2,2);self.drop1=nn.Dropout2d(0.25)
        self.conv2a=nn.Conv2d(32,64,3,padding=1);self.bn2a=nn.BatchNorm2d(64)
        self.conv2b=nn.Conv2d(64,64,3,padding=1);self.bn2b=nn.BatchNorm2d(64)
        self.pool2=nn.MaxPool2d(2,2);self.drop2=nn.Dropout2d(0.25)
        self.conv3a=nn.Conv2d(64,128,3,padding=1);self.bn3a=nn.BatchNorm2d(128)
        self.conv3b=nn.Conv2d(128,128,3,padding=1);self.bn3b=nn.BatchNorm2d(128)
        self.pool3=nn.MaxPool2d(2,2);self.drop3=nn.Dropout2d(0.25)
        self.fc1=nn.Linear(128*8*8,512);self.bn_fc=nn.BatchNorm1d(512)
        self.drop_fc=nn.Dropout(0.5);self.fc2=nn.Linear(512,num_classes)
    def forward(self,x):
        x=F.relu(self.bn1a(self.conv1a(x)));x=F.relu(self.bn1b(self.conv1b(x)));x=self.drop1(self.pool1(x))
        x=F.relu(self.bn2a(self.conv2a(x)));x=F.relu(self.bn2b(self.conv2b(x)));x=self.drop2(self.pool2(x))
        x=F.relu(self.bn3a(self.conv3a(x)));x=F.relu(self.bn3b(self.conv3b(x)));x=self.drop3(self.pool3(x))
        x=x.view(x.size(0),-1);x=F.relu(self.bn_fc(self.fc1(x)));x=self.drop_fc(x);return self.fc2(x)

EN_MODEL=EN_CLASSES=EN_DEVICE=None
TE_MODEL=TE_CLASSES=TE_DEVICE=None
EN_TRANSFORM=TE_TRANSFORM=None

def _load_models():
    global EN_MODEL,EN_CLASSES,EN_DEVICE,TE_MODEL,TE_CLASSES,TE_DEVICE,EN_TRANSFORM,TE_TRANSFORM
    if not TORCH_OK: print("PyTorch not installed — CNN disabled"); return
    dev=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ew=os.path.join(MODELS_DIR,"english_cnn_model.pth"); ec=os.path.join(MODELS_DIR,"english_class_names.txt")
    if os.path.exists(ew) and os.path.exists(ec):
        with open(ec) as f: EN_CLASSES=[l.strip() for l in f if l.strip()]
        m=EnglishCNN(len(EN_CLASSES)).to(dev); m.load_state_dict(torch.load(ew,map_location=dev)); m.eval()
        EN_MODEL=m; EN_DEVICE=dev
        EN_TRANSFORM=transforms.Compose([transforms.Resize((32,32)),transforms.ToTensor(),transforms.Normalize([0.5],[0.5])])
        print(f"  English CNN loaded ({len(EN_CLASSES)} classes)")
    tw=os.path.join(MODELS_DIR,"best_telugu_cnn.pth"); tc=os.path.join(MODELS_DIR,"class_names.txt")
    if os.path.exists(tw) and os.path.exists(tc):
        with open(tc,encoding="utf-8") as f: TE_CLASSES=[l.strip() for l in f if l.strip()]
        m=TeluguCNN(len(TE_CLASSES)).to(dev); m.load_state_dict(torch.load(tw,map_location=dev)); m.eval()
        TE_MODEL=m; TE_DEVICE=dev
        TE_TRANSFORM=transforms.Compose([transforms.Resize((64,64)),transforms.ToTensor(),transforms.Normalize([0.5],[0.5])])
        print(f"  Telugu CNN loaded ({len(TE_CLASSES)} classes)")

# ═════════════════════════════════════════════════════════════════
# SCRIPT DETECTION
# Algorithm (tested & calibrated):
#   1. Tesseract Unicode check (best, when available)
#   2. Horizontal-stroke ratio from Sobel gradient histogram
#      Telugu: many curves → few horizontal edges → horiz_ratio < 0.25
#      English: t crossbars, letter tops → many horizontal edges → horiz_ratio > 0.32
#   3. Solidity tiebreaker (median area/convex_hull_area)
#      Telugu: lower solidity (irregular shapes)
#      English: higher solidity (straighter strokes)
# ═════════════════════════════════════════════════════════════════
def _detect_script(gray_img):
    """
    Returns 'telugu', 'english', or 'unknown'.
    Uses horizontal-stroke ratio + solidity — robust at any resolution.
    """
    h, w = gray_img.shape

    # ── Method 1: Tesseract Unicode check ─────────────────────────
    if TESS_OK:
        try:
            te_text = pytesseract.image_to_string(gray_img, lang="tel", config="--psm 6")
            en_text = pytesseract.image_to_string(gray_img, lang="eng", config="--psm 6")
            te_cnt  = sum(1 for c in te_text if "\u0C00" <= c <= "\u0C7F")
            en_cnt  = sum(1 for c in en_text  if c.isalpha() and ord(c) < 128)
            if te_cnt > 10 and te_cnt > en_cnt * 0.5: return "telugu"
            if en_cnt > 10 and en_cnt > te_cnt * 0.5: return "english"
        except Exception:
            pass

    # ── Preprocessing ──────────────────────────────────────────────
    blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)
    binary  = cv2.adaptiveThreshold(blurred, 255,
                cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    clean   = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

    # ── Method 2: Horizontal-stroke ratio ─────────────────────────
    # Sobel gradient angles on ink-adjacent pixels
    sx  = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    sy  = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(sx ** 2 + sy ** 2)
    ink_dilated = cv2.dilate(clean, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)))
    strong = (mag > mag.max() * 0.12) & (ink_dilated > 0)

    horiz_ratio = 0.29  # neutral default
    if strong.sum() >= 50:
        angles  = np.degrees(np.arctan2(sy[strong], sx[strong])) % 180
        hist, _ = np.histogram(angles, bins=18, range=(0, 180))
        hist_n  = hist / hist.sum()
        # Horizontal zone: 0-20° and 160-180°
        horiz_ratio = float(hist_n[0] + hist_n[1] + hist_n[16] + hist_n[17])

    # ── Method 3: Solidity tiebreaker ─────────────────────────────
    conts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solidities = []
    for c in conts:
        area = cv2.contourArea(c)
        if area < 20: continue
        hull_area = cv2.contourArea(cv2.convexHull(c))
        if hull_area > 0:
            solidities.append(area / hull_area)
    med_sol = float(np.median(solidities)) if len(solidities) >= 5 else 0.60

    # ── Decision ──────────────────────────────────────────────────
    # Telugu: horiz_ratio < 0.25  (curves, few horizontal tops/crossbars)
    # English: horiz_ratio > 0.32 (t crossbars, letter tops, many horizontals)
    if horiz_ratio > 0.32:
        return "english"
    elif horiz_ratio < 0.25:
        return "telugu"
    else:
        # Ambiguous range 0.25-0.32 → use solidity
        # Telugu: lower solidity (irregular, curved); English: higher
        return "telugu" if med_sol < 0.62 else "english"


def _check_script_mismatch(gray_img, requested_lang):
    detected = _detect_script(gray_img)
    if detected == "unknown":
        return False, detected, ""
    if requested_lang == "english" and detected == "telugu":
        return True, detected, (
            "Telugu script detected in the uploaded image. "
            "Please switch to Telugu mode using the language toggle, "
            "or upload an image with English handwriting.")
    if requested_lang == "telugu" and detected == "english":
        return True, detected, (
            "English script detected in the uploaded image. "
            "Please switch to English mode using the language toggle, "
            "or upload an image with Telugu handwriting.")
    return False, detected, ""


# ═════════════════════════════════════════════════════════════════
# LINE COUNTING
# Algorithm (tested on simulated Telugu + English, 10 lines each):
#   1. Remove pixel noise with morphological open.
#   2. Estimate character height from contour statistics.
#   3. Horizontal-ONLY smear (55% image width, height=1).
#      NO vertical component — vertical dilation merges adjacent lines.
#   4. Row projection → find ink bands (runs of non-zero rows).
#   5. Merge only pixel-level noise gaps (≤2px).
# ═════════════════════════════════════════════════════════════════
def _count_lines(binary, img_h, img_w):
    # Step 1: remove noise
    k_open  = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    clean   = cv2.morphologyEx(binary, cv2.MORPH_OPEN, k_open)

    # Step 2: estimate character height
    conts, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    ch_vals  = [cv2.boundingRect(c)[3] for c in conts
                if 4 < cv2.boundingRect(c)[3] < img_h * 0.12
                and cv2.boundingRect(c)[2] >= 3]
    char_h   = float(np.median(ch_vals)) if len(ch_vals) >= 5 else max(img_h // 30, 8)

    # Step 3: horizontal-only smear (height=1 — NO vertical dilation)
    k_w    = max(int(img_w * 0.55), 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
    smeared = cv2.dilate(clean, kernel, iterations=1)

    # Step 4: row projection → ink bands
    row_proj  = np.sum(smeared, axis=1).astype(float)
    threshold = max(row_proj.max() * 0.02, 1)
    ink_rows  = (row_proj > threshold).astype(np.uint8)

    groups = []
    i = 0
    while i < len(ink_rows):
        if ink_rows[i]:
            j = i
            while j < len(ink_rows) and ink_rows[j]:
                j += 1
            run_len = j - i
            if run_len >= max(int(char_h * 0.3), 3):
                groups.append((i, j - 1))
            i = j
        else:
            i += 1

    # Step 5: merge only pixel-level noise gaps (≤2px)
    if len(groups) >= 2:
        merged = [groups[0]]
        for (s2, e2) in groups[1:]:
            s1, e1 = merged[-1]
            if s2 - e1 - 1 <= 2:
                merged[-1] = (s1, e2)   # pixel noise within same band
            else:
                merged.append((s2, e2))
        groups = merged

    line_heights = [e - s + 1 for s, e in groups]
    baselines    = [e for _, e in groups]
    line_gaps    = [groups[i][0] - groups[i-1][1] - 1 for i in range(1, len(groups))]
    return len(groups), line_heights, baselines, line_gaps


# ═════════════════════════════════════════════════════════════════
# UTILITIES
# ═════════════════════════════════════════════════════════════════
def decode_image(data):
    arr = np.frombuffer(data, np.uint8)
    return cv2.imdecode(arr, cv2.IMREAD_COLOR)

def preprocess_char_image(img_bgr, size=32):
    gray   = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    binary = cv2.adaptiveThreshold(gray, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 11, 4)
    coords = cv2.findNonZero(binary)
    if coords is not None:
        x, y, cw, ch = cv2.boundingRect(coords)
        pad = max(2, int(max(cw, ch) * 0.1))
        binary = binary[max(0,y-pad):min(binary.shape[0],y+ch+pad),
                        max(0,x-pad):min(binary.shape[1],x+cw+pad)]
    return PILImage.fromarray(cv2.resize(binary, (size, size), interpolation=cv2.INTER_AREA))


# ═════════════════════════════════════════════════════════════════
# PAGE ANALYSIS
# ═════════════════════════════════════════════════════════════════
def analyze_page(img_bgr, language="telugu"):
    gray    = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_h, img_w = gray.shape

    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    binary  = cv2.adaptiveThreshold(blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)

    # ── Pressure / darkness ────────────────────────────────────────
    ink_pixels   = np.sum(binary > 0)
    stroke_mean  = float(np.mean(gray[binary > 0])) if ink_pixels > 0 else 200
    darkness     = round(float(1 - stroke_mean / 255), 4)

    dist             = cv2.distanceTransform(binary, cv2.DIST_L2, 5)
    nz               = dist[dist > 0]
    stroke_width     = round(float(np.mean(nz)) * 2, 2) if len(nz) > 0 else 0.0
    stroke_width_std = round(float(np.std(nz))  * 2, 2) if len(nz) > 0 else 0.0
    stroke_uniformity = round(float(max(0, min(1,
        1 - (stroke_width_std / max(stroke_width, 0.1)) * 0.5))), 4)

    # ── Line counting ──────────────────────────────────────────────
    n_lines, line_heights, baselines, line_gaps = _count_lines(binary, img_h, img_w)

    # ── Baseline score ─────────────────────────────────────────────
    if len(baselines) >= 3:
        xs        = np.arange(len(baselines))
        coeffs    = np.polyfit(xs, baselines, 1)
        predicted = np.polyval(coeffs, xs)
        residuals = np.abs(np.array(baselines) - predicted)
        avg_h     = np.mean(line_heights) if line_heights else 30
        baseline_score = float(max(0, min(1, 1 - np.mean(residuals) / max(avg_h, 1))))
        slant_deg = float(np.degrees(np.arctan(
            coeffs[0] / max(img_w / max(len(baselines), 1), 1))))
    else:
        baseline_score = 0.5
        slant_deg      = 0.0

    # ── Line spacing score ─────────────────────────────────────────
    if len(line_gaps) >= 2:
        gap_cv        = float(np.std(line_gaps) / max(np.mean(line_gaps), 1))
        spacing_score = round(float(max(0.1, min(1.0, 1 - gap_cv * 0.6))), 4)
    elif len(line_gaps) == 1:
        spacing_score = 0.65
    else:
        spacing_score = 0.5

    # ── Character counting (adaptive) ─────────────────────────────
    k_s   = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    clean = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, k_s)
    conts_all, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # First pass: estimate median character height
    probe_h = [cv2.boundingRect(c)[3] for c in conts_all
               if 4 < cv2.boundingRect(c)[3] < img_h * 0.12
               and cv2.boundingRect(c)[2] >= 3]
    med_char_h = float(np.median(probe_h)) if len(probe_h) >= 5 else max(img_h // 40, 8)

    # Second pass: filter with adaptive thresholds
    min_h = max(med_char_h * 0.30, 4)
    max_h = med_char_h * 3.5
    min_w = max(int(med_char_h * 0.15), 2)
    char_heights, char_widths = [], []
    for c in conts_all:
        area = cv2.contourArea(c)
        x, y, cw, ch = cv2.boundingRect(c)
        if (min_h <= ch <= max_h and cw >= min_w
                and cw < img_w * 0.35 and area >= 12):
            char_heights.append(ch)
            char_widths.append(cw)
    n_chars = len(char_heights)

    if n_chars >= 5:
        h_cv = float(np.std(char_heights)  / max(np.mean(char_heights), 1))
        w_cv = float(np.std(char_widths)   / max(np.mean(char_widths),  1))
        size_consistency = round(float(max(0.1, min(1.0, 1 - (h_cv + w_cv) * 0.4))), 4)
        mean_char_h = round(float(np.mean(char_heights)), 1)
        mean_char_w = round(float(np.mean(char_widths)),  1)
    else:
        h_cv = w_cv = 0.3
        size_consistency = 0.5
        mean_char_h = mean_char_w = 0.0

    # ── Pressure score ─────────────────────────────────────────────
    if   0.45 <= darkness <= 0.70: pressure_score = 1.0
    elif darkness < 0.45:          pressure_score = max(0.1, darkness / 0.45)
    else:                          pressure_score = max(0.1, 1.0 - (darkness - 0.70) / 0.30)

    # ── Slant ──────────────────────────────────────────────────────
    try:
        edges = cv2.Canny(gray, 50, 150)
        lines = cv2.HoughLinesP(edges, 1, np.pi/180, 40, minLineLength=30, maxLineGap=8)
        if lines is not None:
            angles = [float(np.degrees(np.arctan2(l[0][3]-l[0][1], l[0][2]-l[0][0])))
                      for l in lines if abs(l[0][2]-l[0][0]) > abs(l[0][3]-l[0][1])*0.3]
            char_slant = float(np.median(angles)) if angles else 0.0
        else:
            char_slant = 0.0
    except Exception:
        char_slant = 0.0

    if   abs(char_slant) <= 5:  slant_score = 1.0
    elif abs(char_slant) <= 15: slant_score = max(0.2, 1 - (abs(char_slant) - 5) / 10)
    else:                        slant_score = 0.25

    cols_with_ink = np.where(np.sum(binary, axis=0) > 0)[0]
    left_margin   = int(cols_with_ink.min()) if len(cols_with_ink) else 0

    overall = round(float(max(0.05, min(1.0,
        pressure_score    * 0.22 +
        stroke_uniformity * 0.18 +
        size_consistency  * 0.18 +
        baseline_score    * 0.18 +
        spacing_score     * 0.14 +
        slant_score       * 0.10))), 4)

    if   overall >= 0.85: grade = "Excellent"
    elif overall >= 0.75: grade = "Good"
    elif overall >= 0.55: grade = "Fair"
    else:                 grade = "Needs Improvement"

    feedback = _generate_feedback(
        overall, darkness, pressure_score, stroke_width, stroke_width_std,
        stroke_uniformity, size_consistency, h_cv, w_cv, baseline_score,
        slant_deg, char_slant, slant_score, spacing_score,
        line_gaps, n_lines, n_chars, img_w, language)

    # ── Per-line analysis ──────────────────────────────────────────
    per_line_feedback = _analyze_per_line(
        binary, img_bgr, img_h, img_w, n_lines, line_heights,
        baselines, line_gaps, language, char_slant, darkness
    )

    return {
        "grade": grade,
        "scores": {
            "overall":     overall,
            "pressure":    round(pressure_score,    4),
            "stroke":      round(stroke_uniformity, 4),
            "consistency": round(size_consistency,  4),
            "baseline":    round(baseline_score,    4),
            "spacing":     round(spacing_score,     4),
            "slant":       round(slant_score,       4),
        },
        "metrics": {
            "ink_darkness":     round(darkness,       4),
            "stroke_width_px":  stroke_width,
            "stroke_width_std": stroke_width_std,
            "n_chars_detected": n_chars,
            "mean_char_height": mean_char_h,
            "mean_char_width":  mean_char_w,
            "slant_angle":      round(char_slant,     2),
            "baseline_score":   round(baseline_score, 4),
            "left_margin_px":   left_margin,
        },
        "strengths":       feedback["strengths"],
        "improvements":    feedback["improvements"],
        "tips":            feedback["tips"],
        "per_line":        per_line_feedback,
        "language":        language,
    }


def _generate_feedback(overall, darkness, pressure_score, stroke_width, stroke_std,
    stroke_uni, size_cons, h_cv, w_cv, baseline_score, baseline_slant, char_slant,
    slant_score, spacing_score, line_gaps, n_lines, n_chars, img_w, language):
    strengths, improvements, tips = [], [], []
    is_english = (language == "english")

    if pressure_score >= 0.85:
        strengths.append(f"Pen pressure is excellent — ink darkness {darkness*100:.0f}% is ideal")
    elif pressure_score >= 0.65:
        strengths.append(f"Pen pressure is adequate ({darkness*100:.0f}%) — minor adjustments needed")
    elif darkness < 0.45:
        improvements.append(f"Writing is too light ({darkness*100:.0f}%) — press harder for clearer strokes")
        tips.append("Hold the pen at 45° and apply steady downward pressure for consistent strokes")
    else:
        improvements.append(f"Writing is too heavy ({darkness*100:.0f}%) — ease pressure to avoid smudging")
        tips.append("Relax your grip — your pen should glide rather than drag")

    if stroke_uni >= 0.80:
        strengths.append(f"Stroke width is very consistent ({stroke_width:.1f}px ±{stroke_std:.1f}px) — excellent pen control")
    elif stroke_uni >= 0.65:
        strengths.append(f"Stroke width is mostly uniform ({stroke_width:.1f}px avg)")
    else:
        improvements.append(f"Stroke width varies significantly ({stroke_width:.1f}px ±{stroke_std:.1f}px)")
        tips.append("Slow down — rushing causes uneven stroke thickness")

    if size_cons >= 0.80:
        strengths.append(f"Letter sizes are very uniform ({h_cv*100:.0f}% variation)")
    elif size_cons >= 0.65:
        if h_cv > w_cv:
            improvements.append(f"Letter heights are inconsistent ({h_cv*100:.0f}% variation)")
            tips.append("Use ruled paper to maintain consistent letter height")
        else:
            improvements.append(f"Letter widths vary ({w_cv*100:.0f}% variation)")
            tips.append("Focus on equal spacing between strokes inside each letter")
    else:
        improvements.append(f"Letter sizes vary a lot (height:{h_cv*100:.0f}% width:{w_cv*100:.0f}%)")
        tips.append("Practice writing the same character in rows to build muscle memory")

    if baseline_score >= 0.85:
        strengths.append("Baseline is very straight throughout the page")
    elif baseline_score >= 0.65:
        strengths.append("Baseline alignment is reasonable — minor drift only")
    else:
        direction = "upward" if baseline_slant > 1 else "downward" if baseline_slant < -1 else "uneven"
        improvements.append(f"Baseline drifts {direction} ({baseline_score*100:.0f}%)")
        tips.append("Place a ruled sheet underneath as a baseline guide")

    if n_lines >= 2:
        avg_gap = float(np.mean(line_gaps)) if line_gaps else 0
        if spacing_score >= 0.80:
            strengths.append(f"Line spacing is very uniform across {n_lines} lines (avg {avg_gap:.0f}px)")
        elif spacing_score >= 0.60:
            improvements.append(f"Line spacing is uneven across {n_lines} lines")
            tips.append("Lightly mark consistent spacing points on the left margin before writing")
        else:
            improvements.append(f"Line spacing is very inconsistent across {n_lines} lines")
            tips.append("Use lined paper or draw evenly-spaced guidelines")

    if slant_score >= 0.90:
        strengths.append(f"Letter slant is consistent and upright ({char_slant:.1f}°)")
    elif abs(char_slant) > 15:
        d = "right" if char_slant > 0 else "left"
        improvements.append(f"Letters slant too far to the {d} ({char_slant:.1f}°)")
        tips.append(f"Rotate paper slightly to the {'left' if char_slant>0 else 'right'} to correct angle")
    elif abs(char_slant) > 8:
        improvements.append(f"Mild slant ({char_slant:.1f}°) — strokes lean {'right' if char_slant>0 else 'left'}")

    if is_english:
        if n_chars > 10:
            tips.append("Ensure ascenders (b,d,h,k,l) rise above midline and descenders (g,j,p,q,y) drop below baseline")
        tips.append("Letters a,e,g,o must have fully closed loops — open loops reduce legibility")
        if size_cons < 0.70:
            tips.append("Uppercase letters should consistently be ~1.5x the height of lowercase letters")
    else:
        if n_chars > 10:
            tips.append("Telugu: Vowel markers (gunintamulu) must be tightly attached to base consonant")
        tips.append("Telugu: Curves in అ,క,గ,మ must be smooth and fully closed — angular curves are the most common mistake")
        if size_cons < 0.70:
            tips.append("Telugu: The headline must sit at the same height for every character in a word")
        if stroke_uni < 0.70:
            tips.append("Telugu: Conjunct consonants (ottulu) need clear visual separation from the base letter")

    return {"strengths": strengths[:5], "improvements": improvements[:5], "tips": tips[:5]}


# ═════════════════════════════════════════════════════════════════
# PER-LINE ANALYSIS
# ═════════════════════════════════════════════════════════════════
def _analyze_per_line(binary, img_bgr, img_h, img_w,
                      n_lines, line_heights, baselines, line_gaps,
                      language, global_slant, global_darkness):
    """
    Returns a list of per-line dicts with detailed quality metrics and feedback.
    Each dict: {line_num, issues[], char_tips[], scores{}}
    """
    is_english = (language == "english")

    # Rebuild line row-bands from scratch using _count_lines output
    # Re-derive bands: we'll use a fresh approach using connected components
    blurred = cv2.GaussianBlur(cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY), (3,3), 0)
    binary2 = cv2.adaptiveThreshold(blurred, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, 15, 8)
    k_w = max(int(img_w * 0.55), 40)
    kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k_w, 1))
    smeared = cv2.dilate(binary2, kernel)
    row_proj = np.sum(smeared, axis=1).astype(float)
    threshold = max(row_proj.max() * 0.02, 1)
    ink_rows = (row_proj > threshold).astype(np.uint8)

    # Rebuild bands
    conts_all, _ = cv2.findContours(binary2, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    probe_h = [cv2.boundingRect(c)[3] for c in conts_all
               if 4 < cv2.boundingRect(c)[3] < img_h*0.12 and cv2.boundingRect(c)[2] >= 3]
    char_h = float(np.median(probe_h)) if len(probe_h) >= 5 else max(img_h//40, 8)

    groups = []
    i = 0
    while i < len(ink_rows):
        if ink_rows[i]:
            j = i
            while j < len(ink_rows) and ink_rows[j]: j += 1
            if j - i >= max(int(char_h * 0.3), 3):
                groups.append((i, j-1))
            i = j
        else: i += 1
    if len(groups) >= 2:
        merged = [groups[0]]
        for s2,e2 in groups[1:]:
            s1,e1 = merged[-1]
            merged[-1] = (s1,e2) if s2-e1-1 <= 2 else (merged.append((s2,e2)) or merged[-1])
        groups = merged

    results = []
    global_avg_darkness = global_darkness

    for idx, (row_s, row_e) in enumerate(groups[:8]):  # max 8 lines
        line_num = idx + 1
        # Extract line strip with small padding
        pad = max(int(char_h * 0.15), 3)
        y1 = max(0, row_s - pad)
        y2 = min(img_h, row_e + pad)
        strip_bin = binary2[y1:y2, :]
        strip_gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)[y1:y2, :]

        strip_h, strip_w = strip_bin.shape
        issues = []
        char_tips = []

        # ── Metric 1: darkness / pressure per line
        ink_px = np.sum(strip_bin > 0)
        if ink_px > 10:
            mean_ink = float(np.mean(strip_gray[strip_bin > 0]))
            line_darkness = round(1 - mean_ink/255, 3)
        else:
            line_darkness = global_avg_darkness

        if line_darkness < 0.30:
            issues.append("Writing too faint — press harder")
        elif line_darkness > 0.88:
            issues.append("Over-pressed — ink bleeding detected")

        # ── Metric 2: char size consistency per line
        k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (2,2))
        clean_strip = cv2.morphologyEx(strip_bin, cv2.MORPH_CLOSE, k_close)
        conts_line, _ = cv2.findContours(clean_strip, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        heights_l = []
        widths_l = []
        x_centers = []
        for c in conts_line:
            cx, cy, cw, ch2 = cv2.boundingRect(c)
            if char_h*0.25 <= ch2 <= char_h*3 and cw >= max(int(char_h*0.1), 2):
                heights_l.append(ch2)
                widths_l.append(cw)
                x_centers.append(cx + cw//2)

        n_chars_line = len(heights_l)
        size_ok = True
        if n_chars_line >= 3:
            h_cv = float(np.std(heights_l) / max(np.mean(heights_l), 1))
            w_cv = float(np.std(widths_l) / max(np.mean(widths_l), 1))
            size_cons = round(max(0.1, min(1.0, 1-(h_cv+w_cv)*0.4)), 3)
            if h_cv > 0.40:
                issues.append(f"Letter heights are uneven ({h_cv*100:.0f}% variation)")
                size_ok = False
            if w_cv > 0.50:
                issues.append(f"Letter widths are inconsistent ({w_cv*100:.0f}% variation)")
                size_ok = False
        else:
            size_cons = 0.7

        # ── Metric 3: baseline drift per line (within-line)
        baseline_ok = True
        if n_chars_line >= 3:
            # Use bottom-y of each contour as baseline reference
            bottoms = []
            for c in conts_line:
                cx, cy, cw, ch2 = cv2.boundingRect(c)
                if char_h*0.25 <= ch2 <= char_h*3 and cw >= max(int(char_h*0.1), 2):
                    bottoms.append(cy + ch2)
            if len(bottoms) >= 3:
                xs2 = np.arange(len(bottoms))
                coeffs = np.polyfit(xs2, bottoms, 1)
                resid = np.abs(np.array(bottoms) - np.polyval(coeffs, xs2))
                drift = float(np.mean(resid))
                if drift > char_h * 0.35:
                    direction = "upward" if coeffs[0] < -0.5 else "downward" if coeffs[0] > 0.5 else "wavy"
                    issues.append(f"Baseline drifts {direction} within this line")
                    baseline_ok = False

        # ── Metric 4: spacing between characters
        spacing_ok = True
        if len(x_centers) >= 3:
            x_sorted = sorted(x_centers)
            gaps = [x_sorted[i+1] - x_sorted[i] for i in range(len(x_sorted)-1)]
            if gaps:
                gap_cv = float(np.std(gaps) / max(np.mean(gaps), 1))
                if gap_cv > 0.60:
                    issues.append("Uneven spacing between letters")
                    spacing_ok = False

        # ── Metric 5: stroke uniformity per line
        dist_t = cv2.distanceTransform(strip_bin, cv2.DIST_L2, 5)
        nz = dist_t[dist_t > 0]
        stroke_ok = True
        if len(nz) > 20:
            sw_mean = float(np.mean(nz)) * 2
            sw_std  = float(np.std(nz))  * 2
            if sw_std / max(sw_mean, 0.1) > 0.55:
                issues.append("Stroke thickness varies — slow down and write steadily")
                stroke_ok = False

        # ── Language-specific tips
        if is_english:
            if not size_ok:
                char_tips.append("Compare tall letters (b,d,h,k,l,t) with short ones (a,c,e,m,n) — maintain a 2:1 ratio")
            if not baseline_ok:
                char_tips.append("Keep all letter bases touching an imaginary line — letters like g,j,p,q,y should dip below it")
            if not spacing_ok:
                char_tips.append("Aim for equal-width gaps between letters — use two fingers as a spacer guide initially")
            if not stroke_ok:
                char_tips.append("Maintain consistent grip pressure — your wrist, not your fingers, should do the moving")
        else:  # Telugu
            if not size_ok:
                char_tips.append("In Telugu, the top-line (శిరోరేఖ) must sit at the same height for all glyphs in a line")
            if not baseline_ok:
                char_tips.append("Telugu vowel matras (gunintamulu) often push the line up — keep the base glyph steady")
            if not spacing_ok:
                char_tips.append("Leave equal gaps between words; within a word, conjunct consonants (ottulu) should touch the base")
            if not stroke_ok:
                char_tips.append("Telugu curves (వృత్తాకార స్ట్రోక్స్) need smooth arcs — jerky wrist motion creates breaks")

        # Overall line score
        bools = [
            line_darkness >= 0.30 and line_darkness <= 0.88,
            size_ok, baseline_ok, spacing_ok, stroke_ok
        ]
        line_score = round(sum(bools) / len(bools), 2)
        grade_l = ("Excellent" if line_score >= 0.9 else
                   "Good" if line_score >= 0.7 else
                   "Fair" if line_score >= 0.5 else "Needs Work")

        results.append({
            "line_num":   line_num,
            "grade":      grade_l,
            "score":      line_score,
            "n_chars":    n_chars_line,
            "issues":     issues[:3],
            "char_tips":  char_tips[:2],
        })

    return results


# ═════════════════════════════════════════════════════════════════
# CNN CHARACTER RECOGNITION
# ═════════════════════════════════════════════════════════════════
def _cnn_predict(img_bgr, model, classes, device, transform, size):
    if model is None:
        return {"error": "Model not loaded — place weights in models/"}
    pil  = preprocess_char_image(img_bgr, size=size)
    t    = transform(pil).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = F.softmax(model(t), dim=1)[0].cpu().numpy()
    top5 = [{"char": classes[i], "confidence": round(float(probs[i]), 4)}
            for i in np.argsort(probs)[-5:][::-1]]
    conf = float(probs[np.argmax(probs)])
    img_f = np.array(pil).astype(np.float32) / 255.0
    b  = (img_f > 0.5).astype(np.uint8)
    dt = cv2.distanceTransform(b, cv2.DIST_L2, 5)
    sw = float(np.mean(dt[dt > 0]) * 2) if dt.max() > 0 else 0.0
    dk = float(np.mean(img_f)); un = float(1 - np.std(img_f))
    qs = conf*0.4 + (1-abs(dk-0.5)*2)*0.2 + un*0.2 + (1-min(abs(sw-3)/10,1))*0.2
    grade = ("Excellent" if qs>=0.95 else "Good" if qs>=0.85
             else "Fair" if qs>=0.70 else "Needs Improvement")
    return {"character": classes[np.argmax(probs)], "confidence": round(conf, 4),
            "top5": top5, "model": "CNN",
            "quality": {"score": round(qs,4), "grade": grade,
                        "stroke_width": round(sw,2), "darkness": round(dk,4)}}


# ═════════════════════════════════════════════════════════════════
# ROUTES
# ═════════════════════════════════════════════════════════════════
@app.route("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")

@app.route("/<path:path>")
def static_files(path):
    full = os.path.join(FRONTEND_DIR, path)
    if os.path.isfile(full):
        return send_from_directory(FRONTEND_DIR, path)
    return send_from_directory(FRONTEND_DIR, "index.html")

@app.route("/api/health")
def health():
    return jsonify({
        "status": "ok", "ready": True,
        "english_cnn":     EN_MODEL is not None,
        "english_classes": len(EN_CLASSES) if EN_CLASSES else 0,
        "telugu_cnn":      TE_MODEL is not None,
        "telugu_classes":  len(TE_CLASSES) if TE_CLASSES else 0,
        "torch": TORCH_OK, "tesseract": TESS_OK,
    })

@app.route("/api/analyze", methods=["POST"])
def analyze():
    try:
        img = None
        if "file" in request.files:
            img = decode_image(request.files["file"].read())
        elif request.is_json:
            b64 = request.json.get("image", "")
            if "," in b64: b64 = b64.split(",", 1)[1]
            if b64: img = decode_image(base64.b64decode(b64))
        if img is None:
            return jsonify({"error": "No image provided"}), 400

        language = request.form.get("language", "telugu")
        if request.is_json:
            language = request.json.get("language", "telugu")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mismatch, detected, msg = _check_script_mismatch(gray, language)
        if mismatch:
            return jsonify({
                "error": msg,
                "language_mismatch": True,
                "detected_script":    detected,
                "requested_language": language,
            }), 422

        result = analyze_page(img, language=language)
        result["detected_script"] = detected
        return jsonify(result), 200
    except Exception:
        traceback.print_exc()
        return jsonify({"error": "Internal server error"}), 500

@app.route("/api/analyze/english/char", methods=["POST"])
def analyze_english_char():
    try:
        img = None
        if "file" in request.files: img = decode_image(request.files["file"].read())
        elif request.is_json:
            b64=request.json.get("image","")
            if "," in b64: b64=b64.split(",",1)[1]
            if b64: img=decode_image(base64.b64decode(b64))
        if img is None: return jsonify({"error":"No image provided"}),400
        return jsonify(_cnn_predict(img,EN_MODEL,EN_CLASSES,EN_DEVICE,EN_TRANSFORM,32)),200
    except Exception:
        traceback.print_exc(); return jsonify({"error":"Internal server error"}),500

@app.route("/api/analyze/telugu/char", methods=["POST"])
def analyze_telugu_char():
    try:
        img = None
        if "file" in request.files: img = decode_image(request.files["file"].read())
        elif request.is_json:
            b64=request.json.get("image","")
            if "," in b64: b64=b64.split(",",1)[1]
            if b64: img=decode_image(base64.b64decode(b64))
        if img is None: return jsonify({"error":"No image provided"}),400
        return jsonify(_cnn_predict(img,TE_MODEL,TE_CLASSES,TE_DEVICE,TE_TRANSFORM,64)),200
    except Exception:
        traceback.print_exc(); return jsonify({"error":"Internal server error"}),500


if __name__ == "__main__":
    print(f"\n  Base dir    : {BASE}")
    print(f"  Frontend dir: {FRONTEND_DIR}")
    print(f"  Models dir  : {MODELS_DIR}\n")
    _load_models()
    print("\n  Handwriting Feedback App  →  http://localhost:5000")
    print("  Open your browser at: http://localhost:5000\n")
    app.run(host="0.0.0.0", port=5000, debug=False, threaded=True)
