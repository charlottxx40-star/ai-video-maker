# video_maker.py v7 — robust TTS boundaries with fallback
import os, io, re, json, math, wave, time, shutil, uuid, hashlib, asyncio, subprocess, sys, inspect
import numpy as np
import cv2
import requests
import edge_tts
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display

WORKER_URL = os.environ.get("WORKER_URL", "https://enes3.ans-alhsen1.workers.dev")
OWNER_KEY = os.environ.get("OWNER_KEY", "")
VOICES = ["ar-SA-HamedNeural", "ar-EG-ShakirNeural", "ar-SA-ZariyahNeural"]
FPS = 25
PROCESS_ID = os.environ.get("PROCESS_ID", uuid.uuid4().hex[:12])
RUN_DIR = os.path.join("work", "run_" + PROCESS_ID)
os.makedirs(RUN_DIR, exist_ok=True)
os.makedirs("work/fonts", exist_ok=True)

def hdr():
    h = {"User-Agent": "Mozilla/5.0"}
    if OWNER_KEY:
        h["X-Owner-Key"] = OWNER_KEY
    return h

def wget_json(path, method="GET", body=None):
    url = WORKER_URL + path
    if method == "GET":
        r = requests.get(url, headers=hdr(), timeout=30)
    else:
        r = requests.post(url, headers={**hdr(), "Content-Type": "application/json"},
                          data=json.dumps(body or {}), timeout=30)
    if not r.ok:
        raise RuntimeError(f"worker_{method}_{path}_{r.status_code}:{r.text[:200]}")
    d = r.json()
    if not d.get("ok"):
        raise RuntimeError(f"worker_{path}_not_ok:{json.dumps(d)[:300]}")
    return d

def shape(t):
    return get_display(arabic_reshaper.reshape(t))

def clean(t):
    t = (t or "").replace("\\n", " ").replace("\\r", " ")
    t = re.sub(r"[\U00010000-\U0010ffff]", " ", t)
    t = re.sub(r"[\*#_`\"\\]+", " ", t)
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"المشهد\s*\d+[^:]*:", " ", t)
    t = re.sub(r"نص على الشاشة\s*:", " ", t)
    t = re.sub(r"التعليق الصوتي\s*:", " ", t)
    return re.sub(r"\s+", " ", t).strip()

# ---- Font verification ----
def verify_font_has_arabic(font_path):
    try:
        font = ImageFont.truetype(font_path, 40)
        tests = ["مرحبا", "هذا اختبار", "المنتج ممتاز"]
        total_px = 0
        for phrase in tests:
            shaped = shape(phrase)
            bbox = font.getbbox(shaped)
            w = bbox[2] - bbox[0]
            h = bbox[3] - bbox[1]
            if w < 30 or h < 10:
                return False
            img = Image.new("L", (w + 40, h + 40), 0)
            draw = ImageDraw.Draw(img)
            draw.text((20, 20), shaped, font=font, fill=255)
            arr = np.array(img)
            nonzero = int((arr > 100).sum())
            if nonzero < 200:
                return False
            total_px += nonzero
        return total_px >= 1000
    except Exception:
        return False

def find_arabic_font():
    try:
        out = subprocess.check_output(["fc-list", ":lang=ar", "-f", "%{file}\n"]).decode()
        files = [x.strip() for x in out.splitlines() if x.strip().lower().endswith((".ttf", ".otf"))]
        files.sort(key=lambda f: (0 if "bold" in f.lower() else 1, f))
        for f in files:
            if os.path.exists(f) and os.path.getsize(f) > 10000 and verify_font_has_arabic(f):
                print("FONT_OK system:", f)
                return f
    except Exception:
        pass
    dest = "work/fonts/Amiri-Bold.ttf"
    if os.path.exists(dest) and verify_font_has_arabic(dest):
        return dest
    urls = [
        "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf",
        "https://raw.githubusercontent.com/google/fonts/main/ofl/notosansarabic/NotoSansArabic-Bold.ttf",
    ]
    for u in urls:
        try:
            r = requests.get(u, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
            if r.ok and len(r.content) > 50000:
                with open(dest, "wb") as f:
                    f.write(r.content)
                if verify_font_has_arabic(dest):
                    return dest
        except Exception:
            pass
    raise RuntimeError("no_verified_arabic_font")

# ---- TTS with boundaries (v7) ----
async def tts_with_boundaries(text, voice, rate="+5%"):
    """Try WordBoundary explicitly, fallback to SentenceBoundary."""
    kwargs = {"rate": rate}
    sig = inspect.signature(edge_tts.Communicate.__init__)
    if "boundary" in sig.parameters:
        kwargs["boundary"] = "WordBoundary"
    comm = edge_tts.Communicate(text, voice, **kwargs)
    audio = bytearray()
    boundaries = []
    async for chunk in comm.stream():
        if chunk["type"] == "audio":
            audio.extend(chunk["data"])
        elif chunk["type"] in ("WordBoundary", "SentenceBoundary"):
            boundaries.append({
                "offset_ms": chunk["offset"] / 10000.0,
                "duration_ms": chunk["duration"] / 10000.0,
                "text": chunk["text"],
                "type": chunk["type"],
            })
    return bytes(audio), boundaries

def tts_full(script, out_mp3):
    last = None
    for v in VOICES:
        for attempt in range(3):
            try:
                audio, boundaries = asyncio.run(tts_with_boundaries(script, v))
                if len(audio) > 1000:
                    with open(out_mp3, "wb") as f:
                        f.write(audio)
                    return boundaries
            except Exception as e:
                last = str(e)
                time.sleep(1.5)
    raise RuntimeError(f"tts_failed: {last}")

def group_captions_from_boundaries(boundaries, max_words=5):
    if not boundaries:
        return []
    # If SentenceBoundary returned, split each sentence into chunks by words
    if boundaries and boundaries[0].get("type") == "SentenceBoundary":
        captions = []
        for b in boundaries:
            words = b["text"].split()
            total_chars = sum(len(w) for w in words) or 1
            total_ms = b["duration_ms"]
            cur = []
            cur_chars = 0
            for w in words:
                cur.append(w)
                cur_chars += len(w)
                if len(cur) >= max_words or w.endswith((".", "!", "?", "؟", "،", ";")):
                    start_ms = b["offset_ms"] + (total_ms * (cur_chars - sum(len(x) for x in cur)) / total_chars)
                    end_ms = b["offset_ms"] + (total_ms * cur_chars / total_chars)
                    captions.append({
                        "text": " ".join(cur),
                        "start_s": start_ms / 1000.0,
                        "end_s": end_ms / 1000.0 + 0.15,
                    })
                    cur = []
                    cur_chars = 0
            if cur:
                start_ms = b["offset_ms"] + (total_ms * (total_chars - sum(len(x) for x in cur)) / total_chars)
                end_ms = b["offset_ms"] + total_ms
                captions.append({
                    "text": " ".join(cur),
                    "start_s": start_ms / 1000.0,
                    "end_s": end_ms / 1000.0 + 0.15,
                })
        return captions
    # WordBoundary path
    chunks = []
    cur = []
    for b in boundaries:
        cur.append(b)
        word = b["text"].rstrip()
        if len(cur) >= max_words or word.endswith((".", "!", "?", "؟", "،", ";")):
            chunks.append(cur)
            cur = []
    if cur:
        chunks.append(cur)
    result = []
    for chunk in chunks:
        start_s = chunk[0]["offset_ms"] / 1000.0
        end_s = (chunk[-1]["offset_ms"] + chunk[-1]["duration_ms"]) / 1000.0 + 0.15
        text = " ".join(w["text"] for w in chunk).strip()
        if text:
            result.append({"text": text, "start_s": start_s, "end_s": end_s})
    return result

# ---- Image handling ----
def dl_image(url, dest):
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"}, stream=True)
    if r.status_code != 200:
        raise RuntimeError(f"img_http_{r.status_code}")
    ct = r.headers.get("Content-Type", "").lower()
    if "image" not in ct:
        raise RuntimeError(f"not_image_ct:{ct}")
    c = r.content
    if len(c) < 2000:
        raise RuntimeError("img_too_small")
    if len(c) > 20000000:
        raise RuntimeError("img_too_large")
    if c[:2] == b"\xff\xd8" or c[:8] == b"\x89PNG\r\n\x1a\n" or (c[:4] == b"RIFF" and c[8:12] == b"WEBP"):
        with open(dest, "wb") as f:
            f.write(c)
        return
    raise RuntimeError("unknown_magic")

try:
    from rembg import remove as rembg_rm, new_session as rembg_ns
    _REMBG = None
    HAS_REMBG = True
except Exception:
    HAS_REMBG = False
    _REMBG = None

def get_rembg():
    global _REMBG
    if _REMBG is None:
        _REMBG = rembg_ns("u2netp")
    return _REMBG

def isolate_product(bgr):
    if not HAS_REMBG:
        return None
    try:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        out = rembg_rm(Image.fromarray(rgb), session=get_rembg())
        if isinstance(out, bytes):
            out = Image.open(io.BytesIO(out))
        arr = np.array(out)
        if arr.ndim != 3 or arr.shape[2] != 4:
            return None
        a = arr[..., 3].astype(np.float32) / 255.0
        cov = float((a > 0.5).mean())
        if cov < 0.03 or cov > 0.92:
            return None
        return np.dstack([arr[..., 2], arr[..., 1], arr[..., 0], arr[..., 3]])
    except Exception:
        return None

def fit_to_frame(bgr, max_w, max_h):
    h, w = bgr.shape[:2]
    s = min(max_w / w, max_h / h)
    if s >= 1.0:
        return bgr
    return cv2.resize(bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_LANCZOS4)

def make_clean_background(W, H):
    bg = np.zeros((H, W, 3), dtype=np.float32)
    base = np.array([12, 16, 28], dtype=np.float32)
    glow = np.array([26, 36, 58], dtype=np.float32)
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2.0, H / 2.0
    max_d = math.sqrt(cx * cx + cy * cy)
    dist = np.sqrt((xs - cx) ** 2 + (ys - cy) ** 2)
    g = np.clip(1.0 - dist / max_d, 0, 1) ** 1.5
    for c in range(3):
        bg[..., c] = base[c] + g * (glow[c] - base[c])
    return np.clip(bg, 0, 255).astype(np.uint8)

def prepare_asset(img_path, W, H):
    im = cv2.imread(img_path)
    if im is None:
        raise RuntimeError(f"img_read_fail: {img_path}")
    bg = make_clean_background(W, H)
    work = fit_to_frame(im, int(W * 0.90), int(H * 0.90))
    fg = isolate_product(work)
    canvas = np.zeros((H, W, 4), dtype=np.uint8)
    if fg is not None:
        fh, fw = fg.shape[:2]
        x0 = (W - fw) // 2
        y0 = max(0, (H - fh) // 2 - int(H * 0.05))
        canvas[y0:y0 + fh, x0:x0 + fw] = fg
    else:
        fh, fw = work.shape[:2]
        mask = np.zeros((fh, fw), dtype=np.uint8)
        rad = max(6, int(min(fw, fh) * 0.04))
        cv2.rectangle(mask, (rad, 0), (fw - rad, fh), 255, -1)
        cv2.rectangle(mask, (0, rad), (fw, fh - rad), 255, -1)
        cv2.circle(mask, (rad, rad), rad, 255, -1)
        cv2.circle(mask, (fw - rad, rad), rad, 255, -1)
        cv2.circle(mask, (rad, fh - rad), rad, 255, -1)
        cv2.circle(mask, (fw - rad, fh - rad), rad, 255, -1)
        bgra = np.dstack([work, mask])
        x0 = (W - fw) // 2
        y0 = max(0, (H - fh) // 2 - int(H * 0.05))
        canvas[y0:y0 + fh, x0:x0 + fw] = bgra
    return bg, canvas

# ---- Caption rendering ----
def wrap_by_pixel(text, font, max_w):
    words = text.split()
    lines = []
    cur = ""
    def tw(s):
        bb = font.getbbox(shape(s))
        return bb[2] - bb[0]
    for w in words:
        trial = (cur + " " + w).strip()
        if tw(trial) <= max_w:
            cur = trial
            continue
        if cur:
            lines.append(cur)
            cur = ""
        if tw(w) <= max_w:
            cur = w
            continue
        chunk = ""
        for ch in w:
            if tw(chunk + ch) <= max_w:
                chunk += ch
            else:
                if chunk:
                    lines.append(chunk)
                chunk = ch
        if chunk:
            cur = chunk
    if cur:
        lines.append(cur)
    return lines or [text]

def render_caption(text, W, H, font_path):
    text = text.strip()
    if not text:
        return np.zeros((H, W, 4), dtype=np.uint8)
    base_fs = 44 if H > W else 36
    max_w = int(W * 0.86)
    box_max_h = int(H * 0.22)
    chosen = None
    for fs in range(base_fs, 15, -2):
        font = ImageFont.truetype(font_path, fs)
        lines = wrap_by_pixel(text, font, max_w)
        line_h = fs + 10
        box_h = len(lines) * line_h + 24
        if box_h <= box_max_h and len(lines) <= 4:
            chosen = (fs, lines, line_h, box_h)
            break
    if chosen is None:
        fs = 16
        font = ImageFont.truetype(font_path, fs)
        lines = wrap_by_pixel(text, font, max_w)
        line_h = fs + 8
        box_h = len(lines) * line_h + 20
        chosen = (fs, lines, line_h, box_h)
    fs, lines, line_h, box_h = chosen
    font = ImageFont.truetype(font_path, fs)
    shaped = [shape(l) for l in lines]
    pil = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(pil)
    max_line_w = 0
    for s in shaped:
        bb = draw.textbbox((0, 0), s, font=font, stroke_width=2)
        max_line_w = max(max_line_w, bb[2] - bb[0])
    box_w = min(W - 40, max_line_w + 40)
    x0 = (W - box_w) // 2
    y_center = int(H * 0.82)
    y0 = max(20, y_center - box_h // 2)
    y0 = min(y0, H - box_h - 60)
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=16,
                           fill=(0, 0, 0, 180), outline=(255, 255, 255, 60), width=2)
    y = y0 + 12
    stroke_w = max(2, fs // 16)
    for s in shaped:
        bb = draw.textbbox((0, 0), s, font=font, stroke_width=stroke_w)
        tw2 = bb[2] - bb[0]
        draw.text(((W - tw2) // 2, y), s, font=font, fill=(255, 255, 255, 255),
                  stroke_width=stroke_w, stroke_fill=(0, 0, 0, 255))
        y += line_h
    arr = np.array(pil)
    return np.dstack([arr[..., 2], arr[..., 1], arr[..., 0], arr[..., 3]])

# ---- Frame composition ----
def compose_frame(bg_bgr, fg_bgra, caption_bgra, t_global, caption_alpha, is_hook, W, H):
    bg_scale = 1.02 + 0.01 * math.sin(t_global * 0.15)
    M_bg = np.float32([[bg_scale, 0, (1 - bg_scale) * W / 2],
                       [0, bg_scale, (1 - bg_scale) * H / 2]])
    bg = cv2.warpAffine(bg_bgr, M_bg, (W, H), borderMode=cv2.BORDER_REFLECT)
    if is_hook:
        zoom_factor = 1.0 + min(t_global / 2.0, 1.0) * 0.08
        angle = 0.3 * math.sin(t_global * 0.5)
        tx = int(6 * math.cos(t_global * 0.4))
        ty = int(4 * math.sin(t_global * 0.6))
    else:
        zoom_factor = 1.0 + 0.015 * math.sin(t_global * 0.3)
        angle = 0.4 * math.sin(t_global * 0.25)
        tx = int(8 * math.cos(t_global * 0.35))
        ty = int(6 * math.sin(t_global * 0.28))
    M_fg = cv2.getRotationMatrix2D((W / 2, H / 2), angle, zoom_factor)
    M_fg[0, 2] += tx
    M_fg[1, 2] += ty
    fg_warped = cv2.warpAffine(fg_bgra, M_fg, (W, H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    fg_a = fg_warped[..., 3].astype(np.float32) / 255.0
    fg_rgb = fg_warped[..., :3].astype(np.float32)
    shadow = cv2.GaussianBlur(fg_a, (0, 0), 18) * 0.4
    shadow = np.roll(np.roll(shadow, 15, axis=1), 22, axis=0)
    out = bg.astype(np.float32) * (1.0 - shadow[..., None] * 0.6)
    out = out * (1.0 - fg_a[..., None]) + fg_rgb * fg_a[..., None]
    if caption_bgra is not None and caption_alpha > 0.01:
        cap_a = (caption_bgra[..., 3].astype(np.float32) / 255.0) * caption_alpha
        out = out * (1.0 - cap_a[..., None]) + caption_bgra[..., :3].astype(np.float32) * cap_a[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)

def probe(path):
    o = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries", "format=duration",
        "-of", "default=noprint_wrappers=1:nokey=1", path
    ]).decode().strip()
    d = float(o)
    if d < 0.5:
        raise RuntimeError(f"dur_small: {o}")
    return d

def make_pad(duration):
    sr = 44100
    n = max(int(sr * duration), sr)
    t = np.arange(n, dtype=np.float32) / sr
    chords = [[110.0, 261.63, 329.63, 493.88], [87.31, 220.0, 261.63, 329.63],
              [130.81, 329.63, 392.0, 493.88], [98.0, 246.94, 293.66, 329.63]]
    seg = int(sr * 4)
    cidx = (np.arange(n) // seg) % len(chords)
    sig = np.zeros(n, dtype=np.float32)
    for ci, ch in enumerate(chords):
        m = cidx == ci
        if not m.any():
            continue
        tt = t[m]
        acc = np.zeros(tt.shape, dtype=np.float32)
        for f in ch:
            acc += 0.25 * np.sin(2 * np.pi * f * tt) + 0.05 * np.sin(2 * np.pi * f * 2 * tt)
        sig[m] = acc
    for b in range(seg, n, seg):
        w = min(800, b, n - b)
        if w > 0:
            sig[b - w:b] *= np.linspace(1, 0, w, dtype=np.float32)
            sig[b:b + w] *= np.linspace(0, 1, w, dtype=np.float32)
    sig = np.convolve(sig, np.ones(64, dtype=np.float32) / 64, mode="same")
    mx = float(np.max(np.abs(sig))) or 1.0
    sig = sig / mx * 0.06
    pcm = (np.clip(sig, -1, 1) * 32767).astype(np.int16)
    out = os.path.join(RUN_DIR, "pad.wav")
    with wave.open(out, "w") as wf:
        wf.setnchannels(1); wf.setsampwidth(2); wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    return out

# ---- Video building ----
def build_video(img_paths, script_text, out_mp4, W, H, font_path):
    script_clean = clean(script_text)
    print(f"BUILDING {out_mp4} ({W}x{H})")
    prepare_assets = [prepare_asset(p, W, H) for p in img_paths]
    audio_mp3 = os.path.join(RUN_DIR, os.path.basename(out_mp4) + "_voice.mp3")
    boundaries = tts_full(script_clean, audio_mp3)
    total_dur = probe(audio_mp3)
    if not boundaries:
        raise RuntimeError("no_word_boundaries")
    captions = group_captions_from_boundaries(boundaries)
    if not captions:
        raise RuntimeError("no_captions_generated")
    print(f"CAPTIONS: {len(captions)} | AUDIO: {total_dur:.1f}s")
    num_caps = len(captions)
    num_imgs = len(img_paths)
    image_assignments = []
    if num_imgs == 1:
        image_assignments = [0] * num_caps
    else:
        image_assignments.append(0)
        middle_count = max(0, num_caps - 2)
        for i in range(middle_count):
            image_assignments.append(1 + (i % (num_imgs - 1)))
        if num_caps >= 2:
            image_assignments.append(0)
    for i in range(1, len(image_assignments)):
        if image_assignments[i] == image_assignments[i - 1] and num_imgs > 1:
            image_assignments[i] = (image_assignments[i] + 1) % num_imgs
    caption_images = [render_caption(c["text"], W, H, font_path) for c in captions]
    fps = FPS
    total_frames = int(total_dur * fps) + 10
    silent = os.path.join(RUN_DIR, os.path.basename(out_mp4) + "_silent.mp4")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(silent, fourcc, fps, (W, H))
    if not writer.isOpened():
        raise RuntimeError("writer_fail")
    cap_idx = 0
    for f in range(total_frames):
        t = f / fps
        while cap_idx < len(captions) - 1 and t >= captions[cap_idx]["end_s"]:
            cap_idx += 1
        cur_cap = captions[cap_idx] if cap_idx < len(captions) else None
        cap_alpha = 0.0
        if cur_cap and cur_cap["start_s"] <= t <= cur_cap["end_s"]:
            time_in = t - cur_cap["start_s"]
            time_left = cur_cap["end_s"] - t
            if cap_idx == 0:
                cap_alpha = 1.0
            elif time_in < 0.1:
                cap_alpha = time_in / 0.1
            elif time_left < 0.1:
                cap_alpha = time_left / 0.1
            else:
                cap_alpha = 1.0
        img_idx = image_assignments[cap_idx] if cap_idx < len(image_assignments) else 0
        bg, fg = prepare_assets[img_idx]
        is_hook = (cap_idx == 0 and t < 2.0)
        cap_img = caption_images[cap_idx] if cur_cap else None
        frame = compose_frame(bg, fg, cap_img, t, cap_alpha, is_hook, W, H)
        writer.write(frame)
    writer.release()
    pad_wav = make_pad(total_dur)
    cmd = ["ffmpeg", "-y", "-i", silent, "-i", audio_mp3, "-i", pad_wav,
           "-filter_complex", "[1:a]volume=1.0[v];[2:a]volume=0.08[p];[v][p]amix=inputs=2:duration=first[a]",
           "-map", "0:v", "-map", "[a]", "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "21", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "192k",
           "-t", f"{total_dur:.3f}", out_mp4]
    r = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if r.returncode != 0:
        raise RuntimeError(f"ffmpeg_mux: {r.stderr.decode()[-500:]}")

# ---- QA verification ----
def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for c in iter(lambda: f.read(65536), b""):
            h.update(c)
    return h.hexdigest()

def verify_video(path, exp_w, exp_h, min_dur):
    if not os.path.exists(path):
        raise RuntimeError(f"missing: {path}")
    if os.path.getsize(path) < 200000:
        raise RuntimeError(f"too_small: {path}")
    info = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-print_format", "json",
        "-show_format", "-show_streams", path
    ]).decode())
    dur = float(info["format"]["duration"])
    v = [s for s in info["streams"] if s["codec_type"] == "video"]
    a = [s for s in info["streams"] if s["codec_type"] == "audio"]
    if not v:
        raise RuntimeError("no_video_stream")
    if not a:
        raise RuntimeError("no_audio_stream")
    if v[0]["width"] != exp_w or v[0]["height"] != exp_h:
        raise RuntimeError(f"bad_res: {v[0]['width']}x{v[0]['height']}")
    if dur < min_dur:
        raise RuntimeError(f"too_short: {dur:.2f}")
    adur_raw = a[0].get("duration")
    if adur_raw:
        adur = float(adur_raw)
    else:
        try:
            o2 = subprocess.check_output([
                "ffprobe", "-v", "error", "-select_streams", "a:0",
                "-show_entries", "stream=duration",
                "-of", "default=noprint_wrappers=1:nokey=1", path
            ]).decode().strip()
            adur = float(o2) if o2 else None
        except Exception:
            adur = None
    if adur is None:
        raise RuntimeError("audio_dur_unknown")
    if abs(adur - dur) > 1.5:
        raise RuntimeError(f"av_desync: audio={adur:.2f} video={dur:.2f}")
    cap = cv2.VideoCapture(path)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    if n < 50:
        cap.release()
        raise RuntimeError(f"too_few_frames: {n}")
    samples = min(30, max(10, n // 25))
    step = max(1, n // samples)
    means = []
    prev_frame = None
    consec_same = 0
    max_consec_same = 0
    idx = 0
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        if idx % step == 0:
            means.append(float(fr.mean()))
            if prev_frame is not None:
                diff = np.mean(np.abs(fr.astype(np.float32) - prev_frame.astype(np.float32)))
                if diff < 1.0:
                    consec_same += 1
                    max_consec_same = max(max_consec_same, consec_same)
                else:
                    consec_same = 0
            prev_frame = fr.copy()
        idx += 1
    cap.release()
    if not means:
        raise RuntimeError("no_frames_readable")
    if max(means) < 8:
        raise RuntimeError(f"all_black: max={max(means):.1f}")
    black_count = sum(1 for m in means if m < 3)
    if black_count > len(means) // 2:
        raise RuntimeError(f"majority_black: {black_count}/{len(means)}")
    if max_consec_same > 5:
        raise RuntimeError(f"stuck_frames: {max_consec_same} identical consecutive")
    return {
        "ok": True, "duration_s": round(dur, 2), "width": exp_w, "height": exp_h,
        "has_audio": True, "frames_sampled": len(means), "sha256": sha256_file(path),
        "process_id": PROCESS_ID, "audio_dur_s": round(adur, 2),
        "mean_min": round(min(means), 1), "mean_max": round(max(means), 1),
        "max_consecutive_identical": max_consec_same,
    }

# ---- Main ----
def main():
    font_path = find_arabic_font()
    print("PROCESS_ID:", PROCESS_ID)
    print("FONT:", font_path)
    try:
        claim = wget_json("/api/next-for-video", "POST", {"process_id": PROCESS_ID})
    except RuntimeError as e:
        if "no_scripted_product" in str(e):
            print("NO_SCRIPTED_PRODUCT - exiting cleanly")
            sys.exit(0)
        raise
    prod = claim["product"]
    pid = prod["product_id"]
    print("CLAIMED:", pid, prod["title"][:60])
    try:
        extra = {}
        try:
            extra = json.loads(prod.get("extra_json") or "{}")
        except Exception as e:
            raise RuntimeError(f"extra_bad: {e}")
        ai = extra.get("ai") or {}
        long_script = ai.get("video_script") or prod.get("title") or "منتج رائع"
        short_script = ai.get("short_script") or long_script
        imgs = []
        try:
            imgs = json.loads(prod.get("images") or "[]")
        except Exception as e:
            raise RuntimeError(f"images_bad: {e}")
        if not isinstance(imgs, list) or not imgs:
            raise RuntimeError("no_images")
        paths = []
        for i, u in enumerate(imgs[:6]):
            pth = os.path.join(RUN_DIR, f"img_{i}.bin")
            try:
                dl_image(u, pth)
                paths.append(pth)
            except Exception as e:
                print(f"IMG_FAIL: {u[:80]} - {str(e)[:80]}")
        if not paths:
            raise RuntimeError("all_images_failed")
        print("BUILDING long...")
        build_video(paths, long_script, "long_video.mp4", 1280, 720, font_path)
        ql = verify_video("long_video.mp4", 1280, 720, 10)
        print("LONG_QA_OK:", json.dumps(ql))
        print("BUILDING short...")
        build_video(paths, short_script, "short_video.mp4", 720, 1280, font_path)
        qs = verify_video("short_video.mp4", 720, 1280, 8)
        print("SHORT_QA_OK:", json.dumps(qs))
        qa = {"long_video": ql, "short_video": qs, "process_id": PROCESS_ID}
        wget_json("/api/mark-video-ready", "POST",
                  {"product_id": pid, "process_id": PROCESS_ID, "qa": qa})
        with open("work/result_info.json", "w", encoding="utf-8") as f:
            json.dump({"product_id": pid, "title": prod.get("title"),
                       "ai": ai, "qa": qa, "process_id": PROCESS_ID},
                      f, ensure_ascii=False, indent=2)
        print("PIPELINE_OK:", pid)
    except Exception as e:
        print("PIPELINE_FAIL:", str(e))
        try:
            wget_json("/api/mark-failed", "POST",
                      {"product_id": pid, "reason": str(e)[:400], "terminal": False})
        except Exception as ee:
            print("mark_failed_also:", ee)
        raise

if __name__ == "__main__":
    main()
