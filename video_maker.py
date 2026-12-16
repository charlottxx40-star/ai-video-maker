import os
import re
import json
import math
import wave
import asyncio
import subprocess
import numpy as np
import cv2
import requests
import onnxruntime as ort
import edge_tts
from PIL import Image, ImageDraw, ImageFont
import arabic_reshaper
from bidi.algorithm import get_display

WORKER_URL = "https://enes3.ans-alhsen1.workers.dev/api/products"
VOICE = "ar-SA-HamedNeural"
FONT_PATH = "work/fonts/Almarai-Bold.ttf"
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/almarai/Almarai-Bold.ttf"
MODEL_PATH = "work/depth_model.onnx"
MODEL_URL = "https://huggingface.co/onnx-community/depth-anything-v2-small/resolve/main/onnx/model.onnx"

os.makedirs("work/fonts", exist_ok=True)

def download_file(url, path):
    r = requests.get(url, timeout=120, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)

def prepare_font():
    if not os.path.exists(FONT_PATH):
        try:
            download_file(FONT_URL, FONT_PATH)
        except Exception:
            fallback = "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"
            if os.path.exists(fallback):
                import shutil
                shutil.copy(fallback, FONT_PATH)

def shape_ar(text):
    try:
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text

def clean_text(t):
    t = (t or "").replace("\\n", " ").replace("\\r", " ")
    t = re.sub(r"[\U00010000-\U0010ffff]", " ", t)
    t = re.sub(r"[\*#_`\"\\]+", " ", t)
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"المشهد\s*\d+[^:]*:", " ", t)
    t = re.sub(r"نص على الشاشة\s*:", " ", t)
    t = re.sub(r"التعليق الصوتي\s*:", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t

def extract_voiceover(text):
    t = clean_text(text)
    return t or "منتج مميز وعملي بسعر رائع، اطلبه الآن من الرابط في الوصف."

async def tts_async(text, out_mp3):
    comm = edge_tts.Communicate(text, VOICE, rate="+8%")
    await comm.save(out_mp3)

def get_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path
    ]).decode().strip()
    return max(float(out), 2.0)

def make_pad_wav(out_wav, duration):
    sr = 44100
    n = int(sr * duration)
    t = np.arange(n, dtype=np.float32) / sr
    chords = [
        [110.0, 261.63, 329.63, 493.88],
        [87.31, 220.0, 261.63, 329.63],
        [130.81, 329.63, 392.0, 493.88],
        [98.0, 246.94, 293.66, 329.63]
    ]
    sig = np.zeros(n, dtype=np.float32)
    seg_len = max(1, int(sr * 4.0))
    for i in range(0, n, seg_len):
        end = min(n, i + seg_len)
        tt = t[i:end]
        ch = chords[(i // seg_len) % len(chords)]
        env = np.minimum(1.0, (tt - tt[0]) / 0.8) * np.minimum(1.0, (tt[-1] - tt) / 0.8) if end - i > 1 else 1.0
        part = np.zeros(end - i, dtype=np.float32)
        for f in ch:
            part += 0.25 * np.sin(2 * np.pi * f * tt) + 0.08 * np.sin(2 * np.pi * f * 2 * tt)
        sig[i:end] = part * env
    sig = np.convolve(sig, np.ones(64, dtype=np.float32) / 64.0, mode="same")
    mx = np.max(np.abs(sig)) or 1.0
    sig = sig / mx * 0.08
    fade = min(int(sr * 1.2), n // 4)
    if fade > 0:
        sig[:fade] *= np.linspace(0, 1, fade, dtype=np.float32)
        sig[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)
    pcm = (np.clip(sig, -1, 1) * 32767).astype(np.int16)
    with wave.open(out_wav, "w") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

def get_depth_map(img_bgr, session, input_name, in_h, in_w):
    try:
        rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (in_w, in_h), interpolation=cv2.INTER_AREA)
        mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
        std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
        inp = (resized.astype(np.float32) / 255.0 - mean) / std
        inp = np.transpose(inp, (2, 0, 1))[None, ...]
        out = session.run(None, {input_name: inp})[0]
        d = np.squeeze(out).astype(np.float32)
        h, w = img_bgr.shape[:2]
        d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
        d = (d - d.min()) / (d.max() - d.min() + 1e-6)
        return d
    except Exception:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        blur = cv2.GaussianBlur(gray, (0, 0), 25)
        sal = np.abs(gray - blur)
        sal = cv2.GaussianBlur(sal, (0, 0), 15)
        return (sal - sal.min()) / (sal.max() - sal.min() + 1e-6)

def prepare_asset(img_path, size, session, input_name, in_h, in_w):
    W, H = size
    im = cv2.imread(img_path)
    bh, bw = im.shape[:2]
    scale = max(W / bw, H / bh) * 1.12
    nw, nh = int(bw * scale), int(bh * scale)
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LANCZOS4)
    left = max(0, (nw - W) // 2)
    top = max(0, (nh - H) // 2)
    im = im[top:top + H, left:left + W]

    depth = get_depth_map(im, session, input_name, in_h, in_w)
    du8 = (depth * 255).astype(np.uint8)
    try:
        t_otsu, _ = cv2.threshold(du8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thr = float(np.clip(t_otsu / 255.0, 0.30, 0.68))
    except Exception:
        thr = float(np.percentile(depth, 50))
    alpha = np.clip((depth - (thr - 0.10)) / 0.20, 0.0, 1.0)
    alpha = cv2.GaussianBlur(alpha, (0, 0), 9)

    ys, xs = np.mgrid[0:H, 0:W].astype(np.float32)
    cx, cy = W / 2.0, H / 2.0
    center_weight = np.exp(-(((xs - cx) / (W * 0.48)) ** 2 + ((ys - cy) / (H * 0.48)) ** 2))
    alpha = np.clip(alpha * (0.55 + 0.45 * center_weight), 0.0, 1.0)

    bg = cv2.GaussianBlur(im, (0, 0), 35)
    vignette = np.clip(1.0 - 0.55 * (((xs - cx) / (W * 0.65)) ** 2 + ((ys - cy) / (H * 0.65)) ** 2), 0.25, 1.0)
    bg = (bg.astype(np.float32) * vignette[..., None]).astype(np.uint8)
    bg = cv2.convertScaleAbs(bg, alpha=0.75, beta=-10)

    fg_rgba = np.dstack([im, (alpha * 255).astype(np.uint8)])
    return bg, fg_rgba

def split_captions(text, max_words=5, max_chars=26):
    text = clean_text(text)
    raw = re.split(r"(?<=[.!؟،;])\s+", text)
    chunks = []
    for seg in raw:
        words = seg.split()
        cur = []
        for w in words:
            trial = " ".join(cur + [w])
            if cur and (len(cur) >= max_words or len(trial) > max_chars):
                chunks.append(" ".join(cur))
                cur = [w]
            else:
                cur.append(w)
        if cur:
            chunks.append(" ".join(cur))
    return chunks or [text]

def wrap_lines(text, max_chars=22):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        trial = (cur + " " + w).strip()
        if len(trial) <= max_chars:
            cur = trial
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    if len(lines) > 2:
        lines = [lines[0], " ".join(lines[1:])]
    return lines

def render_caption_img(text, size, font):
    W, H = size
    im = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(im)
    max_chars = 32 if W >= H else 22
    lines = wrap_lines(text, max_chars)
    shaped = [shape_ar(l) for l in lines]
    fs = font.size
    line_h = fs + 14
    box_h = len(shaped) * line_h + 36
    box_w = 0
    for sl in shaped:
        bb = draw.textbbox((0, 0), sl, font=font)
        box_w = max(box_w, bb[2] - bb[0])
    box_w = min(W - 60, box_w + 64)
    x0 = (W - box_w) // 2
    y_bottom = H - (60 if W >= H else 190)
    y0 = y_bottom - box_h
    draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + box_h], radius=18, fill=(10, 15, 28, 210), outline=(255, 255, 255, 45), width=2)
    y = y0 + 16
    for sl in shaped:
        bb = draw.textbbox((0, 0), sl, font=font)
        tw = bb[2] - bb[0]
        draw.text(((W - tw) // 2, y), sl, font=font, fill=(255, 255, 255, 255))
        y += line_h
    return im

def warp_fg_3d(fg_rgba, ax, ay, az, tx, ty, scale, out_size):
    H, W = out_size
    h, w = fg_rgba.shape[:2]
    pts3d = np.array([[-w/2, -h/2, 0], [w/2, -h/2, 0], [w/2, h/2, 0], [-w/2, h/2, 0]], dtype=np.float32) * scale
    cx, sx = math.cos(ax), math.sin(ax)
    cy, sy = math.cos(ay), math.sin(ay)
    cz, sz = math.cos(az), math.sin(az)
    Rx = np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]], dtype=np.float32)
    Ry = np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]], dtype=np.float32)
    Rz = np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]], dtype=np.float32)
    R = Rz @ Ry @ Rx
    rot = pts3d @ R.T
    f = W * 1.45
    z_cam = rot[:, 2] + f * 1.15
    proj_x = f * rot[:, 0] / z_cam + W / 2 + tx
    proj_y = f * rot[:, 1] / z_cam + H / 2 + ty
    dst = np.stack([proj_x, proj_y], axis=1).astype(np.float32)
    src = np.array([[0,0],[w,0],[w,h],[0,h]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(fg_rgba, M, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0,0,0,0))

def build_video(images, script_text, out_mp4, size, session, input_name, in_h, in_w):
    prepare_font()
    W, H = size
    voice_text = extract_voiceover(script_text)
    audio_mp3 = f"work/{os.path.basename(out_mp4)}_voice.mp3"
    asyncio.run(tts_async(voice_text, audio_mp3))
    total_dur = get_duration(audio_mp3)
    pad_wav = f"work/{os.path.basename(out_mp4)}_pad.wav"
    make_pad_wav(pad_wav, total_dur)

    assets = []
    for p in images:
        assets.append(prepare_asset(p, size, session, input_name, in_h, in_w))

    font_size = 42 if W >= H else 46
    font = ImageFont.truetype(FONT_PATH, font_size)
    cap_texts = split_captions(voice_text, 5, 32 if W >= H else 22)
    cap_imgs = [render_caption_img(t, size, font) for t in cap_texts]
    cap_arrs = [np.array(im) for im in cap_imgs]

    num_scenes = max(4, min(12, math.ceil(total_dur / 4.5)))
    seg_dur = total_dur / num_scenes
    fps = 25
    total_frames = int(total_dur * fps)

    frame_dir = f"work/{os.path.basename(out_mp4)}_frames"
    os.makedirs(frame_dir, exist_ok=True)

    sweep_x = np.linspace(-1, 1, W, dtype=np.float32)
    sweep_y = np.linspace(-1, 1, H, dtype=np.float32)
    gx, gy = np.meshgrid(sweep_x, sweep_y)
    sweep_base = np.clip(1.0 - np.abs(gx * 0.8 + gy * 0.3), 0.0, 1.0)

    for fidx in range(total_frames):
        t = fidx / fps
        sidx = min(num_scenes - 1, int(t / seg_dur))
        t_local = t - sidx * seg_dur
        bg_img, fg_rgba = assets[sidx % len(assets)]

        bg_scale = 1.12 + 0.03 * math.sin(t_local * 0.8 + sidx)
        bg_tx = -25 * math.sin(t_local * 0.6 + sidx * 0.7)
        bg_ty = 15 * math.cos(t_local * 0.5 + sidx)
        M_bg = np.float32([[bg_scale, 0, (1 - bg_scale) * W / 2 + bg_tx],
                           [0, bg_scale, (1 - bg_scale) * H / 2 + bg_ty]])
        bg = cv2.warpAffine(bg_img, M_bg, (W, H), borderMode=cv2.BORDER_REFLECT)

        ay = 0.13 * math.sin(t_local * 1.1 + sidx * 1.3)
        ax = 0.05 * math.cos(t_local * 0.9 + sidx * 0.5)
        az = 0.02 * math.sin(t_local * 1.4 + sidx)
        tx = 24 * math.cos(t_local * 0.85 + sidx)
        ty = 16 * math.sin(t_local * 1.0 + sidx * 0.6)
        fg_warp = warp_fg_3d(fg_rgba, ax, ay, az, tx, ty, 0.95, (W, H))
        fg_a = fg_warp[..., 3:4].astype(np.float32) / 255.0
        fg_rgb = fg_warp[..., :3].astype(np.float32)

        sweep_pos = ((t * 0.35) % 2.0) - 1.0
        sweep = np.clip(1.0 - np.abs(gx * 0.8 + gy * 0.3 - sweep_pos), 0.0, 1.0) * sweep_base
        fg_rgb = np.clip(fg_rgb + sweep[..., None] * fg_a * 38.0, 0, 255)

        shadow_a = cv2.GaussianBlur(fg_a[..., 0], (0, 0), 28) * 0.5
        shadow_a = np.roll(np.roll(shadow_a, 24, axis=1), 30, axis=0)

        out = bg.astype(np.float32) * (1.0 - shadow_a[..., None] * 0.75)
        out = out * (1.0 - fg_a) + fg_rgb * fg_a

        n_caps = max(1, len(cap_arrs))
        cidx = min(n_caps - 1, int(t / total_dur * n_caps))
        c_start = cidx * (total_dur / n_caps)
        c_end = (cidx + 1) * (total_dur / n_caps)
        fade = 1.0
        if t - c_start < 0.18:
            fade = (t - c_start) / 0.18
        elif c_end - t < 0.18:
            fade = (c_end - t) / 0.18
        cap = cap_arrs[cidx].astype(np.float32)
        cap_a = (cap[..., 3:4] / 255.0) * fade
        out = out * (1.0 - cap_a) + cap[..., :3] * cap_a

        frame_path = os.path.join(frame_dir, f"frame_{fidx:05d}.png")
        Image.fromarray(np.clip(out, 0, 255).astype(np.uint8)).save(frame_path, compress_level=1)

    cmd = [
        "ffmpeg", "-y",
        "-framerate", str(fps), "-i", os.path.join(frame_dir, "frame_%05d.png"),
        "-i", audio_mp3, "-i", pad_wav,
        "-filter_complex", "[1:a]volume=1.0[v];[2:a]volume=0.12[p];[v][p]amix=inputs=2:duration=first[a]",
        "-map", "0:v", "-map", "[a]",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "21", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def load_depth_session():
    try:
        if not os.path.exists(MODEL_PATH):
            download_file(MODEL_URL, MODEL_PATH)
        sess = ort.InferenceSession(MODEL_PATH, providers=["CPUExecutionProvider"])
        meta = sess.get_inputs()[0]
        name = meta.name
        sh = meta.shape
        in_h = sh[2] if len(sh) > 3 and isinstance(sh[2], int) else 392
        in_w = sh[3] if len(sh) > 3 and isinstance(sh[3], int) else 392
        return sess, name, in_h, in_w
    except Exception as e:
        print("Depth model fallback:", e)
        return None, "", 392, 392

def main():
    prepare_font()
    sess, in_name, in_h, in_w = load_depth_session()
    res = requests.get(WORKER_URL, timeout=30)
    res.raise_for_status()
    products = res.json()
    if not isinstance(products, list) or not products:
        print("No products found")
        return
    prod = None
    for p in products:
        if p.get("status") == "scripted":
            prod = p
            break
    if not prod:
        print("No scripted product found.")
        return

    extra = json.loads(prod.get("extra_json") or "{}")
    ai = extra.get("ai") or {}
    long_text = ai.get("video_script") or prod.get("title") or "منتج رائع"
    short_text = ai.get("short_script") or long_text

    imgs_raw = json.loads(prod.get("images") or "[]")
    img_paths = []
    for i, u in enumerate(imgs_raw[:8]):
        pth = f"work/img_{i}.jpg"
        try:
            download_file(u, pth)
            img_paths.append(pth)
        except Exception as e:
            print("Image fail:", u, e)
    if not img_paths:
        print("No images downloaded")
        return

    build_video(img_paths, long_text, "long_video.mp4", (1280, 720), sess, in_name, in_h, in_w)
    build_video(img_paths, short_text, "short_video.mp4", (720, 1280), sess, in_name, in_h, in_w)

    with open("work/result_info.json", "w", encoding="utf-8") as f:
        json.dump({
            "product_id": prod.get("product_id"),
            "title": prod.get("title"),
            "long_video": "long_video.mp4",
            "short_video": "short_video.mp4",
            "style": "AI 2.5D depth parallax + 3D camera"
        }, f, ensure_ascii=False, indent=2)
    print("DONE FINAL 2.5D")

if __name__ == "__main__":
    main()
