import os
import re
import json
import math
import asyncio
import subprocess
import requests
import edge_tts
from PIL import Image, ImageDraw, ImageFont

WORKER_URL = "https://enes3.ans-alhsen1.workers.dev/api/products"
FONT_PATH = "Amiri-Regular.ttf"
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/amiri/Amiri-Regular.ttf"
VOICE = "ar-SA-HamedNeural"

os.makedirs("work", exist_ok=True)

def download_file(url, path):
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)

def prepare_font():
    if not os.path.exists(FONT_PATH):
        download_file(FONT_URL, FONT_PATH)

def shape_ar(text):
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        return get_display(arabic_reshaper.reshape(text))
    except Exception:
        return text

def clean_text(t):
    t = (t or "").replace("\\n", "\n").replace("\\r", "\n")
    t = re.sub(r"[\U00010000-\U0010ffff]", "", t)
    t = re.sub(r"[\*#_`]+", " ", t)
    t = t.replace('"', "").replace("\\", "")
    return t.strip()

def extract_voiceover(text):
    text = clean_text(text)
    parts = re.findall(r"التعليق الصوتي\s*:\s*([^\n]+)", text)
    if parts:
        vo = " ".join(parts)
    else:
        vo = re.sub(r"المشهد\s*\d+[^:]*:\s*", " ", text)
        vo = re.sub(r"نص على الشاشة\s*:\s*[^\n]+", " ", vo)
    vo = re.sub(r"\([^)]*\)", " ", vo)
    vo = re.sub(r"\s+", " ", vo).strip()
    return vo or "منتج مميز وعملي بسعر رائع، اطلبه الآن من الرابط في الوصف."

def split_chunks(text, n):
    words = text.split()
    if not words:
        return [""] * n
    if n <= 1:
        return [text]
    size = max(1, math.ceil(len(words) / n))
    chunks = []
    for i in range(0, len(words), size):
        chunks.append(" ".join(words[i:i + size]))
    while len(chunks) < n:
        chunks.append(chunks[-1] if chunks else "")
    return chunks[:n]

async def tts_async(text, out_mp3):
    comm = edge_tts.Communicate(text, VOICE)
    await comm.save(out_mp3)

def get_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path
    ]).decode().strip()
    return max(float(out), 2.0)

def wrap_text(text, max_chars=36):
    words = text.split()
    lines, cur = [], ""
    for w in words:
        if len(cur) + len(w) + 1 <= max_chars:
            cur = (cur + " " + w).strip()
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines[:3]

def compose_image(img_path, caption, size, out_path):
    w, h = size
    base = Image.open(img_path).convert("RGB")
    bw, bh = base.size
    scale = max(w / bw, h / bh)
    nw, nh = int(bw * scale), int(bh * scale)
    base = base.resize((nw, nh), Image.LANCZOS)
    left = (nw - w) // 2
    top = (nh - h) // 2
    base = base.crop((left, top, left + w, top + h))

    if not caption:
        base.save(out_path)
        return

    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    font_size = int(w * 0.042) if w >= h else int(w * 0.055)
    font_size = max(28, min(font_size, 50))
    font = ImageFont.truetype(FONT_PATH, font_size)

    lines = wrap_text(caption, 36 if w >= h else 24)
    shaped = [shape_ar(l) for l in lines]
    line_h = font_size + 14
    total_h = len(shaped) * line_h + 28
    margin = int(w * 0.05)
    bar_y = h - total_h - int(h * 0.07)

    draw.rounded_rectangle(
        [margin, bar_y, w - margin, bar_y + total_h],
        radius=20,
        fill=(15, 23, 42, 205)
    )
    y = bar_y + 14
    for sl in shaped:
        bbox = draw.textbbox((0, 0), sl, font=font)
        tw = bbox[2] - bbox[0]
        x = (w - tw) // 2
        draw.text((x, y), sl, font=font, fill=(255, 255, 255, 255))
        y += line_h

    comp = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    comp.save(out_path)

def make_zoom_clip(img_path, dur, size, out_path, zoom_in=True):
    w, h = size
    fps = 25
    frames = max(int(dur * fps), 25)
    if zoom_in:
        z = "min(zoom+0.0010,1.14)"
    else:
        z = "if(lte(zoom,1.0),1.14,max(1.0,zoom-0.0010))"
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},"
        f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={frames}:s={w}x{h}:fps={fps},format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", img_path,
        "-t", f"{dur:.2f}", "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", out_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def build_video(images, script_text, out_mp4, size):
    prepare_font()
    voice_text = extract_voiceover(script_text)
    audio_mp3 = f"work/{os.path.basename(out_mp4)}_voice.mp3"
    asyncio.run(tts_async(voice_text, audio_mp3))
    total_dur = get_duration(audio_mp3)

    num_scenes = max(4, min(18, math.ceil(total_dur / 4.5)))
    captions = split_chunks(voice_text, num_scenes)
    seg_dur = total_dur / num_scenes

    clips = []
    for i in range(num_scenes):
        img_src = images[i % len(images)]
        caption = captions[i] if i < len(captions) else ""
        comp_img = f"work/{os.path.basename(out_mp4)}_frame_{i}.jpg"
        compose_image(img_src, caption, size, comp_img)
        clip = f"work/{os.path.basename(out_mp4)}_clip_{i}.mp4"
        make_zoom_clip(comp_img, seg_dur, size, clip, zoom_in=(i % 2 == 0))
        clips.append(clip)

    list_file = f"work/{os.path.basename(out_mp4)}_list.txt"
    with open(list_file, "w") as f:
        for c in clips:
            f.write(f"file '{os.path.abspath(c)}'\n")

    silent = f"work/{os.path.basename(out_mp4)}_silent.mp4"
    subprocess.run([
        "ffmpeg", "-y", "-f", "concat", "-safe", "0", "-i", list_file,
        "-c", "copy", silent
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    subprocess.run([
        "ffmpeg", "-y", "-i", silent, "-i", audio_mp3,
        "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4
    ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def main():
    prepare_font()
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
        print("No scripted product found. Run /api/ai-now first.")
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

    build_video(img_paths, long_text, "long_video.mp4", (1280, 720))
    build_video(img_paths, short_text, "short_video.mp4", (720, 1280))

    with open("work/result_info.json", "w", encoding="utf-8") as f:
        json.dump({
            "product_id": prod.get("product_id"),
            "title": prod.get("title"),
            "long_video": "long_video.mp4",
            "short_video": "short_video.mp4"
        }, f, ensure_ascii=False, indent=2)
    print("DONE: long_video.mp4 & short_video.mp4")

if __name__ == "__main__":
    main()
