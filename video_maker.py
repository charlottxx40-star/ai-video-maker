import os
import re
import json
import math
import asyncio
import subprocess
from collections import deque
import requests
import numpy as np
import edge_tts
from PIL import Image, ImageDraw, ImageFilter, ImageFont

WORKER_URL = "https://enes3.ans-alhsen1.workers.dev/api/products"
FONT_URL = "https://github.com/google/fonts/raw/main/ofl/amiri/Amiri-Bold.ttf"
VOICE = "ar-SA-HamedNeural"

os.makedirs("work/fonts", exist_ok=True)
FONT_PATH = "work/fonts/Amiri-Bold.ttf"

def download_file(url, path):
    r = requests.get(url, timeout=60, headers={"User-Agent": "Mozilla/5.0"})
    r.raise_for_status()
    with open(path, "wb") as f:
        f.write(r.content)

def prepare_font():
    if not os.path.exists(FONT_PATH):
        download_file(FONT_URL, FONT_PATH)

def clean_text(t):
    t = (t or "").replace("\\n", " ").replace("\\r", " ")
    t = re.sub(r"[\U00010000-\U0010ffff]", " ", t)
    t = re.sub(r"[\*#_`\"\\]+", " ", t)
    t = re.sub(r"\([^)]*\)", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def extract_voiceover(text):
    t = clean_text(text)
    t = re.sub(r"المشهد\s*\d+[^:]*:", " ", t)
    t = re.sub(r"نص على الشاشة\s*:", " ", t)
    t = re.sub(r"التعليق الصوتي\s*:", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return t or "منتج مميز وعملي بسعر رائع، اطلبه الآن من الرابط في الوصف."

def split_sentences(text, max_words=7):
    words = text.split()
    chunks = []
    cur = []
    for w in words:
        cur.append(w)
        if len(cur) >= max_words or w.endswith((".", "!", "?", "؟", "،", ";")):
            chunks.append(" ".join(cur))
            cur = []
    if cur:
        chunks.append(" ".join(cur))
    return chunks or [text]

async def tts_async(text, out_mp3):
    comm = edge_tts.Communicate(text, VOICE)
    await comm.save(out_mp3)

def get_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path
    ]).decode().strip()
    return max(float(out), 2.0)

def extract_foreground(img_path, size):
    w, h = size
    im = Image.open(img_path).convert("RGBA")
    bw, bh = im.size
    scale = max(w / bw, h / bh)
    nw, nh = int(bw * scale), int(bh * scale)
    im = im.resize((nw, nh), Image.LANCZOS)
    left = (nw - w) // 2
    top = (nh - h) // 2
    im = im.crop((left, top, left + w, top + h))

    arr = np.array(im.convert("RGB"))
    small = np.array(im.convert("RGB").resize((128, 128), Image.BILINEAR)).astype(np.int32)
    corners = np.concatenate([
        small[0, 0], small[0, -1], small[-1, 0], small[-1, -1]
    ], axis=0)
    bg = np.median(corners, axis=0)
    dist = np.sqrt(((small - bg) ** 2).sum(axis=2))
    bg_mask = dist < 38.0

    visited = np.zeros_like(bg_mask, dtype=bool)
    q = deque()
    for x in range(128):
        if bg_mask[0, x]: q.append((0, x)); visited[0, x] = True
        if bg_mask[127, x]: q.append((127, x)); visited[127, x] = True
    for y in range(128):
        if bg_mask[y, 0]: q.append((y, 0)); visited[y, 0] = True
        if bg_mask[y, 127]: q.append((y, 127)); visited[y, 127] = True
    while q:
        cy, cx = q.popleft()
        for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
            ny, nx = cy + dy, cx + dx
            if 0 <= ny < 128 and 0 <= nx < 128 and not visited[ny, nx] and bg_mask[ny, nx]:
                visited[ny, nx] = True
                q.append((ny, nx))

    fg_alpha = (~visited).astype(np.uint8) * 255
    alpha_img = Image.fromarray(fg_alpha, mode="L").resize((w, h), Image.BILINEAR)
    alpha_img = alpha_img.filter(ImageFilter.GaussianBlur(radius=2.5))
    im.putalpha(alpha_img)
    return im

def compose_layers(img_path, size, out_bg, out_fg):
    w, h = size
    base = Image.open(img_path).convert("RGB")
    bw, bh = base.size
    scale = max(w / bw, h / bh) * 1.18
    nw, nh = int(bw * scale), int(bh * scale)
    bg = base.resize((nw, nh), Image.LANCZOS)
    left = (nw - w) // 2
    top = (nh - h) // 2
    bg = bg.crop((left, top, left + w, top + h))
    bg = bg.filter(ImageFilter.GaussianBlur(radius=24))
    bg = Image.blend(bg, Image.new("RGB", (w, h), (10, 15, 28)), 0.35)
    bg.save(out_bg)

    fg = extract_foreground(img_path, size)
    fg_w = int(w * 0.78) if w >= h else int(w * 0.90)
    fg_h = int(fg.height * (fg_w / fg.width))
    fg = fg.resize((fg_w, fg_h), Image.LANCZOS)
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    px = (w - fg_w) // 2
    py = (h - fg_h) // 2 - int(h * 0.03)
    canvas.paste(fg, (px, py), fg)
    canvas.save(out_fg)

def write_ass(sentences, total_dur, out_ass, size):
    w, h = size
    fs = 44 if w >= h else 52
    margin_v = 70 if w >= h else 140
    header = (
        "[Script Info]\nScriptType: v4.00+\n"
        f"PlayResX: {w}\nPlayResY: {h}\nWrapStyle: 2\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, "
        "OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, "
        "ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, "
        "Alignment, MarginL, MarginR, MarginV, Encoding\n"
        f"Style: Default,Amiri,{fs},&H00FFFFFF,&H00FFFFFF,&H00101828,"
        f"&H99101828,-1,0,0,0,100,100,0,0,3,8,0,2,40,40,{margin_v},1\n\n"
        "[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
    )
    def fmt(t):
        t = max(0, t)
        hh = int(t // 3600); mm = int((t % 3600) // 60); ss = t % 60
        return f"{hh}:{mm:02d}:{ss:05.2f}"
    n = max(1, len(sentences))
    seg = total_dur / n
    lines = []
    for i, s in enumerate(sentences):
        st = i * seg
        en = (i + 1) * seg
        safe = s.replace("\n", " ").replace("{", "(").replace("}", ")")
        lines.append(f"Dialogue: 0,{fmt(st)},{fmt(en)},Default,,0,0,0,,{safe}")
    with open(out_ass, "w", encoding="utf-8") as f:
        f.write(header + "\n".join(lines))

def build_video(images, script_text, out_mp4, size):
    prepare_font()
    voice_text = extract_voiceover(script_text)
    audio_mp3 = f"work/{os.path.basename(out_mp4)}_voice.mp3"
    asyncio.run(tts_async(voice_text, audio_mp3))
    total_dur = get_duration(audio_mp3)

    num_scenes = max(4, min(14, math.ceil(total_dur / 4.5)))
    seg_dur = total_dur / num_scenes
    w, h = size
    fps = 25
    frames = max(int(seg_dur * fps), 25)

    clips = []
    for i in range(num_scenes):
        src = images[i % len(images)]
        bg_p = f"work/{os.path.basename(out_mp4)}_bg_{i}.jpg"
        fg_p = f"work/{os.path.basename(out_mp4)}_fg_{i}.png"
        compose_layers(src, size, bg_p, fg_p)

        clip = f"work/{os.path.basename(out_mp4)}_clip_{i}.mp4"
        ang = "0.028*sin(2*PI*t/6)" if i % 2 == 0 else "-0.028*sin(2*PI*t/6)"
        dx = "18*cos(t*0.8)" if i % 2 == 0 else "-18*cos(t*0.8)"
        dy = "14*sin(t*0.9)"

        bg_vf = (
            f"scale={int(w*1.15)}:{int(h*1.15)}:force_original_aspect_ratio=increase,"
            f"crop={w}:{h},"
            f"zoompan=z='min(zoom+0.0008,1.12)':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
            f"d={frames}:s={w}x{h}:fps={fps}"
        )
        bg_clip = f"work/{os.path.basename(out_mp4)}_bgc_{i}.mp4"
        subprocess.run([
            "ffmpeg", "-y", "-loop", "1", "-i", bg_p, "-t", f"{seg_dur:.2f}",
            "-vf", bg_vf, "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "22", "-pix_fmt", "yuv420p", bg_clip
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        filter_complex = (
            f"[1:v]format=rgba,rotate='{ang}':ow=iw+80:oh=ih+80:c=none,"
            f"scale={int(w*0.82)}:-1[fg];"
            f"[0:v][fg]overlay=x='(W-w)/2+({dx})':y='(H-h)/2+({dy})':shortest=1,"
            f"format=yuv420p[v]"
        )
        subprocess.run([
            "ffmpeg", "-y", "-i", bg_clip, "-loop", "1", "-i", fg_p,
            "-t", f"{seg_dur:.2f}", "-filter_complex", filter_complex,
            "-map", "[v]", "-c:v", "libx264", "-preset", "veryfast",
            "-crf", "22", clip
        ], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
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

    sentences = split_sentences(voice_text, max_words=7)
    ass_path = f"work/{os.path.basename(out_mp4)}.ass"
    write_ass(sentences, total_dur, ass_path, size)

    subprocess.run([
        "ffmpeg", "-y", "-i", silent, "-i", audio_mp3,
        "-vf", f"subtitles={ass_path}:fontsdir=work/fonts",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22",
        "-c:a", "aac", "-b:a", "192k", "-shortest", out_mp4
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
    print("DONE 2.5D: long_video.mp4 & short_video.mp4")

if __name__ == "__main__":
    main()
