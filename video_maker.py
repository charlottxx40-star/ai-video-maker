import os
import re
import json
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
    t = re.sub(r"\([^)]*\)", " ", t or "")
    t = re.sub(r"[\*#_`]+", " ", t)
    t = re.sub(r"\s+", " ", t)
    return t.strip()

def make_card(text, out_path, size=(1280, 720), font_size=48, bg=(15, 23, 42)):
    img = Image.new("RGB", size, bg)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(FONT_PATH, font_size)
    shaped = shape_ar(text)
    bbox = draw.textbbox((0, 0), shaped, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size[0] - w) // 2
    y = (size[1] - h) // 2
    draw.text((x, y), shaped, font=font, fill=(226, 232, 240))
    img.save(out_path)

async def tts_async(text, out_mp3):
    comm = edge_tts.Communicate(text, VOICE)
    await comm.save(out_mp3)

def get_duration(path):
    out = subprocess.check_output([
        "ffprobe", "-v", "error", "-show_entries",
        "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", path
    ]).decode().strip()
    return max(float(out), 2.0)

def make_zoom_clip(img_path, dur, size, out_path, zoom_in=True):
    w, h = size
    frames = int(dur * 25)
    if zoom_in:
        z = "min(zoom+0.0012,1.18)"
    else:
        z = "if(lte(zoom,1.0),1.18,max(1.0,zoom-0.0012))"
    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase,"
        f"crop={w}:{h},"
        f"zoompan=z='{z}':x='iw/2-(iw/zoom/2)':y='ih/2-(ih/zoom/2)':"
        f"d={frames}:s={w}x{h}:fps=25,format=yuv420p"
    )
    cmd = [
        "ffmpeg", "-y", "-loop", "1", "-i", img_path,
        "-t", str(dur), "-vf", vf,
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", out_path
    ]
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def build_video(images, script_text, out_mp4, size, card_path, music_volume=0):
    prepare_font()
    audio_mp3 = "work/voice.mp3"
    asyncio.run(tts_async(script_text, audio_mp3))
    total_dur = get_duration(audio_mp3)
    make_card(script_text[:120], card_path, size=size, font_size=44)
    use_imgs = [card_path] + images[:6]
    if len(use_imgs) < 3:
        use_imgs = use_imgs + [card_path] * (3 - len(use_imgs))
    seg_dur = total_dur / len(use_imgs)
    clips = []
    for i, im in enumerate(use_imgs):
        clip = f"work/clip_{os.path.basename(out_mp4)}_{i}.mp4"
        make_zoom_clip(im, seg_dur, size, clip, zoom_in=(i % 2 == 0))
        clips.append(clip)
    list_file = f"work/list_{os.path.basename(out_mp4)}.txt"
    with open(list_file, "w") as f:
        for c in clips:
            f.write(f"file '{os.path.abspath(c)}'\n")
    silent = f"work/silent_{os.path.basename(out_mp4)}.mp4"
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
    long_text = clean_text(ai.get("video_script") or prod.get("title") or "منتج رائع")
    short_text = clean_text(ai.get("short_script") or long_text[:200])
    imgs_raw = json.loads(prod.get("images") or "[]")
    img_paths = []
    for i, u in enumerate(imgs_raw[:6]):
        ext = ".jpg"
        pth = f"work/img_{i}{ext}"
        try:
            download_file(u, pth)
            img_paths.append(pth)
        except Exception as e:
            print("Image fail:", u, e)
    build_video(img_paths, long_text, "long_video.mp4", (1280, 720), "work/card_long.jpg")
    build_video(img_paths, short_text, "short_video.mp4", (720, 1280), "work/card_short.jpg")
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
