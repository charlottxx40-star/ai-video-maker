# arabic_test.py — اختبار الكتابة العربية قبل بناء الفيديو الكامل
import os, subprocess, sys

TEST_TEXT_1 = "هذا اختبار للكتابة العربية بخط واضح"
TEST_TEXT_2 = "شنطة أدوية عائلية بسعر 11$ فقط، اطلبها الآن"
TEST_TEXT_3 = "تعرف ليش؟ لأنها عملية وقوية ومريحة جداً"

ASS_CONTENT = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720
WrapStyle: 0
ScaledBorderAndShadow: yes

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Noto Sans Arabic,52,&H00FFFFFF,&H000000FF,&H00000000,&H80000000,-1,0,0,0,100,100,0,0,1,3,1,2,40,40,60,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
Dialogue: 0,0:00:00.00,0:00:02.00,Default,,0,0,0,,{}
Dialogue: 0,0:00:02.00,0:00:04.00,Default,,0,0,0,,{}
Dialogue: 0,0:00:04.00,0:00:06.00,Default,,0,0,0,,{}
""".format(TEST_TEXT_1, TEST_TEXT_2, TEST_TEXT_3)

def main():
    try:
        r = subprocess.run(["ffmpeg", "-version"], capture_output=True)
        if r.returncode != 0:
            print("FAIL: ffmpeg not working"); sys.exit(1)
    except FileNotFoundError:
        print("FAIL: ffmpeg not installed"); sys.exit(1)

    r = subprocess.run(["ffmpeg", "-filters"], capture_output=True, text=True)
    if "ass" not in r.stdout.lower() and "subtitles" not in r.stdout.lower():
        print("FAIL: libass filter missing from ffmpeg"); sys.exit(1)

    r = subprocess.run(["fc-list", ":lang=ar"], capture_output=True, text=True)
    if not r.stdout.strip():
        print("FAIL: no Arabic font installed"); sys.exit(1)
    print("ARABIC FONTS:")
    print(r.stdout[:600])

    with open("test.ass", "w", encoding="utf-8") as f:
        f.write(ASS_CONTENT)
    print("WROTE test.ass")

    cmd = [
        "ffmpeg", "-y",
        "-f", "lavfi", "-i", "color=black:s=1280x720:d=6",
        "-vf", "ass=test.ass",
        "-c:v", "libx264", "-preset", "veryfast", "-crf", "20",
        "-pix_fmt", "yuv420p",
        "-t", "6",
        "arabic_test.mp4"
    ]
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        print("FAIL: ffmpeg failed")
        print(r.stderr[-1000:])
        sys.exit(1)
    print("RENDERED arabic_test.mp4")

    for sec in [1, 3, 5]:
        subprocess.run([
            "ffmpeg", "-y",
            "-ss", str(sec),
            "-i", "arabic_test.mp4",
            "-frames:v", "1",
            f"arabic_test_{sec:02d}.png"
        ], capture_output=True)

    print("SUCCESS — open these files:")
    print("  arabic_test_01.png  (first phrase)")
    print("  arabic_test_03.png  (second phrase)")
    print("  arabic_test_05.png  (third phrase)")
    print("  arabic_test.mp4     (full video)")

if __name__ == "__main__":
    main()
