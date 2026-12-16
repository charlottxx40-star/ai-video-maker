# video_maker.py v4
import os,io,re,json,math,wave,time,shutil,uuid,hashlib,asyncio,subprocess
import numpy as np
import cv2
import requests
import edge_tts
from PIL import Image,ImageDraw,ImageFont
import arabic_reshaper
from bidi.algorithm import get_display

WORKER_URL=os.environ.get("WORKER_URL","https://enes3.ans-alhsen1.workers.dev")
OWNER_KEY=os.environ.get("OWNER_KEY","")
VOICES=["ar-SA-HamedNeural","ar-EG-ShakirNeural","ar-SA-ZariyahNeural"]
FPS=25
PROCESS_ID=os.environ.get("PROCESS_ID",uuid.uuid4().hex[:12])
RUN_DIR=os.path.join("work","run_"+PROCESS_ID)
os.makedirs(RUN_DIR,exist_ok=True)
os.makedirs("work/fonts",exist_ok=True)

FONT_SYS=["/usr/share/fonts/truetype/hosny-amiri/Amiri-Bold.ttf","/usr/share/fonts/truetype/noto/NotoSansArabic-Bold.ttf","/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"]
FONT_DL=["https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf","https://raw.githubusercontent.com/google/fonts/main/ofl/almarai/Almarai-Bold.ttf"]

def hdr():
    h={"User-Agent":"Mozilla/5.0"}
    if OWNER_KEY:h["X-Owner-Key"]=OWNER_KEY
    return h

def wget_json(path,method="GET",body=None):
    url=WORKER_URL+path
    if method=="GET":r=requests.get(url,headers=hdr(),timeout=30)
    else:r=requests.post(url,headers={**hdr(),"Content-Type":"application/json"},data=json.dumps(body or {}),timeout=30)
    if not r.ok:raise RuntimeError(f"worker_{method}_{path}_{r.status_code}:{r.text[:200]}")
    d=r.json()
    if not d.get("ok"):raise RuntimeError(f"worker_{path}_not_ok:{json.dumps(d)[:300]}")
    return d

def resolve_font():
    for p in FONT_SYS:
        if os.path.exists(p) and os.path.getsize(p)>1000:return p
    dest="work/fonts/Amiri-Bold.ttf"
    if os.path.exists(dest) and os.path.getsize(dest)>1000:return dest
    for u in FONT_DL:
        try:
            r=requests.get(u,timeout=60,headers={"User-Agent":"Mozilla/5.0"})
            if r.ok and len(r.content)>50000:
                with open(dest,"wb") as f:f.write(r.content)
                return dest
        except Exception:pass
    raise RuntimeError("no_arabic_font")

def shape(t):return get_display(arabic_reshaper.reshape(t))

def clean(t):
    t=(t or "").replace("\\n"," ").replace("\\r"," ")
    t=re.sub(r"[\U00010000-\U0010ffff]"," ",t)
    t=re.sub(r"[\*#_`\"\\]+"," ",t)
    t=re.sub(r"\([^)]*\)"," ",t)
    t=re.sub(r"المشهد\s*\d+[^:]*:"," ",t)
    t=re.sub(r"نص على الشاشة\s*:"," ",t)
    t=re.sub(r"التعليق الصوتي\s*:"," ",t)
    return re.sub(r"\s+"," ",t).strip()

def split_caps(text):
    t=clean(text)
    parts=re.split(r"(?<=[.!؟،;])\s+",t)
    out=[]
    for seg in parts:
        w=seg.split()
        if not w:continue
        cur=[]
        for word in w:
            cur.append(word)
            if len(cur)>=8 or word.endswith((".","!","?","؟","،",";")):
                out.append(" ".join(cur));cur=[]
        if cur:out.append(" ".join(cur))
    return out or [t]

def tts_seg(text,out):
    last=None
    for v in VOICES:
        for _ in range(3):
            try:
                asyncio.run(edge_tts.Communicate(text,v,rate="+6%").save(out))
                if os.path.exists(out) and os.path.getsize(out)>800:return True
            except Exception as e:last=str(e);time.sleep(1.2)
    raise RuntimeError("tts_all_failed:"+str(last))

def probe(path):
    o=subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",path]).decode().strip()
    d=float(o)
    if d<0.5:raise RuntimeError("dur_small:"+o)
    return d

# FIX: memory-efficient pad — vectorized, no huge per-segment loops
def make_pad(dur):
    sr=44100
    n=max(int(sr*dur),sr)
    t=np.arange(n,dtype=np.float32)/sr
    chords=[[110.0,261.63,329.63,493.88],[87.31,220.0,261.63,329.63],[130.81,329.63,392.0,493.88],[98.0,246.94,293.66,329.63]]
    seg=int(sr*4)
    seg_idx=(np.arange(n)//seg).astype(np.int32)
    chord_idx=seg_idx%len(chords)
    sig=np.zeros(n,dtype=np.float32)
    for ci,chord in enumerate(chords):
        mask=chord_idx==ci
        if not mask.any():continue
        tt=t[mask]
        acc=np.zeros(tt.shape,dtype=np.float32)
        for f in chord:
            acc+=0.25*np.sin(2*np.pi*f*tt)+0.05*np.sin(2*np.pi*f*2*tt)
        sig[mask]=acc
    # Smooth at segment boundaries (fade in/out)
    for boundary in range(seg,n,seg):
        w=min(800,boundary,n-boundary)
        if w>0:
            sig[boundary-w:boundary]*=np.linspace(1,0,w,dtype=np.float32)
            sig[boundary:boundary+w]*=np.linspace(0,1,w,dtype=np.float32)
    sig=np.convolve(sig,np.ones(64,dtype=np.float32)/64,mode="same")
    mx=float(np.max(np.abs(sig))) or 1.0
    sig=sig/mx*0.07
    pcm=(np.clip(sig,-1,1)*32767).astype(np.int16)
    out=os.path.join(RUN_DIR,"pad.wav")
    with wave.open(out,"w") as wf:
        wf.setnchannels(1);wf.setsampwidth(2);wf.setframerate(sr);wf.writeframes(pcm.tobytes())
    return out

try:
    from rembg import remove as rembg_rm,new_session as rembg_ns
    _REMBG=None;HAS_REMBG=True
except Exception as e:
    HAS_REMBG=False;_REMBG=None;print("REMBG_UNAVAILABLE:",e)

def get_rembg():
    global _REMBG
    if _REMBG is None:_REMBG=rembg_ns("u2netp")
    return _REMBG

def isolate_orig(bgr):
    if not HAS_REMBG:raise RuntimeError("rembg_not_installed")
    rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
    out=rembg_rm(Image.fromarray(rgb),session=get_rembg())
    if isinstance(out,bytes):out=Image.open(io.BytesIO(out))
    arr=np.array(out)
    if arr.ndim!=3 or arr.shape[2]!=4:raise RuntimeError("rembg_bad_shape")
    a=arr[...,3].astype(np.float32)/255.0
    cov=float((a>0.5).mean())
    if cov<0.03 or cov>0.97:raise RuntimeError("rembg_bad_coverage:"+str(round(cov,3)))
    return np.dstack([arr[...,2],arr[...,1],arr[...,0],arr[...,3]])

def resize_fit(bgr,max_w,max_h):
    h,w=bgr.shape[:2];s=min(max_w/w,max_h/h)
    if s>=1.0:return bgr
    return cv2.resize(bgr,(int(w*s),int(h*s)),interpolation=cv2.INTER_LANCZOS4)

def prepare_asset(path,W,H):
    im=cv2.imread(path)
    if im is None:raise RuntimeError("img_read_fail:"+path)
    work=resize_fit(im,int(W*0.92),int(H*0.92))
    fg=isolate_orig(work)
    bg=cv2.resize(im,(W,H),interpolation=cv2.INTER_LANCZOS4)
    bg=cv2.GaussianBlur(bg,(0,0),45)
    bg=cv2.convertScaleAbs(bg,alpha=0.9,beta=10)
    ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
    cx,cy=W/2,H/2
    vig=np.clip(1.0-0.30*(((xs-cx)/(W*0.75))**2+((ys-cy)/(H*0.75))**2),0.45,1.0)
    bg=(bg.astype(np.float32)*vig[...,None]).astype(np.uint8)
    canvas=np.zeros((H,W,4),dtype=np.uint8)
    fh,fw=fg.shape[:2]
    x0=max(0,(W-fw)//2);y0=max(0,(H-fh)//2)
    canvas[y0:y0+fh,x0:x0+fw]=fg[:H-y0,:W-x0]
    return bg,canvas

def warp_3d(fg,W,H,ax,ay,az,tx,ty,scale):
    ax=max(-0.08,min(0.08,ax));ay=max(-0.14,min(0.14,ay));az=max(-0.015,min(0.015,az))
    h,w=fg.shape[:2]
    pts=np.array([[-w/2,-h/2,0],[w/2,-h/2,0],[w/2,h/2,0],[-w/2,h/2,0]],dtype=np.float32)*scale
    cx,sx=math.cos(ax),math.sin(ax);cy,sy=math.cos(ay),math.sin(ay);cz,sz=math.cos(az),math.sin(az)
    R=np.array([[cz,-sz,0],[sz,cz,0],[0,0,1]],dtype=np.float32)@np.array([[cy,0,sy],[0,1,0],[-sy,0,cy]],dtype=np.float32)@np.array([[1,0,0],[0,cx,-sx],[0,sx,cx]],dtype=np.float32)
    rot=pts@R.T;f=W*1.5;z=rot[:,2]+f*1.2
    px=f*rot[:,0]/z+W/2+tx;py=f*rot[:,1]/z+H/2+ty
    dst=np.stack([px,py],axis=1).astype(np.float32)
    src=np.array([[0,0],[w,0],[w,h],[0,h]],dtype=np.float32)
    return cv2.warpPerspective(fg,cv2.getPerspectiveTransform(src,dst),(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))

# FIX: handle single long words by character splitting
def wrap_by_pixel(text,font,max_w):
    words=text.split()
    lines=[];cur=""
    def text_w(s):
        bb=font.getbbox(shape(s));return bb[2]-bb[0]
    for w in words:
        trial=(cur+" "+w).strip()
        if text_w(trial)<=max_w:
            cur=trial;continue
        if cur:
            lines.append(cur);cur=""
        if text_w(w)<=max_w:
            cur=w;continue
        # word itself too wide -> split by characters
        chunk=""
        for ch in w:
            trial2=chunk+ch
            if text_w(trial2)<=max_w:
                chunk=trial2
            else:
                if chunk:lines.append(chunk)
                chunk=ch
        if chunk:cur=chunk
    if cur:lines.append(cur)
    return lines or [text]

# FIX: fallback never overflows; split lines if too many
def render_cap(text,W,H,fp):
    text=clean(text)
    if not text:return np.zeros((H,W,4),dtype=np.uint8)
    max_w=int(W*0.86);box_max_h=int(H*0.30)
    chosen=None
    for fs in range(48,13,-2):
        font=ImageFont.truetype(fp,fs)
        lines=wrap_by_pixel(text,font,max_w)
        line_h=fs+14;box_h=len(lines)*line_h+34
        if box_h<=box_max_h and len(lines)<=6:
            chosen=(fs,lines,line_h,box_h);break
    if chosen is None:
        # last resort: smallest font, then truncate lines to fit box height
        fs=14
        font=ImageFont.truetype(fp,fs)
        lines=wrap_by_pixel(text,font,max_w)
        line_h=fs+10;box_h=len(lines)*line_h+30
        # keep only what fits (still shows as much as possible)
        while box_h>box_max_h and len(lines)>1:
            lines=lines[:-1]
            box_h=len(lines)*line_h+30
        chosen=(fs,lines,line_h,box_h)
    fs,lines,line_h,box_h=chosen
    font=ImageFont.truetype(fp,fs)
    shaped=[shape(l) for l in lines]
    pil=Image.new("RGBA",(W,H),(0,0,0,0));draw=ImageDraw.Draw(pil)
    mw=0
    for s in shaped:
        bb=draw.textbbox((0,0),s,font=font);mw=max(mw,bb[2]-bb[0])
    bw=min(W-40,mw+64);x0=(W-bw)//2
    yb=H-(50 if W>=H else 170);y0=max(20,yb-box_h)
    draw.rounded_rectangle([x0,y0,x0+bw,y0+box_h],radius=18,fill=(12,18,30,220),outline=(255,255,255,70),width=2)
    y=y0+16
    for s in shaped:
        bb=draw.textbbox((0,0),s,font=font);tw=bb[2]-bb[0]
        draw.text(((W-tw)//2,y),s,font=font,fill=(255,255,255,255));y+=line_h
    a=np.array(pil)
    return np.dstack([a[...,2],a[...,1],a[...,0],a[...,3]])

def comp_frame(bg,fg,cap,t,sidx,ca,W,H):
    bs=1.08+0.03*math.sin(t*0.7+sidx)
    btx=-20*math.sin(t*0.6+sidx*0.7);bty=12*math.cos(t*0.5+sidx)
    M=np.float32([[bs,0,(1-bs)*W/2+btx],[0,bs,(1-bs)*H/2+bty]])
    b=cv2.warpAffine(bg,M,(W,H),borderMode=cv2.BORDER_REFLECT)
    ay=0.10*math.sin(t*1.0+sidx*1.2);ax=0.04*math.cos(t*0.85+sidx*0.6);az=0.012*math.sin(t*1.3+sidx)
    tx=16*math.cos(t*0.8+sidx);ty=12*math.sin(t*0.95+sidx*0.7)
    fw=warp_3d(fg,W,H,ax,ay,az,tx,ty,0.96)
    fa=fw[...,3].astype(np.float32)/255.0
    frgb=fw[...,:3].astype(np.float32)
    gx,gy=np.meshgrid(np.linspace(-1,1,W,dtype=np.float32),np.linspace(-1,1,H,dtype=np.float32))
    sp=((t*0.35)%2.0)-1.0
    sweep=np.clip(1.0-np.abs(gx*0.8+gy*0.3-sp),0.0,1.0)
    frgb=np.clip(frgb+(sweep*fa*28.0)[...,None],0,255)
    sh=cv2.GaussianBlur(fa,(0,0),26)*0.45
    sh=np.roll(np.roll(sh,22,axis=1),28,axis=0)
    out=b.astype(np.float32)*(1.0-(sh*0.7)[...,None])
    out=out*(1.0-fa[...,None])+frgb*fa[...,None]
    if cap is not None and ca>0.01:
        ca_=(cap[...,3].astype(np.float32)/255.0)*ca
        out=out*(1.0-ca_[...,None])+cap[...,:3].astype(np.float32)*ca_[...,None]
    return np.clip(out,0,255).astype(np.uint8)

def dl_image(url,dest):
    r=requests.get(url,timeout=60,headers={"User-Agent":"Mozilla/5.0"},stream=True)
    if r.status_code!=200:raise RuntimeError("img_http_%d"%r.status_code)
    ct=r.headers.get("Content-Type","").lower()
    if "image" not in ct:raise RuntimeError("not_image_ct:"+ct)
    content=r.content
    if len(content)<2000:raise RuntimeError("img_too_small")
    if len(content)>20000000:raise RuntimeError("img_too_large")
    if content[:2]==b"\xff\xd8" or content[:8]==b"\x89PNG\r\n\x1a\n" or (content[:4]==b"RIFF" and content[8:12]==b"WEBP"):
        with open(dest,"wb") as f:f.write(content);return
    raise RuntimeError("unknown_magic")

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for ch in iter(lambda:f.read(65536),b""):h.update(ch)
    return h.hexdigest()

# FIX: no fallback to video duration for missing audio info; use median brightness
def verify_video(path,exp_w,exp_h,min_d):
    if not os.path.exists(path):raise RuntimeError("missing:"+path)
    if os.path.getsize(path)<200000:raise RuntimeError("too_small:"+path)
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-print_format","json","-show_format","-show_streams",path]).decode())
    dur=float(info["format"]["duration"])
    v=[s for s in info["streams"] if s["codec_type"]=="video"]
    a=[s for s in info["streams"] if s["codec_type"]=="audio"]
    if not v:raise RuntimeError("no_video:"+path)
    if not a:raise RuntimeError("no_audio:"+path)
    if v[0]["width"]!=exp_w or v[0]["height"]!=exp_h:raise RuntimeError("bad_res:%dx%d vs %dx%d"%(v[0]["width"],v[0]["height"],exp_w,exp_h))
    if dur<min_d:raise RuntimeError("too_short:%.2f"%dur)
    # audio duration: use stream duration, else probe separate, else fail (no silent fallback)
    adur_raw=a[0].get("duration")
    if adur_raw is not None:
        adur=float(adur_raw)
    else:
        try:
            o2=subprocess.check_output(["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=duration","-of","default=noprint_wrappers=1:nokey=1",path]).decode().strip()
            adur=float(o2) if o2 else None
        except Exception:adur=None
    if adur is None:raise RuntimeError("audio_duration_unknown:"+path)
    if abs(adur-dur)>1.5:raise RuntimeError("av_desync:audio=%.2f video=%.2f"%(adur,dur))
    cap=cv2.VideoCapture(path);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))or 0
    samples=min(30,max(10,n//25)) if n>0 else 10;step=max(1,n//samples) if n>0 else 1
    means=[];idx=0
    while True:
        ok,fr=cap.read()
        if not ok:break
        if idx%step==0:means.append(float(fr.mean()))
        idx+=1
    cap.release()
    if not means:raise RuntimeError("no_frames")
    # FIX: brightness thresholds — allow dark scenes; reject only truly black/white
    if max(means)<5:raise RuntimeError("all_black:max=%.1f"%max(means))
    if min(means)>252:raise RuntimeError("all_white:min=%.1f"%min(means))
    black_count=sum(1 for m in means if m<3)
    if black_count>len(means)//2:raise RuntimeError("majority_black:%d/%d"%(black_count,len(means)))
    return {"ok":True,"duration_s":round(dur,2),"width":v[0]["width"],"height":v[0]["height"],"has_audio":True,"frames_sampled":len(means),"sha256":sha256_file(path),"process_id":PROCESS_ID,"audio_dur_s":round(adur,2),"mean_min":round(min(means),1),"mean_max":round(max(means),1)}

def build(paths,script,out_mp4,W,H,fp):
    assets=[prepare_asset(p,W,H) for p in paths]
    caps=split_caps(script)
    seg_dir=os.path.join(RUN_DIR,os.path.basename(out_mp4)+"_segs")
    if os.path.exists(seg_dir):shutil.rmtree(seg_dir)
    os.makedirs(seg_dir,exist_ok=True)
    seg_vids=[];seg_auds=[];total_audio=0.0;total_frames=0
    for i,cap in enumerate(caps):
        seg_mp3=os.path.join(seg_dir,"s_%03d.mp3"%i)
        tts_seg(cap,seg_mp3)
        d=probe(seg_mp3)
        seg_auds.append(seg_mp3);total_audio+=d
        # exact per-segment frame count from audio
        n_frames=max(int(round(d*FPS)),8)
        total_frames+=n_frames
        seg_sil=os.path.join(seg_dir,"s_%03d.mp4"%i)
        wr=cv2.VideoWriter(seg_sil,cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
        if not wr.isOpened():raise RuntimeError("writer_open_fail")
        cap_bgra=render_cap(cap,W,H,fp)
        bg,fg=assets[i%len(assets)]
        for fidx in range(n_frames):
            t=fidx/FPS;ca=1.0
            if t<0.15:ca=t/0.15
            elif d-t<0.15:ca=max(0.0,(d-t)/0.15)
            wr.write(comp_frame(bg,fg,cap_bgra,t,i,ca,W,H))
        wr.release()
        seg_vids.append(seg_sil)
    # unified re-encode concat to normalize timebase/codec
    inputs=[]
    for c in seg_vids:inputs+=["-i",c]
    vfilter="".join("[%d:v]"%i for i in range(len(seg_vids)))+"concat=n=%d:v=1:a=0[v]"%len(seg_vids)
    silent=os.path.join(seg_dir,"silent.mp4")
    r=subprocess.run(["ffmpeg","-y"]+inputs+["-filter_complex",vfilter,"-map","[v]","-c:v","libx264","-preset","veryfast","-crf","21","-pix_fmt","yuv420p","-r",str(FPS),silent],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if r.returncode!=0:raise RuntimeError("ffmpeg_concat:"+r.stderr.decode()[-600:])
    # probe actual silent duration — use it as authoritative video duration
    silent_dur=probe(silent)
    # audio concat
    alist=os.path.join(seg_dir,"a.txt")
    with open(alist,"w") as f:
        for a in seg_auds:f.write("file '%s'\n"%os.path.abspath(a))
    voice=os.path.join(seg_dir,"voice.mp3")
    r=subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",alist,"-c:a","libmp3lame","-b:a","192k",voice],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if r.returncode!=0:raise RuntimeError("ffmpeg_audio:"+r.stderr.decode()[-400:])
    pad=make_pad(silent_dur)
    # FIX: use -t silent_dur to force exact cut and prevent drift
    r=subprocess.run(["ffmpeg","-y","-i",silent,"-i",voice,"-i",pad,"-filter_complex","[1:a]volume=1.0[v];[2:a]volume=0.10[p];[v][p]amix=inputs=2:duration=first[a]","-map","0:v","-map","[a]","-c:v","libx264","-preset","veryfast","-crf","21","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-t",f"{silent_dur:.3f}",out_mp4],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if r.returncode!=0:raise RuntimeError("ffmpeg_mux:"+r.stderr.decode()[-600:])

def main():
    fp=resolve_font()
    print("PROCESS_ID:",PROCESS_ID)
    claim=wget_json("/api/next-for-video","POST",{"process_id":PROCESS_ID})
    prod=claim["product"];pid=prod["product_id"]
    print("CLAIMED:",pid,prod["title"][:60])
    try:
        extra={};extra_s=prod.get("extra_json") or "{}"
        try:extra=json.loads(extra_s)
        except Exception as e:raise RuntimeError("extra_bad_json:"+str(e))
        ai=extra.get("ai") or {}
        long_s=ai.get("video_script") or prod.get("title") or "منتج رائع"
        short_s=ai.get("short_script") or long_s
        imgs=[];imgs_s=prod.get("images") or "[]"
        try:imgs=json.loads(imgs_s)
        except Exception as e:raise RuntimeError("images_bad_json:"+str(e))
        if not isinstance(imgs,list) or not imgs:raise RuntimeError("no_images")
        paths=[]
        for i,u in enumerate(imgs[:8]):
            pth=os.path.join(RUN_DIR,"img_%d.bin"%i)
            try:dl_image(u,pth);paths.append(pth)
            except Exception as e:print("IMG_FAIL",u[:80],str(e)[:80])
        if not paths:raise RuntimeError("all_images_failed")
        build(paths,long_s,"long_video.mp4",1280,720,fp)
        ql=verify_video("long_video.mp4",1280,720,10)
        build(paths,short_s,"short_video.mp4",720,1280,fp)
        qs=verify_video("short_video.mp4",720,1280,8)
        qa={"long_video":ql,"short_video":qs,"process_id":PROCESS_ID}
        wget_json("/api/mark-video-ready","POST",{"product_id":pid,"process_id":PROCESS_ID,"qa":qa})
        with open("work/result_info.json","w",encoding="utf-8") as f:
            json.dump({"product_id":pid,"title":prod.get("title"),"ai":ai,"qa":qa,"process_id":PROCESS_ID},f,ensure_ascii=False,indent=2)
        print("PIPELINE_OK:",pid)
    except Exception as e:
        print("PIPELINE_FAIL:",str(e))
        try:wget_json("/api/mark-failed","POST",{"product_id":pid,"reason":str(e)[:400],"terminal":False})
        except Exception as ee:print("mark_failed_also_failed:",str(ee))
        raise

if __name__=="__main__":main()
