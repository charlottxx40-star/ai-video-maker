# video_maker.py v5 — stable 2.5D, guaranteed Arabic font, no shaking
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

def shape(t):
    return get_display(arabic_reshaper.reshape(t))

def find_arabic_font():
    try:
        out=subprocess.check_output(["fc-list",":lang=ar","-f","%{file}\n"]).decode()
        files=[x.strip() for x in out.splitlines() if x.strip().lower().endswith((".ttf",".otf"))]
        for f in files:
            if os.path.exists(f) and os.path.getsize(f)>10000:
                print("FONT_OK:",f);return f
    except Exception as e:print("fc_list_warn:",e)
    dest="work/fonts/Amiri-Bold.ttf"
    urls=[
        "https://raw.githubusercontent.com/google/fonts/main/ofl/amiri/Amiri-Bold.ttf",
        "https://github.com/google/fonts/raw/main/ofl/amiri/Amiri-Bold.ttf"
    ]
    if os.path.exists(dest) and os.path.getsize(dest)>50000:
        print("FONT_OK cached:",dest);return dest
    for u in urls:
        try:
            r=requests.get(u,timeout=60,headers={"User-Agent":"Mozilla/5.0"})
            if r.ok and len(r.content)>50000 and r.content[:4] in (b"\x00\x01\x00\x00",b"OTTO",b"true",b"ttcf"):
                with open(dest,"wb") as f:f.write(r.content)
                print("FONT_OK dl:",dest);return dest
        except Exception as e:print("font_dl_fail:",u,e)
    raise RuntimeError("no_arabic_font_available")

def clean(t):
    t=(t or "").replace("\\n"," ").replace("\\r"," ")
    t=re.sub(r"[\U00010000-\U0010ffff]"," ",t)
    t=re.sub(r"[\*#_`\"\\]+"," ",t)
    t=re.sub(r"\([^)]*\)"," ",t)
    t=re.sub(r"المشهد\s*\d+[^:]*:"," ",t)
    t=re.sub(r"نص على الشاشة\s*:"," ",t)
    t=re.sub(r"التعليق الصوتي\s*:"," ",t)
    return re.sub(r"\s+"," ",t).strip()

def split_caps(text,max_words=7):
    t=clean(text)
    parts=re.split(r"(?<=[.!؟،;])\s+",t)
    out=[]
    for seg in parts:
        w=seg.split()
        if not w:continue
        cur=[]
        for word in w:
            cur.append(word)
            if len(cur)>=max_words or word.endswith((".","!","?","؟","،",";")):
                out.append(" ".join(cur));cur=[]
        if cur:out.append(" ".join(cur))
    return out or [t]

def tts_seg(text,out):
    last=None
    for v in VOICES:
        for _ in range(3):
            try:
                asyncio.run(edge_tts.Communicate(text,v,rate="+5%").save(out))
                if os.path.exists(out) and os.path.getsize(out)>800:return True
            except Exception as e:last=str(e);time.sleep(1.2)
    raise RuntimeError("tts_failed:"+str(last))

def probe(path):
    o=subprocess.check_output(["ffprobe","-v","error","-show_entries","format=duration","-of","default=noprint_wrappers=1:nokey=1",path]).decode().strip()
    d=float(o)
    if d<0.5:raise RuntimeError("dur_small:"+o)
    return d

def make_pad(dur):
    sr=44100;n=max(int(sr*dur),sr)
    t=np.arange(n,dtype=np.float32)/sr
    chords=[[110.0,261.63,329.63,493.88],[87.31,220.0,261.63,329.63],[130.81,329.63,392.0,493.88],[98.0,246.94,293.66,329.63]]
    seg=int(sr*4);cidx=(np.arange(n)//seg)%len(chords)
    sig=np.zeros(n,dtype=np.float32)
    for ci,ch in enumerate(chords):
        m=cidx==ci
        if not m.any():continue
        tt=t[m];acc=np.zeros(tt.shape,dtype=np.float32)
        for f in ch:acc+=0.25*np.sin(2*np.pi*f*tt)+0.05*np.sin(2*np.pi*f*2*tt)
        sig[m]=acc
    for b in range(seg,n,seg):
        w=min(800,b,n-b)
        if w>0:
            sig[b-w:b]*=np.linspace(1,0,w,dtype=np.float32)
            sig[b:b+w]*=np.linspace(0,1,w,dtype=np.float32)
    sig=np.convolve(sig,np.ones(64,dtype=np.float32)/64,mode="same")
    mx=float(np.max(np.abs(sig))) or 1.0
    sig=sig/mx*0.06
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

def isolate(bgr):
    if not HAS_REMBG:return None
    try:
        rgb=cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB)
        out=rembg_rm(Image.fromarray(rgb),session=get_rembg())
        if isinstance(out,bytes):out=Image.open(io.BytesIO(out))
        arr=np.array(out)
        if arr.ndim!=3 or arr.shape[2]!=4:return None
        a=arr[...,3].astype(np.float32)/255.0
        cov=float((a>0.5).mean())
        if cov<0.03 or cov>0.92:
            print("isolate_cov_bad:",round(cov,3));return None
        return np.dstack([arr[...,2],arr[...,1],arr[...,0],arr[...,3]])
    except Exception as e:
        print("isolate_fail:",e);return None

def fit(bgr,max_w,max_h):
    h,w=bgr.shape[:2];s=min(max_w/w,max_h/h)
    return bgr if s>=1 else cv2.resize(bgr,(int(w*s),int(h*s)),interpolation=cv2.INTER_LANCZOS4)

def prepare_asset(path,W,H):
    im=cv2.imread(path)
    if im is None:raise RuntimeError("img_read_fail:"+path)
    bg=cv2.resize(im,(W,H),interpolation=cv2.INTER_LANCZOS4)
    bg=cv2.GaussianBlur(bg,(0,0),35)
    bg=cv2.convertScaleAbs(bg,alpha=0.92,beta=12)
    ys,xs=np.mgrid[0:H,0:W].astype(np.float32)
    cx,cy=W/2,H/2
    vig=np.clip(1.0-0.25*(((xs-cx)/(W*0.8))**2+((ys-cy)/(H*0.8))**2),0.6,1.0)
    bg=(bg.astype(np.float32)*vig[...,None]).astype(np.uint8)
    work=fit(im,int(W*0.82),int(H*0.82))
    fg=isolate(work)
    canvas=np.zeros((H,W,4),dtype=np.uint8)
    if fg is not None:
        fh,fw=fg.shape[:2]
        x0=(W-fw)//2;y0=(H-fh)//2
        canvas[y0:y0+fh,x0:x0+fw]=fg
    else:
        bgr=fit(im,int(W*0.82),int(H*0.82))
        fh,fw=bgr.shape[:2]
        mask=np.zeros((fh,fw),dtype=np.uint8)
        cv2.rectangle(mask,(0,0),(fw-1,fh-1),255,-1)
        rad=int(min(fw,fh)*0.04)
        cv2.circle(mask,(rad,rad),rad,0,-1);cv2.circle(mask,(fw-rad,rad),rad,0,-1)
        cv2.circle(mask,(rad,fh-rad),rad,0,-1);cv2.circle(mask,(fw-rad,fh-rad),rad,0,-1)
        bgra=np.dstack([bgr,mask])
        x0=(W-fw)//2;y0=(H-fh)//2
        canvas[y0:y0+fh,x0:x0+fw]=bgra
    return bg,canvas

def wrap_px(text,font,max_w):
    words=text.split();lines=[];cur=""
    def tw(s):
        bb=font.getbbox(shape(s));return bb[2]-bb[0]
    for w in words:
        trial=(cur+" "+w).strip()
        if tw(trial)<=max_w:cur=trial;continue
        if cur:lines.append(cur);cur=""
        if tw(w)<=max_w:cur=w;continue
        chunk=""
        for ch in w:
            if tw(chunk+ch)<=max_w:chunk+=ch
            else:
                if chunk:lines.append(chunk)
                chunk=ch
        if chunk:cur=chunk
    if cur:lines.append(cur)
    return lines or [text]

def render_cap(text,W,H,fp):
    text=clean(text)
    if not text:return np.zeros((H,W,4),dtype=np.uint8)
    max_w=int(W*0.86);box_max_h=int(H*0.26)
    chosen=None
    for fs in range(44,17,-2):
        font=ImageFont.truetype(fp,fs)
        lines=wrap_px(text,font,max_w)
        lh=fs+10;bh=len(lines)*lh+20
        if bh<=box_max_h and len(lines)<=3:chosen=(fs,lines,lh,bh);break
    if chosen is None:
        fs=18;font=ImageFont.truetype(fp,fs)
        lines=wrap_px(text,font,max_w);lh=fs+8;bh=len(lines)*lh+16;chosen=(fs,lines,lh,bh)
    fs,lines,lh,bh=chosen;font=ImageFont.truetype(fp,fs)
    pil=Image.new("RGBA",(W,H),(0,0,0,0));draw=ImageDraw.Draw(pil)
    shaped=[shape(l) for l in lines]
    mw=0
    for s in shaped:
        bb=draw.textbbox((0,0),s,font=font,stroke_width=max(2,fs//14))
        mw=max(mw,bb[2]-bb[0])
    bw=min(W-40,mw+40)
    x0=(W-bw)//2
    yb=H-(45 if W>=H else 120)
    y0=max(20,yb-bh)
    draw.rounded_rectangle([x0,y0,x0+bw,y0+bh],radius=14,fill=(0,0,0,120))
    y=y0+10
    sw=max(2,fs//14)
    for s in shaped:
        bb=draw.textbbox((0,0),s,font=font,stroke_width=sw)
        tw=bb[2]-bb[0]
        draw.text(((W-tw)//2,y),s,font=font,fill=(255,255,255,255),stroke_width=sw,stroke_fill=(0,0,0,255))
        y+=lh
    a=np.array(pil)
    return np.dstack([a[...,2],a[...,1],a[...,0],a[...,3]])

def comp_frame(bg,fg,cap,tg,idx,ca,W,H):
    bs=1.04+0.015*math.sin(tg*0.25+idx*0.3)
    btx=int(8*math.cos(tg*0.2+idx*0.5))
    bty=int(5*math.sin(tg*0.22+idx*0.4))
    M=np.float32([[bs,0,(1-bs)*W/2+btx],[0,bs,(1-bs)*H/2+bty]])
    b=cv2.warpAffine(bg,M,(W,H),borderMode=cv2.BORDER_REFLECT)
    tx=int(6*math.cos(tg*0.3+idx))
    ty=int(5*math.sin(tg*0.35+idx*0.7))
    ang=0.35*math.sin(tg*0.25+idx*0.5)
    Mf=cv2.getRotationMatrix2D((W/2,H/2),ang,0.98)
    Mf[0,2]+=tx;Mf[1,2]+=ty
    fw=cv2.warpAffine(fg,Mf,(W,H),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=(0,0,0,0))
    fa=fw[...,3].astype(np.float32)/255.0
    frgb=fw[...,:3].astype(np.float32)
    sh=cv2.GaussianBlur(fa,(0,0),22)*0.45
    sh=np.roll(np.roll(sh,18,axis=1),24,axis=0)
    out=b.astype(np.float32)*(1.0-(sh*0.55)[...,None])
    out=out*(1.0-fa[...,None])+frgb*fa[...,None]
    if cap is not None and ca>0.01:
        cap_a=(cap[...,3].astype(np.float32)/255.0)*ca
        out=out*(1.0-cap_a[...,None])+cap[...,:3].astype(np.float32)*cap_a[...,None]
    return np.clip(out,0,255).astype(np.uint8)

def dl_image(url,dest):
    r=requests.get(url,timeout=60,headers={"User-Agent":"Mozilla/5.0"},stream=True)
    if r.status_code!=200:raise RuntimeError("img_http_%d"%r.status_code)
    ct=r.headers.get("Content-Type","").lower()
    if "image" not in ct:raise RuntimeError("not_image_ct:"+ct)
    c=r.content
    if len(c)<2000:raise RuntimeError("img_too_small")
    if len(c)>20000000:raise RuntimeError("img_too_large")
    if c[:2]==b"\xff\xd8" or c[:8]==b"\x89PNG\r\n\x1a\n" or (c[:4]==b"RIFF" and c[8:12]==b"WEBP"):
        with open(dest,"wb") as f:f.write(c);return
    raise RuntimeError("unknown_magic")

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(65536),b""):h.update(c)
    return h.hexdigest()

def verify_video(path,ew,eh,mind):
    if not os.path.exists(path):raise RuntimeError("missing:"+path)
    if os.path.getsize(path)<200000:raise RuntimeError("too_small:"+path)
    info=json.loads(subprocess.check_output(["ffprobe","-v","error","-print_format","json","-show_format","-show_streams",path]).decode())
    dur=float(info["format"]["duration"])
    v=[s for s in info["streams"] if s["codec_type"]=="video"]
    a=[s for s in info["streams"] if s["codec_type"]=="audio"]
    if not v:raise RuntimeError("no_video")
    if not a:raise RuntimeError("no_audio")
    if v[0]["width"]!=ew or v[0]["height"]!=eh:raise RuntimeError(f"bad_res:{v[0]['width']}x{v[0]['height']}")
    if dur<mind:raise RuntimeError("too_short:%.2f"%dur)
    adur_raw=a[0].get("duration")
    if adur_raw:adur=float(adur_raw)
    else:
        o2=subprocess.check_output(["ffprobe","-v","error","-select_streams","a:0","-show_entries","stream=duration","-of","default=noprint_wrappers=1:nokey=1",path]).decode().strip()
        if not o2:raise RuntimeError("audio_dur_unknown")
        adur=float(o2)
    if abs(adur-dur)>1.5:raise RuntimeError(f"av_desync:{adur:.2f}vs{dur:.2f}")
    cap=cv2.VideoCapture(path);n=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))or 0
    samples=min(24,max(8,n//25)) if n>0 else 8;step=max(1,n//samples) if n>0 else 1
    means=[];idx=0
    while True:
        ok,fr=cap.read()
        if not ok:break
        if idx%step==0:means.append(float(fr.mean()))
        idx+=1
    cap.release()
    if not means:raise RuntimeError("no_frames")
    if max(means)<8:raise RuntimeError("all_black")
    black=sum(1 for m in means if m<3)
    if black>len(means)//2:raise RuntimeError("majority_black")
    return {"ok":True,"duration_s":round(dur,2),"width":ew,"height":eh,"has_audio":True,"frames_sampled":len(means),"sha256":sha256_file(path),"process_id":PROCESS_ID,"audio_dur_s":round(adur,2),"mean_min":round(min(means),1),"mean_max":round(max(means),1)}

def build(paths,script,out_mp4,W,H,fp):
    assets=[prepare_asset(p,W,H) for p in paths]
    caps=split_caps(script)
    seg_dir=os.path.join(RUN_DIR,os.path.basename(out_mp4)+"_segs")
    if os.path.exists(seg_dir):shutil.rmtree(seg_dir)
    os.makedirs(seg_dir,exist_ok=True)
    seg_vids=[];seg_auds=[];t_global=0.0
    for i,cap in enumerate(caps):
        mp3=os.path.join(seg_dir,f"s_{i:03d}.mp3")
        tts_seg(cap,mp3)
        d=probe(mp3);seg_auds.append(mp3)
        nf=max(int(round(d*FPS)),8)
        sil=os.path.join(seg_dir,f"s_{i:03d}.mp4")
        wr=cv2.VideoWriter(sil,cv2.VideoWriter_fourcc(*"mp4v"),FPS,(W,H))
        if not wr.isOpened():raise RuntimeError("writer_fail")
        cap_bgra=render_cap(cap,W,H,fp)
        bg,fg=assets[i%len(assets)]
        for f in range(nf):
            t=t_global+f/FPS
            ca=1.0
            if f/FPS<0.12:ca=(f/FPS)/0.12
            elif d-f/FPS<0.12:ca=max(0.0,(d-f/FPS)/0.12)
            wr.write(comp_frame(bg,fg,cap_bgra,t,i,ca,W,H))
        wr.release();seg_vids.append(sil)
        t_global+=d
    inputs=[]
    for c in seg_vids:inputs+=["-i",c]
    vf="".join(f"[{i}:v]" for i in range(len(seg_vids)))+f"concat=n={len(seg_vids)}:v=1:a=0[v]"
    silent=os.path.join(seg_dir,"silent.mp4")
    r=subprocess.run(["ffmpeg","-y"]+inputs+["-filter_complex",vf,"-map","[v]","-c:v","libx264","-preset","veryfast","-crf","21","-pix_fmt","yuv420p","-r",str(FPS),silent],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if r.returncode!=0:raise RuntimeError("ffmpeg_concat:"+r.stderr.decode()[-400:])
    sdur=probe(silent)
    alist=os.path.join(seg_dir,"a.txt")
    with open(alist,"w") as f:
        for a in seg_auds:f.write(f"file '{os.path.abspath(a)}'\n")
    voice=os.path.join(seg_dir,"voice.mp3")
    r=subprocess.run(["ffmpeg","-y","-f","concat","-safe","0","-i",alist,"-c:a","libmp3lame","-b:a","192k",voice],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if r.returncode!=0:raise RuntimeError("ffmpeg_audio:"+r.stderr.decode()[-300:])
    pad=make_pad(sdur)
    r=subprocess.run(["ffmpeg","-y","-i",silent,"-i",voice,"-i",pad,"-filter_complex","[1:a]volume=1.0[v];[2:a]volume=0.10[p];[v][p]amix=inputs=2:duration=first[a]","-map","0:v","-map","[a]","-c:v","libx264","-preset","veryfast","-crf","21","-pix_fmt","yuv420p","-c:a","aac","-b:a","192k","-t",f"{sdur:.3f}",out_mp4],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    if r.returncode!=0:raise RuntimeError("ffmpeg_mux:"+r.stderr.decode()[-400:])

def main():
    fp=find_arabic_font()
    print("PROCESS_ID:",PROCESS_ID)
    claim=wget_json("/api/next-for-video","POST",{"process_id":PROCESS_ID})
    prod=claim["product"];pid=prod["product_id"]
    print("CLAIMED:",pid,prod["title"][:60])
    try:
        extra={}
        try:extra=json.loads(prod.get("extra_json") or "{}")
        except Exception as e:raise RuntimeError("extra_bad:"+str(e))
        ai=extra.get("ai") or {}
        long_s=ai.get("video_script") or prod.get("title") or "منتج رائع"
        short_s=ai.get("short_script") or long_s
        imgs=[]
        try:imgs=json.loads(prod.get("images") or "[]")
        except Exception as e:raise RuntimeError("images_bad:"+str(e))
        if not isinstance(imgs,list) or not imgs:raise RuntimeError("no_images")
        paths=[]
        for i,u in enumerate(imgs[:6]):
            pth=os.path.join(RUN_DIR,f"img_{i}.bin")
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
        except Exception as ee:print("mark_failed_also:",ee)
        raise

if __name__=="__main__":main()
