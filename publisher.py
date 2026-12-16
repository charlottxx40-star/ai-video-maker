# publisher.py v4
import os,json,time,hashlib,subprocess,requests
from datetime import datetime,timezone

WORKER_URL=os.environ.get("WORKER_URL","https://enes3.ans-alhsen1.workers.dev")
OWNER_KEY=os.environ.get("OWNER_KEY","")
PROCESS_ID=os.environ.get("PROCESS_ID",datetime.now(timezone.utc).strftime("%Y%m%d%H%M%S"))
PUBLIC_SHORT_URL=os.environ.get("PUBLIC_SHORT_URL","")

def hdr():
    return {"X-Owner-Key":OWNER_KEY,"Content-Type":"application/json","User-Agent":"Mozilla/5.0"}

# FIX: check d.get("ok") not just HTTP status
def wget(path,method="GET",body=None):
    url=WORKER_URL+path
    r=requests.request(method,url,headers=hdr(),data=json.dumps(body or {}) if body else None,timeout=60)
    try:d=r.json()
    except Exception:raise RuntimeError(f"worker_bad_json:{path}:{r.status_code}:{r.text[:200]}")
    if not r.ok:raise RuntimeError(f"worker_{path}_{r.status_code}:{json.dumps(d)[:200]}")
    if not d.get("ok"):raise RuntimeError(f"worker_{path}_not_ok:{json.dumps(d)[:300]}")
    return d

def sha256_file(p):
    h=hashlib.sha256()
    with open(p,"rb") as f:
        for c in iter(lambda:f.read(65536),b""):h.update(c)
    return h.hexdigest()

def google_token():
    cid=os.environ.get("YT_CLIENT_ID");sec=os.environ.get("YT_CLIENT_SECRET");ref=os.environ.get("YT_REFRESH_TOKEN")
    if not(cid and sec and ref):return None,"missing_youtube_creds"
    r=requests.post("https://oauth2.googleapis.com/token",data={"client_id":cid,"client_secret":sec,"refresh_token":ref,"grant_type":"refresh_token"},timeout=30)
    if not r.ok:return None,"refresh_fail:"+r.text[:200]
    d=r.json()
    if "access_token" not in d:return None,"no_access_token:"+str(d)[:200]
    return d["access_token"],None

# FIX: wait for processing completion
def yt_upload(token,path,title,desc,tags,is_short):
    size=os.path.getsize(path)
    if size<100000:return{"ok":False,"error":"too_small"}
    meta={"snippet":{"title":((title+" #Shorts")[:95] if is_short else title[:95]),"description":desc[:4800],"tags":tags[:15],"categoryId":"22"},"status":{"privacyStatus":"public","selfDeclaredMadeForKids":False}}
    init=requests.post("https://www.googleapis.com/upload/youtube/v3/videos?uploadType=resumable&part=snippet,status",headers={"Authorization":"Bearer "+token,"Content-Type":"application/json; charset=UTF-8","X-Upload-Content-Length":str(size),"X-Upload-Content-Type":"video/mp4"},json=meta,timeout=60)
    if init.status_code not in(200,201):return{"ok":False,"error":"init_%d:%s"%(init.status_code,init.text[:200])}
    loc=init.headers.get("Location")
    if not loc:return{"ok":False,"error":"no_upload_url"}
    with open(path,"rb") as f:up=requests.put(loc,data=f,headers={"Content-Type":"video/mp4"},timeout=900)
    if up.status_code not in(200,201):return{"ok":False,"error":"upload_%d:%s"%(up.status_code,up.text[:200])}
    vid=up.json().get("id")
    if not vid:return{"ok":False,"error":"no_video_id"}
    # FIX: wait for processingDetails
    for attempt in range(60):
        time.sleep(10)
        st=requests.get("https://www.googleapis.com/youtube/v3/videos?part=status,processingDetails&id="+vid,headers={"Authorization":"Bearer "+token},timeout=30)
        if not st.ok:
            print(f"YT_STATUS_HTTP_FAIL attempt {attempt}: {st.status_code}")
            continue
        items=st.json().get("items",[])
        if not items:continue
        item=items[0]
        ustatus=item.get("status",{}).get("uploadStatus","")
        pstatus=item.get("processingDetails",{}).get("processingStatus","")
        if ustatus in("failed","rejected"):return{"ok":False,"error":"upload_status:"+ustatus,"video_id":vid}
        if pstatus=="failed":return{"ok":False,"error":"processing_failed","video_id":vid}
        if pstatus=="succeeded" or (ustatus=="processed" and pstatus in("succeeded","")):
            return{"ok":True,"post_id":vid,"url":"https://www.youtube.com/watch?v="+vid}
    return{"ok":False,"error":"yt_processing_timeout","video_id":vid}

# FIX: verify finish success
def fb_reel(page_id,token,path,caption):
    size=os.path.getsize(path)
    init=requests.post(f"https://graph.facebook.com/v20.0/{page_id}/video_reels",data={"upload_phase":"start","access_token":token},timeout=60)
    if not init.ok:return{"ok":False,"error":"init_%d:%s"%(init.status_code,init.text[:200])}
    ij=init.json()
    if ij.get("error"):return{"ok":False,"error":"err:"+str(ij.get("error"))[:200]}
    vid=ij.get("video_id");url=ij.get("upload_url")
    if not vid or not url:return{"ok":False,"error":"no_upload_url:"+str(ij)[:200]}
    with open(path,"rb") as f:up=requests.post(url,data=f,headers={"Authorization":"OAuth "+token},timeout=900)
    if not up.ok:return{"ok":False,"error":"upload_%d:%s"%(up.status_code,up.text[:200])}
    fin=requests.post(f"https://graph.facebook.com/v20.0/{page_id}/video_reels",data={"upload_phase":"finish","video_id":vid,"video_state":"PUBLISHED","description":caption[:2000],"access_token":token},timeout=60)
    if not fin.ok:return{"ok":False,"error":"finish_%d:%s"%(fin.status_code,fin.text[:200])}
    fj=fin.json()
    if fj.get("error"):return{"ok":False,"error":"err:"+str(fj.get("error"))[:200]}
    if not fj.get("success"):return{"ok":False,"error":"finish_no_success:"+str(fj)[:200]}
    return{"ok":True,"post_id":vid,"url":"https://www.facebook.com/reel/"+vid}

# FIX: fail if not FINISHED after retries
def ig_reel(ig_id,token,video_url,caption):
    c=requests.post(f"https://graph.facebook.com/v20.0/{ig_id}/media",data={"media_type":"REELS","video_url":video_url,"caption":caption[:2200],"access_token":token},timeout=60)
    if not c.ok:return{"ok":False,"error":"create_%d:%s"%(c.status_code,c.text[:200])}
    cj=c.json()
    if cj.get("error"):return{"ok":False,"error":"err:"+str(cj.get("error"))[:200]}
    cid=cj.get("id")
    if not cid:return{"ok":False,"error":"no_creation_id"}
    finished=False
    for attempt in range(40):
        time.sleep(10)
        st=requests.get(f"https://graph.facebook.com/v20.0/{cid}?fields=status_code,status&access_token={token}",timeout=30)
        if not st.ok:continue
        sj=st.json();sc=sj.get("status_code","")
        if sc in("FINISHED","PUBLISHED"):finished=True;break
        if sc=="ERROR":return{"ok":False,"error":"processing_error:"+str(sj.get("status"))[:150]}
    if not finished:return{"ok":False,"error":"ig_processing_timeout"}
    pub=requests.post(f"https://graph.facebook.com/v20.0/{ig_id}/media_publish",data={"creation_id":cid,"access_token":token},timeout=60)
    if not pub.ok:return{"ok":False,"error":"publish_%d:%s"%(pub.status_code,pub.text[:200])}
    pj=pub.json()
    if pj.get("error"):return{"ok":False,"error":"err:"+str(pj.get("error"))[:200]}
    post_id=pj.get("id","")
    if not post_id:return{"ok":False,"error":"no_post_id_after_publish"}
    return{"ok":True,"post_id":post_id,"url":"https://www.instagram.com/reel/"+post_id}

# FIX: fail if not FINISHED after retries
def threads_post(uid,token,video_url,caption):
    c=requests.post(f"https://graph.threads.net/v1.0/{uid}/threads",data={"media_type":"VIDEO","video_url":video_url,"text":caption[:500],"access_token":token},timeout=60)
    if not c.ok:return{"ok":False,"error":"create_%d:%s"%(c.status_code,c.text[:200])}
    cj=c.json()
    if cj.get("error"):return{"ok":False,"error":"err:"+str(cj.get("error"))[:200]}
    cid=cj.get("id")
    if not cid:return{"ok":False,"error":"no_id"}
    finished=False
    for attempt in range(40):
        time.sleep(10)
        st=requests.get(f"https://graph.threads.net/v1.0/{cid}?fields=status&access_token={token}",timeout=30)
        if not st.ok:continue
        sj=st.json();s=sj.get("status","")
        if s in("FINISHED","PUBLISHED"):finished=True;break
        if s in("ERROR","FAILED"):return{"ok":False,"error":"processing_error:"+s}
    if not finished:return{"ok":False,"error":"threads_processing_timeout"}
    pub=requests.post(f"https://graph.threads.net/v1.0/{uid}/threads_publish",data={"creation_id":cid,"access_token":token},timeout=60)
    if not pub.ok:return{"ok":False,"error":"pub_%d:%s"%(pub.status_code,pub.text[:200])}
    pj=pub.json()
    if pj.get("error"):return{"ok":False,"error":"err:"+str(pj.get("error"))[:200]}
    post_id=pj.get("id","")
    if not post_id:return{"ok":False,"error":"no_post_id"}
    return{"ok":True,"post_id":post_id,"url":"https://www.threads.net/t/"+post_id}

# FIX: TikTok — don't fabricate post_id/URL, wait for status=PUBLISH_COMPLETE
def tiktok_upload(token,path,caption):
    size=os.path.getsize(path)
    init=requests.post("https://open.tiktokapis.com/v2/post/publish/video/init/",headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"},json={"post_info":{"title":caption[:150],"privacy_level":"PUBLIC_TO_EVERYONE","disable_comment":False,"disable_duet":False,"disable_stitch":False},"source_info":{"source":"FILE_UPLOAD","video_size":size,"chunk_size":size,"total_chunk_count":1}},timeout=60)
    if not init.ok:return{"ok":False,"error":"init_%d:%s"%(init.status_code,init.text[:200])}
    ij=init.json()
    err=ij.get("error",{})
    if err and err.get("code") not in(None,"ok",""):return{"ok":False,"error":"tt_err:"+str(err)[:200]}
    data=ij.get("data",{})
    url=data.get("upload_url");pub_id=data.get("publish_id")
    if not url or not pub_id:return{"ok":False,"error":"no_upload_url:"+str(ij)[:200]}
    with open(path,"rb") as f:up=requests.put(url,data=f,headers={"Content-Type":"video/mp4","Content-Range":"bytes 0-%d/%d"%(size-1,size)},timeout=900)
    if up.status_code not in(200,201,206):return{"ok":False,"error":"upload_%d:%s"%(up.status_code,up.text[:200])}
    # Wait for final status
    for attempt in range(30):
        time.sleep(5)
        st=requests.post("https://open.tiktokapis.com/v2/post/publish/status/fetch/",headers={"Authorization":"Bearer "+token,"Content-Type":"application/json"},json={"publish_id":pub_id},timeout=30)
        if not st.ok:continue
        sj=st.json();sdata=sj.get("data",{})
        status=sdata.get("status","")
        if status=="PUBLISH_COMPLETE":
            # use actual post id if provided, else publish_id as reference only
            post_ids=sdata.get("publicaly_available_post_id") or []
            actual=post_ids[0] if isinstance(post_ids,list) and post_ids else None
            if not actual:
                return{"ok":True,"post_id":str(pub_id),"url":None,"note":"PUBLISH_COMPLETE_but_no_post_id_available","publish_id":pub_id}
            return{"ok":True,"post_id":str(actual),"url":"https://www.tiktok.com/video/"+str(actual),"publish_id":pub_id}
        if status in("FAILED","PUBLISH_FAILED"):
            return{"ok":False,"error":"tiktok_status:"+status,"publish_id":pub_id}
    return{"ok":False,"error":"tiktok_status_timeout","publish_id":pub_id}

# FIX: actually upload to R2, don't compose URL
def r2_upload(local_path,key):
    try:import boto3
    except ImportError:raise RuntimeError("boto3_not_installed")
    account=os.environ.get("R2_ACCOUNT_ID","");access=os.environ.get("R2_ACCESS_KEY_ID","")
    secret=os.environ.get("R2_SECRET_ACCESS_KEY","");bucket=os.environ.get("R2_BUCKET","")
    base=os.environ.get("R2_PUBLIC_BASE_URL","")
    if not all([account,access,secret,bucket,base]):raise RuntimeError("r2_credentials_missing")
    s3=boto3.client('s3',endpoint_url=f"https://{account}.r2.cloudflarestorage.com",aws_access_key_id=access,aws_secret_access_key=secret,region_name="auto")
    s3.upload_file(local_path,bucket,key,ExtraArgs={"ContentType":"video/mp4"})
    return f"{base.rstrip('/')}/{key}"

def public_short_url():
    if PUBLIC_SHORT_URL:return PUBLIC_SHORT_URL
    base=os.environ.get("R2_PUBLIC_BASE_URL","")
    if base:return f"{base.rstrip('/')}/shorts/short_video.mp4"
    return None

def main():
    with open("work/result_info.json","r",encoding="utf-8") as f:info=json.load(f)
    pid=info["product_id"]
    ai=info.get("ai") or {}
    title=ai.get("youtube_title") or info.get("title","Product")
    desc=ai.get("youtube_description") or info.get("title","")
    tags=ai.get("tags") or []
    tt_cap=ai.get("tiktok_caption") or title
    fb_cap=ai.get("facebook_post") or desc[:2000]
    ig_cap=ai.get("tiktok_caption") or fb_cap

    # Verify QA hashes
    qa=info.get("qa") or {}
    for f in("long_video.mp4","short_video.mp4"):
        if not os.path.exists(f):raise RuntimeError("missing_video:"+f)
    if qa.get("long_video",{}).get("sha256")!=sha256_file("long_video.mp4"):raise RuntimeError("long_video_hash_mismatch")
    if qa.get("short_video",{}).get("sha256")!=sha256_file("short_video.mp4"):raise RuntimeError("short_video_hash_mismatch")

    # Claim publish — get existing results for dedup
    claim=wget("/api/claim-publish","POST",{"product_id":pid,"process_id":PROCESS_ID})
    prod=claim["product"]
    results={}
    try:results=json.loads(prod.get("publish_results") or "{}")
    except Exception:results={}

    def try_platform(name,fn,required=False):
        if results.get(name,{}).get("ok"):
            print(f"SKIP_ALREADY_PUBLISHED:{name}");return
        try:
            r=fn()
            wget("/api/record-publish","POST",{"product_id":pid,"platform":name,"result":r,"process_id":PROCESS_ID})
            results[name]=r
            print(f"PUB_OK:{name}:{r.get('post_id') or '-'}")
        except Exception as e:
            r={"ok":False,"error":str(e)[:300]}
            try:wget("/api/record-publish","POST",{"product_id":pid,"platform":name,"result":r,"process_id":PROCESS_ID})
            except Exception as ee:print("record_fail_also:",ee)
            results[name]=r
            print(f"PUB_FAIL:{name}:{str(e)[:200]}")

    # YouTube
    gtok,gerr=google_token()
    if gtok is None:print("google_token_err:",gerr)
    try_platform("youtube_long",lambda:yt_upload(gtok,"long_video.mp4",title,desc,tags,False) if gtok else{"ok":False,"error":"no_google_token"})
    try_platform("youtube_short",lambda:yt_upload(gtok,"short_video.mp4",title,desc,tags,True) if gtok else{"ok":False,"error":"no_google_token"})

    # Facebook Reels
    fb_pid=os.environ.get("FB_PAGE_ID");fb_tok=os.environ.get("FB_PAGE_ACCESS_TOKEN")
    if fb_pid and fb_tok:
        try_platform("facebook_reel",lambda:fb_reel(fb_pid,fb_tok,"short_video.mp4",fb_cap))
    else:
        try_platform("facebook_reel",lambda:{"ok":False,"error":"fb_creds_missing"})

    # Instagram — upload to R2 first, never silently skip
    ig_id=os.environ.get("IG_USER_ID");ig_tok=os.environ.get("IG_ACCESS_TOKEN")
    if not ig_id or not ig_tok:
        try_platform("instagram_reel",lambda:{"ok":False,"error":"ig_creds_missing"})
    else:
        ig_url=public_short_url()
        if not ig_url:
            # try upload
            try:
                key=f"shorts/{PROCESS_ID}_short.mp4"
                ig_url=r2_upload("short_video.mp4",key)
                print("R2_UPLOADED_FOR_IG:",ig_url)
            except Exception as e:
                try_platform("instagram_reel",lambda:{"ok":False,"error":f"r2_upload_fail:{e}"})
                ig_url=None
        if ig_url:
            try_platform("instagram_reel",lambda:ig_reel(ig_id,ig_tok,ig_url,ig_cap))

    # Threads — same as IG
    th_id=os.environ.get("THREADS_USER_ID");th_tok=os.environ.get("THREADS_ACCESS_TOKEN")
    if not th_id or not th_tok:
        try_platform("threads",lambda:{"ok":False,"error":"threads_creds_missing"})
    else:
        th_url=public_short_url()
        if not th_url:
            try:
                key=f"shorts/{PROCESS_ID}_short.mp4"
                th_url=r2_upload("short_video.mp4",key)
                print("R2_UPLOADED_FOR_THREADS:",th_url)
            except Exception as e:
                try_platform("threads",lambda:{"ok":False,"error":f"r2_upload_fail:{e}"})
                th_url=None
        if th_url:
            try_platform("threads",lambda:threads_post(th_id,th_tok,th_url,ig_cap))

    # TikTok
    tt_tok=os.environ.get("TIKTOK_ACCESS_TOKEN")
    if tt_tok:
        try_platform("tiktok",lambda:tiktok_upload(tt_tok,"short_video.mp4",tt_cap))
    else:
        try_platform("tiktok",lambda:{"ok":False,"error":"tiktok_creds_missing"})

    # Check required platforms before mark-published
    required=[s.strip() for s in os.environ.get("REQUIRED_PLATFORMS","youtube_long,youtube_short").split(",") if s.strip()]
    missing=[p for p in required if not results.get(p,{}).get("ok")]
    if missing:
        print(f"REQUIRED_MISSING:{missing}")
        try:wget("/api/mark-failed","POST",{"product_id":pid,"reason":f"publish_incomplete:{missing}","terminal":False})
        except Exception as ee:print("mark_failed_also:",ee)
        raise SystemExit(1)
    try:
        r=wget("/api/mark-published","POST",{"product_id":pid,"results":results})
        print("MARK_PUBLISHED_OK:",pid,r)
    except Exception as e:
        print("MARK_PUBLISHED_FAIL:",str(e))
        try:wget("/api/mark-failed","POST",{"product_id":pid,"reason":"publish_mark_failed:"+str(e)[:200],"terminal":False})
        except Exception:pass
        raise
    print("PUBLISH_DONE:",pid)

if __name__=="__main__":main()
