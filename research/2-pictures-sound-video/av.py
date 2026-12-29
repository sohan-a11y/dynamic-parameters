import json,subprocess,time,urllib.request,base64,re,os,sys
SV="/tmp/lc/src/b/bin/llama-server"; P="/tmp/av/"; D="/tmp/avd/"
TEXT=[("What is the capital of France?","paris"),("What is 17 plus 25?","42"),("Who wrote Romeo and Juliet?","shakespeare"),("Which planet is known as the Red Planet?","mars"),("What is the chemical symbol for gold?",r"\bau\b"),("In which year did World War II end?","1945"),("What is the largest ocean on Earth?","pacific"),("What is the square root of 144?",r"\b12\b"),("Which language is mainly spoken in Brazil?","portuguese"),("Who painted the Mona Lisa?","leonardo|vinci"),("What gas do plants take in for photosynthesis?","carbon dioxide|co2|co₂"),("How many legs does a spider have?","8|eight"),
("What is the capital of Japan?","tokyo"),("Write the word 'house' backwards.","esuoh"),("What is the opposite of 'hot'?","cold"),("Who developed the theory of relativity?","einstein"),("What is the freezing point of water in Celsius?",r"\b0\b|zero"),("Translate 'good morning' into Spanish.","buenos d"),("What is the longest river in Africa?","nile"),("How many minutes are in two hours?","120"),("What is the main ingredient of guacamole?","avocado"),("Which is larger, 0.9 or 0.45?",r"0\.9"),("Name the author of 'Pride and Prejudice'.","austen"),("What is the capital of India?","delhi")]
def start(core,mm=None,extra=(),port=None):
    import socket
    if not port:
        with socket.socket() as x: x.bind(('127.0.0.1',0)); port=x.getsockname()[1]
    a=[SV,"-m",core,"--host","127.0.0.1","--port",str(port),"-t","2","-c","4096","-np","1","--jinja","--no-webui",*(["--mmproj",mm] if mm else []),*extra]; p=subprocess.Popen(a,stdout=open("/tmp/av_srv.log","w"),stderr=subprocess.STDOUT); p.port=port
    for _ in range(900):
        if p.poll() is not None: raise RuntimeError(open("/tmp/av_srv.log").read()[-700:])
        try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health",timeout=2); return p
        except OSError: time.sleep(.2)
def ask(p,content,n=48,system=None,**k):
    m=([{"role":"system","content":system}] if system else [])+[{"role":"user","content":content}]
    r=urllib.request.Request(f"http://127.0.0.1:{p.port}/v1/chat/completions",data=json.dumps({"messages":m,"max_tokens":n,"temperature":0,"cache_prompt":False,**k}).encode(),headers={"Content-Type":"application/json"})
    return (json.load(urllib.request.urlopen(r,timeout=600))["choices"][0]["message"]["content"] or "").strip()
b64=lambda f:base64.b64encode(open(D+f,"rb").read()).decode(); img=lambda f:{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+b64(f)}}; wav=lambda f:{"type":"input_audio","input_audio":{"data":b64(f),"format":"wav"}}
norm=lambda t:re.sub(r"[^a-z' ]"," ",t.lower()).split()
def wer(h,r):
    h,r=norm(h),norm(r); d=list(range(len(h)+1))
    for i,x in enumerate(r,1):
        q,d[0]=d[0],i
        for j,y in enumerate(h,1): q,d[j]=d[j],min(d[j]+1,d[j-1]+1,q+(x!=y))
    return min(1.0,d[-1]/max(1,len(r)))
C="fish, dog, cassette player, chain saw, church, French horn, garbage truck, gas pump, golf ball, parachute"; W="archery, bowling, flying kite, high jump, marching"
def t_text(p,n=24,show=0,**k):
    o=[(q,ask(p,q,24,**k)) for q,_ in TEXT[:n]]; 
    if show: print("   T",o[:show])
    return sum(bool(re.search(a,x.lower())) for (_,x),(_,a) in zip(o,TEXT)),len(o)
def pick1(x,opts):
    x=x.lower(); h=[o for o in opts.lower().split(", ") if o in x]; return h[0] if len(h)==1 else None
def t_pic(p,n=40,show=0,**k):
    J=json.load(open(D+"p.json"))[:n]; o=[ask(p,[img(f),{"type":"text","text":f"Which one of these is in the picture: {C}? Answer with only one of them."}],12,**k) for f,_ in J]
    if show: print("   P",[(x,c) for x,(_,c) in zip(o,J)][:show])
    return sum(pick1(x,C)==c.lower() for x,(_,c) in zip(o,J)),len(J)
def t_vid(p,n=25,show=0,**k):
    J=json.load(open(D+"v.json"))[:n]; o=[ask(p,[*map(img,f[::2]),{"type":"text","text":f"These pictures are frames of one video. What happens in it: {W}? Answer with only one of them."}],12,**k) for f,_,_ in J]
    if show: print("   V",[(x,c) for x,(_,c,_) in zip(o,J)][:show])
    return sum(pick1(x,W)==c for x,(_,c,_) in zip(o,J)),len(J)
def t_ear(p,n=24,show=0,**k):
    J=json.load(open(D+"s.json"))[:n]; o=[ask(p,[wav(f)],90,system="Perform ASR.",**k) for f,_,_ in J]
    if show: print("   E",[(x[:90],c[:90]) for x,(_,c,_) in zip(o,J)][:show])
    e=[wer(x,c) for x,(_,c,_) in zip(o,J)]; return round(100*(1-sum(e)/len(e))),len(J)
if __name__=="__main__":
    VM,AM=P+"mmproj-LFM2-VL-1.6B-F16.gguf",P+"mmproj-LFM2.5-Audio-1.5B-F16.gguf"; core,see,hear=P+"LFM2-1.2B-F16.gguf",P+"LFM2-VL-1.6B-F16.gguf",P+"LFM2.5-Audio-1.5B-F16.gguf"
    for lab,c,mm,fs in (("core + eyes part only",core,VM,(t_text,t_pic,t_vid)),("picture model",see,VM,(t_text,t_pic,t_vid)),("core + ears part only",core,AM,(t_ear,)),("audio model",hear,AM,(t_text,t_ear))):
        p=start(c,mm)
        for f in fs: t=time.time(); r=f(p,{"t_text":12,"t_pic":10,"t_vid":6,"t_ear":6}[f.__name__],show=3); print(f"{lab:24s} {f.__name__} {r} {time.time()-t:.0f}s",flush=True)
        p.kill(); p.wait()
