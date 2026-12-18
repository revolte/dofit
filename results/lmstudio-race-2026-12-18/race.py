import json,os,random,subprocess,sys,time,urllib.request,urllib.error
S="/tmp/claude-1000/s/092746709750/scratchpad/race/"; L=os.path.expanduser("~/.lmstudio/bin/lms")
key,rel,order=sys.argv[1:4]; DOC=open(S+"doc.txt",encoding="utf-8").read()[:18000]
sh=lambda *a:subprocess.run(a,capture_output=True,text=True)
def chat(content,n):
    b={"model":"race","messages":[{"role":"user","content":content}],"max_tokens":n,"temperature":0,"stream":False}
    r=urllib.request.Request("http://127.0.0.1:1234/api/v0/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}); t=time.time()
    try: d=json.load(urllib.request.urlopen(r,timeout=1500))
    except urllib.error.HTTPError as e: return {"error":e.read().decode()[:300]}
    s,u=d.get("stats",{}),d["usage"]; f=s.get("time_to_first_token") or 0
    return {"wall":round(time.time()-t,1),"pn":u["prompt_tokens"],"read":round(u["prompt_tokens"]/f,1) if f else 0,"gn":u["completion_tokens"],"gen":round(s.get("tokens_per_second",0),1)}
for x in order:
    sh(L,"unload","--all"); time.sleep(3)
    r=sh(sys.executable,"-m","dofit","lmstudio","--apply" if x=="B" else "--undo",rel)
    t=time.time(); l=sh(L,"load",key,"--identifier","race","-y"); o={"model":key,"set":x,"load_s":round(time.time()-t,1)}
    if l.returncode: o["load_error"]=(l.stdout+l.stderr)[-400:]; print(json.dumps(o),flush=True); continue
    if x=="B": o["plan"]=[q.strip() for q in r.stdout.splitlines() if q.strip().startswith(("dofit:","speed:","plan"))]
    ps=json.loads(sh(L,"ps","--json").stdout or "[]"); o["ctx"]=ps and ps[0].get("contextLength"); o["par"]=ps and ps[0].get("parallel")
    chat("Say OK.",4)
    for i in (1,2):
        n=f"[{random.random()}] "
        o[f"short{i}"]=chat(n+"Explain how a refrigerator works, step by step.",250)
        o[f"long{i}"]=chat(n+"Summarise this document:\n\n"+DOC,150)
    o["vram"]=int(sh("nvidia-smi","--query-gpu=memory.used","--format=csv,noheader,nounits").stdout); o["watt"]=sh("nvidia-smi","--query-gpu=enforced.power.limit","--format=csv,noheader").stdout.strip()
    print(json.dumps(o),flush=True); open(S+"results.jsonl","a").write(json.dumps(o)+"\n")
sh(L,"unload","--all")
