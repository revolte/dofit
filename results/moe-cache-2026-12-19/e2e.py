import hashlib,subprocess,sys,time,json,re,os,urllib.request as u
H=os.path.expanduser("~"); S="/tmp/claude-1000/s/092746709750/scratchpad/moe/"; C=H+"/.cache/dofit/models/unsloth/"
M={"qwen36":H+"/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf","qwen30":C+"Qwen3-30B-A3B-Instruct-2507-GGUF/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf","gptoss":C+"gpt-oss-20b-GGUF/gpt-oss-20b-Q4_K_M.gguf"}
R=open(H+"/AI Modules/README.md").read(); N=open(H+"/AI Modules/dofit/planner.py").read()
model,ctx,order=sys.argv[1],sys.argv[2],sys.argv[3].split(",")
Q=[("code","Write a Python class Stack with push, pop, peek and is_empty methods, then unit tests.",220),("text","Explain in about 150 words why the sky is blue.",220),("maroc","Describe the history of Morocco in about 150 words.",220),("long","Summarise this document:\n\n"+R[:16000],200)]
if int(ctx)>=32768: Q=[Q[1],("vlong","Summarise these files:\n\n"+(R+N)[:66000],200),Q[3]]
for o in order:
    x=["--ctx",ctx]+(["--moe-cache","off"] if o=="off" else []); f=S+"auto.log"
    p=subprocess.Popen([sys.executable,"-u","-m","dofit","run",M[model],"--port","8397",*x],stdout=open(f,"w"),stderr=subprocess.STDOUT); t=time.time()
    try:
        while "Ready in" not in open(f).read() and p.poll() is None and time.time()-t<200: time.sleep(.5)
        log=open(f).read()
        if "Ready in" not in log: print(model,o,"FAILED",log[-500:],flush=True); continue
        out=[]
        for n,q,k in [("warm","Say hi.",8)]+Q:
            d=json.dumps({"messages":[{"role":"user","content":q}],"max_tokens":k,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
            try: r=json.load(u.urlopen(u.Request("http://127.0.0.1:8397/v1/chat/completions",d,{"Content-Type":"application/json"}),timeout=500)); g=r["timings"]; g["h"]=hashlib.md5(r["choices"][0]["message"]["content"].encode()).hexdigest()[:4]
            except Exception as e: out.append(f"{n} ERR {e}"); continue
            if n!="warm": out.append(f"{n} {g['predicted_per_second']:.1f} #{g['h']}"+(f" read {g['prompt_per_second']:.0f} ({g['prompt_n']})" if "long" in n else ""))
        m=subprocess.run(["nvidia-smi","--query-gpu=memory.used,enforced.power.limit","--format=csv,noheader"],capture_output=True,text=True).stdout.strip()
        pl=re.search(r"plan +: (.*)",log).group(1)[:95]
        print(model,ctx,o," | ".join(out),"|",m,"|",pl,flush=True)
    finally: p.terminate(); p.wait()
