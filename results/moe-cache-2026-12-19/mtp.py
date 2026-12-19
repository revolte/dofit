import subprocess,sys,time,json,re,urllib.request as u
S="/tmp/claude-1000/s/092746709750/scratchpad/moe/"; M="/home/revolte/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf"
DOC=open("/home/revolte/AI Modules/README.md").read()[:16000]
V={"A":[],"B":["--moe-cache","on"],"C":["--moe-cache","on","--","--moe-cache-cpu-share","0.5"],"D":["--moe-cache","on","--","--moe-cache-cpu-share","0.95"]}
Q=[("code","Write a Python class Stack with push, pop, peek and is_empty methods, then unit tests.",250),("text","Explain in about 150 words why the sky is blue.",250),("maroc","Describe the history of Morocco in about 150 words.",250),("long","Summarise this document:\n\n"+DOC,200)]
for o in sys.argv[1]:
    f=S+"mtp.log"; x=V[o]; p=subprocess.Popen([sys.executable,"-u","-m","dofit","run",M,"--port","8397",*x],stdout=open(f,"w"),stderr=subprocess.STDOUT); t=time.time()
    try:
        while "Ready in" not in open(f).read() and p.poll() is None and time.time()-t<200: time.sleep(.5)
        log=open(f).read()
        if "Ready in" not in log: print(o,"FAILED",log[-600:]); continue
        out=[]
        for n,q,k in [("warm","Say hi.",8)]+Q:
            d=json.dumps({"messages":[{"role":"user","content":q}],"max_tokens":k,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
            g=json.load(u.urlopen(u.Request("http://127.0.0.1:8397/v1/chat/completions",d,{"Content-Type":"application/json"}),timeout=400))["timings"]
            if n!="warm": out.append(f"{n} {g['predicted_per_second']:.1f}"+(f" read {g['prompt_per_second']:.0f} ({g['prompt_n']})" if n=="long" else ""))
        m=subprocess.run(["nvidia-smi","--query-gpu=memory.used,enforced.power.limit","--format=csv,noheader"],capture_output=True,text=True).stdout.strip()
        print(o," | ".join(out),"|",m,"| retries:",len(re.findall("backing|again|failed",log)),re.findall(r"--moe-cache-mib \d+|--n-cpu-moe \d+|draft-mtp",log)[:3],flush=True)
    finally: p.terminate(); p.wait()
