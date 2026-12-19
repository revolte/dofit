import subprocess,sys,time,json,os,re,random,urllib.request as u
H=os.path.expanduser("~"); S="/tmp/claude-1000/s/092746709750/scratchpad/moe/"
M={"qwen36":H+"/llm-models/Qwen3.6-35B-A3B-MTP-UD-IQ4_NL.gguf","qwen30":H+"/.cache/dofit/models/unsloth/Qwen3-30B-A3B-Instruct-2507-GGUF/Qwen3-30B-A3B-Instruct-2507-Q4_K_M.gguf"}
r=random.Random(7); Q=[]
for _ in range(14): a,b,c=r.randint(12,99),r.randint(12,99),r.randint(100,999); Q.append((f"Compute {a}*{b}+{c}. Work step by step, then end with 'ANSWER: <number>'.",str(a*b+c)))
for _ in range(8):
    w=r.choice(["strawberry","mississippi","accommodation","bookkeeper","parallel","committee"]); l=r.choice(sorted(set(w))); Q.append((f"How many times does the letter '{l}' occur in '{w}'? Spell it out, then end with 'ANSWER: <number>'.",str(w.count(l))))
for q,a in (("What is the capital of Australia?","Canberra"),("Which element has atomic number 26?","Iron"),("In which year did Morocco gain independence from France?","1956"),("Who wrote 'Les Misérables'?","Hugo"),("What is the largest planet of the solar system?","Jupiter"),("What is the chemical symbol of gold?","Au"),("How many degrees are in the angles of a triangle in total?","180"),("Which ocean lies between Africa and Australia?","Indian")): Q.append((q+" End with 'ANSWER: <answer>'.",a))
for m in M:
  for mode in (("auto","off") if m=="qwen36" else ("off",)):
    f=S+"quiz.log"; p=subprocess.Popen([sys.executable,"-u","-m","dofit","run",M[m],"--port","8397","--moe-cache",mode],stdout=open(f,"w"),stderr=subprocess.STDOUT); t=time.time()
    try:
        while "Ready in" not in open(f).read() and time.time()-t<200: time.sleep(.5)
        ok=0; bad=[]
        for q,a in Q:
            d=json.dumps({"messages":[{"role":"user","content":q}],"max_tokens":1200,"temperature":0,"chat_template_kwargs":{"enable_thinking":False}}).encode()
            x=json.load(u.urlopen(u.Request("http://127.0.0.1:8397/v1/chat/completions",d,{"Content-Type":"application/json"}),timeout=300))["choices"][0]["message"]["content"]
            g=x.split("ANSWER:")[-1].replace(",","") if "ANSWER:" in x else ""; hit=re.search(rf"\b{re.escape(a)}\b",g,re.I) is not None; ok+=hit
            if not hit: bad.append((q[:60],a,g.strip()[:30]))
        print(m,mode,f"{ok}/{len(Q)} right",bad,"| cache" if "GPU cache" in open(f).read() else "| split",f"{time.time()-t:.0f} s",flush=True)
    finally: p.terminate(); p.wait()
