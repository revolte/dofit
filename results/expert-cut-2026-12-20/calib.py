import json,random,urllib.request as u,os,glob,time
random.seed(1); D=os.path.dirname(os.path.abspath(__file__))+"/data/"
f=glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--ise-uiuc--Magicoder*/snapshots/*/*.jsonl"))[0]
rows=[json.loads(l) for l in open(f)]; random.shuffle(rows)
out=[]; n=0
for r in rows:
    t="<|im_start|>user\n"+r["problem"]+"<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"+r["solution"]+"<|im_end|>\n"
    out.append(t); n+=len(t)
    if n>420000: break
print("code",n)
def wiki(cfg,want):
    n=0
    for off in range(0,20000,977):
        url=f"https://datasets-server.huggingface.co/rows?dataset=wikimedia%2Fwikipedia&config={cfg}&split=train&offset={off}&length=20"
        for k in range(4):
            try: d=json.load(u.urlopen(url,timeout=60)); break
            except Exception as e: time.sleep(4); d={"rows":[]}
        for r in d["rows"]:
            t=r["row"]["text"][:4000]; 
            if len(t)<800: continue
            out.append(t+"\n\n"); n+=len(t)
            if n>=want: print(cfg,n); return
    print(cfg,n)
wiki("20231101.en",240000); wiki("20231101.fr",110000); wiki("20231101.ar",75000)
random.shuffle(out); open(D+"calib.txt","w").write("".join(out)); print(len("".join(out)))
