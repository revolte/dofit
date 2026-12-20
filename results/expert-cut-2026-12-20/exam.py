"""exam.py LABEL PORT DATADIR OUT : HumanEval (code is run in a closed sandbox) and MMLU in English, French, Arabic."""
import sys,json,re,csv,random,glob,os,subprocess,tempfile,time,urllib.request as u
import pyarrow.parquet as pq
label,port,D,out=sys.argv[1:5]; o=open(out,"a")
def ask(q,n):
    b={"messages":[{"role":"user","content":q}],"temperature":0,"max_tokens":n,"chat_template_kwargs":{"enable_thinking":False}}
    d=json.load(u.urlopen(u.Request(f"http://127.0.0.1:{port}/v1/chat/completions",json.dumps(b).encode(),{"Content-Type":"application/json"}),timeout=600))
    return d["choices"][0]["message"]["content"] or "",d["timings"]
def sandbox(code):
    with tempfile.TemporaryDirectory() as t:
        open(t+"/a.py","w").write(code)
        cmd=["bwrap","--unshare-all","--die-with-parent","--ro-bind","/usr","/usr","--symlink","usr/lib","/lib","--symlink","usr/lib64","/lib64","--symlink","usr/bin","/bin","--proc","/proc","--dev","/dev","--tmpfs","/tmp","--ro-bind",t,"/w","--chdir","/tmp","prlimit","--as=2000000000","--cpu=15","python3","-I","/w/a.py"]
        try: return subprocess.run(cmd,capture_output=True,timeout=25).returncode==0
        except subprocess.TimeoutExpired: return False
assert sandbox("print(1)") and not sandbox("assert 0")
def rec(kind,i,ok,t,txt): o.write(json.dumps({"label":label,"kind":kind,"i":i,"ok":bool(ok),"tps":t["predicted_per_second"],"n":t["predicted_n"],"pp":t["prompt_per_second"],"text":txt})+"\n"); o.flush()
random.seed(7); L="ABCD"
mm=pq.read_table(D+"/mmlu.parquet").to_pylist(); pick=random.sample(range(len(mm)),300)
for i in pick:
    r=mm[i]; q="Answer with only the letter A, B, C or D.\n\n"+r["question"]+"\n"+"\n".join(f"{L[j]}. {c}" for j,c in enumerate(r["choices"])); a,t=ask(q,8)
    g=re.search(r"\b([ABCD])\b",a); rec("mmlu-en",i,g and g[1]==L[r["answer"]],t,a)
for lang,ins in (("FR-FR","Réponds uniquement par la lettre A, B, C ou D."),("AR-XY","أجب فقط بالحرف A أو B أو C أو D.")):
    rows=list(csv.DictReader(open(f"{D}/mmlu_{lang}.csv",encoding="utf-8")))
    for i in pick[:150]:
        r=rows[i]; a,t=ask(ins+"\n\n"+r["Question"]+"\n"+"\n".join(f"{c}. {r[c]}" for c in L),8)
        g=re.search(r"([ABCD])",a); rec("mmlu-"+lang[:2].lower(),i,g and g[1]==r["Answer"],t,a)
he=pq.read_table(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/datasets--openai--openai_humaneval/snapshots/*/openai_humaneval/*.parquet"))[0]).to_pylist()
for i,r in enumerate(he):
    a,t=ask("Complete this Python function. Reply with the whole function, including imports, in one code block and nothing else.\n\n```python\n"+r["prompt"]+"```",900)
    c=re.findall(r"```(?:python)?\n(.*?)```",a,re.S); code=(c[0] if c else a)
    rec("humaneval",i,sandbox(r["prompt"].split("def ")[0]+"\n"+code+"\n"+r["test"]+f"\ncheck({r['entry_point']})\n"),t,a)
