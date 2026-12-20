"""cut.py GGUFPY SRC IMATRIX OUT KEEP : keep the KEEP most useful experts of every layer (same number in each)."""
import sys,re; sys.path.insert(0,sys.argv[1])
import numpy as np, gguf
from gguf import GGUFReader,GGUFWriter,GGUFValueType
src,im,out,keep=sys.argv[2],sys.argv[3],sys.argv[4],int(sys.argv[5])
r=GGUFReader(src); arch=r.fields["general.architecture"].contents()
stat={t.name:np.array(t.data) for t in GGUFReader(im).tensors}
T={t.name:t for t in r.tensors}; N=r.fields[f"{arch}.expert_count"].contents(); kept={}
for name,t in T.items():
    m=re.match(r"blk\.(\d+)\.ffn_down_exps\.weight",name)
    if not m: continue
    s2=stat[name+".in_sum2"].reshape(N,-1).astype(np.float64); c=stat[name+".counts"].reshape(N,-1)[:,0].astype(np.float64)
    W=gguf.quants.dequantize(t.data,t.tensor_type).reshape(N,-1,s2.shape[1])   # expert, out, hidden
    col=(W.astype(np.float64)**2).sum(1)
    score=c*np.sqrt((s2/np.maximum(c,1)[:,None]*col).sum(1))                  # uses x typical output size (as REAP)
    i=np.sort(np.argsort(-score)[:keep]); kept[int(m.group(1))]=i
    if int(m.group(1))%8==0: print(f"layer {m.group(1)}: kept {keep}/{N}: {c[i].sum()/c.sum():.1%} of the uses, {score[i].sum()/score.sum():.1%} of the score; never used {int((c==0).sum())}")
w=GGUFWriter(out,arch)
for k,f in r.fields.items():
    if k.startswith("GGUF.") or k=="general.architecture": continue
    v=f.contents(); vt=f.types[0]; st=f.types[-1] if vt==GGUFValueType.ARRAY else None
    if k==f"{arch}.expert_count": v=keep
    if k=="general.name": v=f"{v} cut to {keep} of {N} experts (Dofit test)"
    w.add_key_value(k,v,vt,sub_type=st)
for n,t in T.items():
    d=t.data; m=re.match(r"blk\.(\d+)\.(ffn_(down|up|gate)_exps|ffn_gate_inp)\.weight$",n)
    if m: assert d.shape[0]==N,n; d=np.array(d[kept[int(m.group(1))]])
    w.add_tensor(n,d,raw_dtype=t.tensor_type)
w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()
