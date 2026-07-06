"""B2 — does ANALYTIC sharpness preserve reliability + entropy-independence? (re-do F3, analytic)."""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/src")))
warnings.filterwarnings("ignore")
from regime_ood import renyi2_entropy, cluster_separation  # noqa
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from sklearn.linear_model import LinearRegression

OUT="/Users/banhun/banhun28/lab/metastable-ood/results/b2_report.txt"
def log(s): print(s,flush=True); open(OUT,"a").write(s+"\n")
open(OUT,"w").close()
dev="mps"
tok=AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
model=AutoModelForCausalLM.from_pretrained("Qwen/Qwen2.5-3B",attn_implementation="eager",dtype=torch.float32).to(dev).eval()
cfg=model.config
H,kvH,hd=cfg.num_attention_heads,cfg.num_key_value_heads,cfg.hidden_size//cfg.num_attention_heads
beta=1.0/np.sqrt(hd); nL=cfg.num_hidden_layers
store={}; handles=[]
mods=[(n,m) for n,m in model.named_modules() if type(m).__name__.endswith("Attention")]
def mk(idx,w):
    def h(mod,i,o): store[(idx,w)]=o.detach()
    return h
for idx,(_,m) in enumerate(mods):
    handles.append(m.q_proj.register_forward_hook(mk(idx,"q")))
    handles.append(m.k_proj.register_forward_hook(mk(idx,"k")))
def sharp_an(q,K,b):
    z=b*(K@q); p=np.exp(z-z.max()); p/=p.sum()
    Kc=K-(p[:,None]*K).sum(0)
    return 1.0-(b/q.shape[0])*float((p[:,None]*Kc*Kc).sum())
qs=list(load_dataset("mandarjoshi/trivia_qa","rc.nocontext",split="validation[:20]"))
rows=[]; t0=time.time()
for s_idx,x in enumerate(qs):
    store.clear()
    enc=tok(f"Question: {x['question']}\nAnswer:",return_tensors="pt").to(dev)
    with torch.no_grad(): out=model(**enc,output_attentions=True)
    for L,attn in enumerate(out.attentions):
        A=attn[0].float().cpu().numpy()
        q=store[(L,"q")][0].float().cpu().numpy().reshape(-1,H,hd)
        k=np.repeat(store[(L,"k")][0].float().cpu().numpy().reshape(-1,kvH,hd),H//kvH,axis=1)
        Nt=A.shape[1]
        for h in range(H):
            es=[]; fs=[]; ds=[]
            for i in range(2,Nt):
                w=A[h,i,:i+1]; w=w/w.sum()
                es.append(renyi2_entropy(w)); ds.append(cluster_separation(w,k[:i+1,h]))
                fs.append(sharp_an(q[i,h],k[:i+1,h],beta))
            if es: rows.append({"sample":s_idx,"layer":L,"head":h,"renyi2":np.mean(es),
                                "delta":np.mean(ds),"sharpness":np.mean(fs)})
for hnd in handles: hnd.remove()
df=pd.DataFrame(rows); df["hid"]=df["layer"]*1000+df["head"]
log(f"measured 20 prompts in {time.time()-t0:.0f}s  (analytic)")
def splithalf(col,n=150):
    piv=df.pivot_table(index="hid",columns="sample",values=col)
    cols=list(piv.columns); rg=np.random.default_rng(0); rs=[]
    for _ in range(n):
        rg.shuffle(cols); a,b=cols[:len(cols)//2],cols[len(cols)//2:]
        ma,mb=piv[a].mean(1),piv[b].mean(1); mk_=ma.notna()&mb.notna()
        rs.append(np.corrcoef(ma[mk_],mb[mk_])[0,1])
    r=float(np.mean(rs)); return 2*r/(1+r)
head=df.groupby(["layer","head"]).mean(numeric_only=True).reset_index()
X=head[["renyi2"]].to_numpy(float); y=head["sharpness"].to_numpy(float)
p=LinearRegression().fit(X,y).predict(X)
r2=1-np.sum((y-p)**2)/(np.sum((y-y.mean())**2) or 1e-12)
log(f"reliability SB: sharp_analytic={splithalf('sharpness'):.3f} delta={splithalf('delta'):.3f} entropy={splithalf('renyi2'):.3f}")
log(f"R2(sharp_analytic~entropy)={r2:.3f}  corr(sharp,delta)={head['sharpness'].corr(head['delta']):+.3f}")
log("B2 DONE")
