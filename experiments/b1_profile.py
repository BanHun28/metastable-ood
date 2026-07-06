"""B1 — profile per-example cost (forward / sharpness / generation) and test if fewer perturbations
or vectorized sharpness preserve the flatness signal. Goal: cut the ~5s/example."""
import sys, time, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/src")))
warnings.filterwarnings("ignore")
from regime_ood import renyi2_entropy, cluster_separation  # noqa
from scipy.special import logsumexp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

OUT = "/Users/banhun/banhun28/lab/metastable-ood/results/b1_report.txt"
def log(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
open(OUT, "w").close()

dev = "mps"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B", attn_implementation="eager", dtype=torch.float32).to(dev).eval()
cfg = model.config
H, kvH, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size//cfg.num_attention_heads
beta = 1.0/np.sqrt(hd); nL = cfg.num_hidden_layers
log(f"loaded. H={H} kv={kvH} hd={hd} L={nL}")

store={}; handles=[]
mods=[(n,m) for n,m in model.named_modules() if type(m).__name__.endswith("Attention")]
def mk(idx,w):
    def h(mod,i,o): store[(idx,w)]=o.detach()
    return h
for idx,(_,m) in enumerate(mods):
    handles.append(m.q_proj.register_forward_hook(mk(idx,"q")))
    handles.append(m.k_proj.register_forward_hook(mk(idx,"k")))

# loop sharpness (current)
def energy(x,K,b): return -(1.0/b)*logsumexp(b*(K@x))+0.5*float(x@x)
def sharp_loop(q,K,b,rng,m=5,rel=0.02):
    base=energy(q,K,b); eps=rel*(np.linalg.norm(q)+1e-9); s=0.0
    for _ in range(m):
        d=rng.standard_normal(q.shape); d*=eps/(np.linalg.norm(d)+1e-12)
        s+=(energy(q+d,K,b)+energy(q-d,K,b)-2*base)/(eps*eps)
    return s/m

# ANALYTIC sharpness: curvature of E = 1 - beta*Var_p[Kx along random dir]; exact trace form.
# Hessian of -(1/b)lse(b Kx) = -b * K^T (diag(p)-pp^T) K ; +I from 0.5||x||^2.
# mean directional curvature over random unit dirs = (1/d)*trace(Hessian) = 1 - (b/d)*tr(K^T(diag p - pp^T)K)
def sharp_analytic(q,K,b):
    z=b*(K@q); p=np.exp(z-z.max()); p/=p.sum()
    Kc=K-(p[:,None]*K).sum(0)            # center keys by weighted mean
    var_tr=float((p[:,None]*Kc*Kc).sum())  # tr of weighted covariance = sum_d Var_p[K_d]
    return 1.0 - (b/q.shape[0])*var_tr

qs=list(load_dataset("mandarjoshi/trivia_qa","rc.nocontext",split="validation[:6]"))
rng=np.random.default_rng(0)
tF=tS_loop=tS_an=tGen=0.0; npos=0
sl_all=[]; sa_all=[]
for x in qs:
    store.clear()
    enc=tok(f"Question: {x['question']}\nAnswer:",return_tensors="pt").to(dev)
    torch.mps.synchronize(); t=time.time()
    with torch.no_grad(): out=model(**enc,output_attentions=True)
    torch.mps.synchronize(); tF+=time.time()-t
    attns=[a[0].float().cpu().numpy() for a in out.attentions]
    qk=[(store[(L,"q")][0].float().cpu().numpy().reshape(-1,H,hd),
         np.repeat(store[(L,"k")][0].float().cpu().numpy().reshape(-1,kvH,hd),H//kvH,axis=1)) for L in range(nL)]
    t=time.time()
    for L in range(nL):
        A=attns[L]; q,k=qk[L]; Nt=A.shape[1]
        for h in range(H):
            for i in range(2,Nt):
                sl_all.append(sharp_loop(q[i,h],k[:i+1,h],beta,rng)); npos+=1
    tS_loop+=time.time()-t
    t=time.time()
    for L in range(nL):
        A=attns[L]; q,k=qk[L]; Nt=A.shape[1]
        for h in range(H):
            for i in range(2,Nt):
                sa_all.append(sharp_analytic(q[i,h],k[:i+1,h],beta))
    tS_an+=time.time()-t
    torch.mps.synchronize(); t=time.time()
    with torch.no_grad(): model.generate(**enc,max_new_tokens=12,do_sample=False,pad_token_id=tok.eos_token_id)
    torch.mps.synchronize(); tGen+=time.time()-t
for hnd in handles: hnd.remove()

n=len(qs)
log(f"per-example avg over {n}: forward={tF/n:.2f}s  sharp_loop(m=5)={tS_loop/n:.2f}s  "
    f"sharp_analytic={tS_an/n:.3f}s  generate={tGen/n:.2f}s")
sl=np.array(sl_all); sa=np.array(sa_all)
log(f"loop vs analytic sharpness: corr={np.corrcoef(sl,sa)[0,1]:.4f}  "
    f"mean_loop={sl.mean():.4f} mean_an={sa.mean():.4f}")
log("=> analytic replaces the perturbation loop if corr ~1 (huge speedup, exact).")
log("B1 DONE")
