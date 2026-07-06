"""F3 — flatness reliable at 3B? Run the v1i measurement on Qwen2.5-3B over real QA question prompts,
compute split-half reliability (target ~0.99) and R2(sharpness~entropy)."""
import sys, time, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/src")))
warnings.filterwarnings("ignore")
from regime_ood import k_eff, renyi2_entropy, cluster_separation  # noqa
from scipy.special import logsumexp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

OUT = "/Users/banhun/banhun28/lab/metastable-ood/results/f3_report.txt"
def log(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
open(OUT, "w").close()

dev = "mps"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B", attn_implementation="eager", dtype=torch.float32).to(dev).eval()
cfg = model.config
H, kvH, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
beta = 1.0 / np.sqrt(hd)
log(f"loaded 3B. H={H} kv={kvH} hd={hd}")

# hooks: capture q_proj/k_proj per attention layer
store = {}; handles = []
mods = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("Attention")]
def mk(idx, w):
    def h(mod, i, o): store[(idx, w)] = o.detach()
    return h
for idx, (_, m) in enumerate(mods):
    handles.append(m.q_proj.register_forward_hook(mk(idx, "q")))
    handles.append(m.k_proj.register_forward_hook(mk(idx, "k")))

def energy(x, K, b): return -(1.0/b)*logsumexp(b*(K@x)) + 0.5*float(x@x)
def sharp(q, K, b, rng, m=6, rel=0.02):
    base = energy(q, K, b); eps = rel*(np.linalg.norm(q)+1e-9); s = 0.0
    for _ in range(m):
        d = rng.standard_normal(q.shape); d *= eps/(np.linalg.norm(d)+1e-12)
        s += (energy(q+d, K, b)+energy(q-d, K, b)-2*base)/(eps*eps)
    return s/m

# 20 TriviaQA questions
qs = list(load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:20]"))
rng = np.random.default_rng(0); rows = []
t0 = time.time()
for s_idx, x in enumerate(qs):
    store.clear()
    enc = tok(f"Question: {x['question']}\nAnswer:", return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    for L, attn in enumerate(out.attentions):
        A = attn[0].float().cpu().numpy()
        q = store[(L, "q")][0].float().cpu().numpy().reshape(-1, H, hd)
        k = store[(L, "k")][0].float().cpu().numpy().reshape(-1, kvH, hd)
        k = np.repeat(k, H // kvH, axis=1)
        N = A.shape[1]
        for h in range(H):
            ke = r2 = sh = d2 = 0.0; cnt = 0
            kes=[]; r2s=[]; shs=[]; d2s=[]
            for i in range(2, N):
                w = A[h, i, :i+1]; w = w/w.sum()
                kes.append(k_eff(w)); r2s.append(renyi2_entropy(w))
                d2s.append(cluster_separation(w, k[:i+1, h, :]))
                shs.append(sharp(q[i, h, :], k[:i+1, h, :], beta, rng))
            if kes:
                rows.append({"sample": s_idx, "layer": L, "head": h,
                             "k_eff": np.mean(kes), "renyi2": np.mean(r2s),
                             "delta": np.mean(d2s), "sharpness": np.mean(shs)})
for hnd in handles: hnd.remove()
df = pd.DataFrame(rows)
df.to_parquet("/Users/banhun/banhun28/lab/metastable-ood/results/f3_qwen3b.parquet")
log(f"measured {df['sample'].nunique()} prompts x {H*len(out.attentions)} heads in {time.time()-t0:.0f}s")

# split-half reliability
df["hid"] = df["layer"]*1000 + df["head"]
def splithalf(col, n=150):
    piv = df.pivot_table(index="hid", columns="sample", values=col)
    cols = list(piv.columns); rg = np.random.default_rng(0); rs = []
    for _ in range(n):
        rg.shuffle(cols); a, b = cols[:len(cols)//2], cols[len(cols)//2:]
        ma, mb = piv[a].mean(1), piv[b].mean(1); mk_ = ma.notna() & mb.notna()
        rs.append(np.corrcoef(ma[mk_], mb[mk_])[0, 1])
    r = float(np.mean(rs)); return 2*r/(1+r)
from sklearn.linear_model import LinearRegression
head = df.groupby(["layer","head"]).mean(numeric_only=True).reset_index()
def r2f(ctrl, tgt):
    X = head[ctrl].to_numpy(float); y = head[tgt].to_numpy(float)
    p = LinearRegression().fit(X, y).predict(X)
    return 1 - np.sum((y-p)**2)/(np.sum((y-y.mean())**2) or 1e-12)
log(f"reliability split-half SB: sharpness={splithalf('sharpness'):.3f} delta={splithalf('delta'):.3f} "
    f"entropy={splithalf('renyi2'):.3f}")
log(f"R2(sharpness~entropy)={r2f(['renyi2'],'sharpness'):.3f}  corr(sharp,delta)={head['sharpness'].corr(head['delta']):+.3f}")
log("F3 DONE")
