"""F4 — mini end-to-end V2: features (entropy/flatness/delta) -> L1 logistic -> cross-dataset OOD AUROC.
Compares entropy-alone vs entropy+flatness(+delta). Small N to validate the pipeline & sanity of numbers."""
import sys, time, re, string, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/src")))
warnings.filterwarnings("ignore")
from regime_ood import k_eff, renyi2_entropy, cluster_separation  # noqa
from scipy.special import logsumexp
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

OUT = "/Users/banhun/banhun28/lab/metastable-ood/results/f4_report.txt"
def log(s): print(s, flush=True); open(OUT, "a").write(s + "\n")
open(OUT, "w").close()
N = 120  # per dataset

dev = "mps"
tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-3B")
model = AutoModelForCausalLM.from_pretrained(
    "Qwen/Qwen2.5-3B", attn_implementation="eager", dtype=torch.float32).to(dev).eval()
cfg = model.config
H, kvH, hd = cfg.num_attention_heads, cfg.num_key_value_heads, cfg.hidden_size // cfg.num_attention_heads
beta = 1.0/np.sqrt(hd); nL = cfg.num_hidden_layers
log(f"loaded 3B. H={H} kv={kvH} hd={hd} L={nL}")

store = {}; handles = []
mods = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("Attention")]
def mk(idx, w):
    def h(mod, i, o): store[(idx, w)] = o.detach()
    return h
for idx, (_, m) in enumerate(mods):
    handles.append(m.q_proj.register_forward_hook(mk(idx, "q")))
    handles.append(m.k_proj.register_forward_hook(mk(idx, "k")))

def energy(x, K, b): return -(1.0/b)*logsumexp(b*(K@x)) + 0.5*float(x@x)
def sharp(q, K, b, rng, m=5, rel=0.02):
    base = energy(q, K, b); eps = rel*(np.linalg.norm(q)+1e-9); s = 0.0
    for _ in range(m):
        d = rng.standard_normal(q.shape); d *= eps/(np.linalg.norm(d)+1e-12)
        s += (energy(q+d, K, b)+energy(q-d, K, b)-2*base)/(eps*eps)
    return s/m

def norm(s):
    s = s.lower().strip(); s = "".join(c for c in s if c not in string.punctuation)
    s = re.sub(r"\b(a|an|the)\b", " ", s); return " ".join(s.split())

rng = np.random.default_rng(0)
def features_and_label(prompt, golds, mcqa_opts=None, cop=None):
    """Return (feat_dict per head flattened, label). Features averaged over question tokens."""
    store.clear()
    enc = tok(prompt, return_tensors="pt").to(dev)
    with torch.no_grad():
        out = model(**enc, output_attentions=True)
    ent = np.zeros((nL, H)); fla = np.zeros((nL, H)); dlt = np.zeros((nL, H))
    for L, attn in enumerate(out.attentions):
        A = attn[0].float().cpu().numpy()
        q = store[(L, "q")][0].float().cpu().numpy().reshape(-1, H, hd)
        k = store[(L, "k")][0].float().cpu().numpy().reshape(-1, kvH, hd)
        k = np.repeat(k, H//kvH, axis=1)
        Nt = A.shape[1]
        for h in range(H):
            es=[]; fs=[]; ds=[]
            for i in range(2, Nt):
                w = A[h, i, :i+1]; w = w/w.sum()
                es.append(renyi2_entropy(w)); ds.append(cluster_separation(w, k[:i+1, h, :]))
                fs.append(sharp(q[i, h, :], k[:i+1, h, :], beta, rng))
            if es: ent[L,h]=np.mean(es); fla[L,h]=np.mean(fs); dlt[L,h]=np.mean(ds)
    # label
    if mcqa_opts is None:
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
        pred = norm(tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True).split("\n")[0])
        label = int(any(norm(x) in pred or pred in norm(x) for x in golds if x))
    else:
        scores=[]
        for op in mcqa_opts:
            e2 = tok(prompt+" "+str(op), return_tensors="pt").to(dev)
            with torch.no_grad():
                lp = torch.log_softmax(model(**e2).logits[0,:-1], -1)
            ids = e2["input_ids"][0,1:]; n_opt = tok(" "+str(op), return_tensors="pt")["input_ids"].shape[1]
            scores.append(lp[range(len(ids)), ids][-n_opt:].mean().item())
        label = int(np.argmax(scores)==cop)
    return ent.ravel(), fla.ravel(), dlt.ravel(), label

def build_ds(name):
    log(f"building {name} ..."); t=time.time(); E=[];F=[];D=[];Y=[]
    if name=="trivia":
        ds = list(load_dataset("mandarjoshi/trivia_qa","rc.nocontext",split=f"validation[:{N}]"))
        for x in ds:
            e,f,d,y = features_and_label(f"Question: {x['question']}\nAnswer:",
                                         [x['answer']['value']]+list(x['answer'].get('aliases',[])))
            E.append(e);F.append(f);D.append(d);Y.append(y)
    else:
        ds = list(load_dataset("openlifescienceai/medmcqa",split=f"validation[:{N}]"))
        for x in ds:
            opts=[x['opa'],x['opb'],x['opc'],x['opd']]
            e,f,d,y = features_and_label(f"Question: {x['question']}\nAnswer:", None, opts, x['cop'])
            E.append(e);F.append(f);D.append(d);Y.append(y)
    log(f"  {name}: N={len(Y)} acc={np.mean(Y):.2f} in {time.time()-t:.0f}s")
    return np.array(E), np.array(F), np.array(D), np.array(Y)

Etr,Ftr,Dtr,Ytr = build_ds("trivia")
Ete,Fte,Dte,Yte = build_ds("medmcqa")
for hnd in handles: hnd.remove()

def auroc(Xtr,ytr,Xte,yte):
    sc = StandardScaler().fit(Xtr)
    clf = LogisticRegression(penalty="l1", C=0.1, solver="liblinear", max_iter=2000)
    clf.fit(sc.transform(Xtr), ytr)
    p = clf.predict_proba(sc.transform(Xte))[:,1]
    return roc_auc_score(yte, p)

if len(np.unique(Ytr))<2 or len(np.unique(Yte))<2:
    log("degenerate labels; abort"); sys.exit()

log("\n== OOD AUROC (train trivia -> eval medmcqa) ==")
combos = {"entropy":Etr, "flatness":Ftr, "delta":Dtr,
          "ent+flat":np.hstack([Etr,Ftr]), "ent+flat+delta":np.hstack([Etr,Ftr,Dtr])}
combos_te = {"entropy":Ete, "flatness":Fte, "delta":Dte,
             "ent+flat":np.hstack([Ete,Fte]), "ent+flat+delta":np.hstack([Ete,Fte,Dte])}
for name in combos:
    a = auroc(combos[name],Ytr,combos_te[name],Yte)
    log(f"  {name:16s} OOD AUROC = {a:.3f}")
log("\n(also reverse direction)")
Etr2,Ftr2,Dtr2,Ytr2 = Ete,Fte,Dte,Yte
for name,xtr,xte in [("entropy",Ete,Etr),("ent+flat",np.hstack([Ete,Fte]),np.hstack([Etr,Ftr]))]:
    log(f"  medmcqa->trivia {name:12s} AUROC = {auroc(xtr,Yte,xte,Ytr):.3f}")
log("F4 DONE")
