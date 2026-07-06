"""Validate v2_extract_fast numerical equivalence vs the production v2_extract OLD path.

For ~30 mixed examples (short trivia prompts + long hotpot prompts), run BOTH the OLD
per-(head,position) loop and the NEW fast extractor on the SAME forward pass, then:
  - corr(old, new) over all flattened (layer, head, position) e/f/d values  (gate >= 0.999)
  - split-half Spearman-Brown reliability of NEW per-head means (should stay ~0.99)
  - per-example wall time OLD vs NEW (and speedup), reported for long hotpot separately.
Exits nonzero if any e/f/d corr < 0.999 (replacement blocked)."""
import sys, time, warnings
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/src")))
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/experiments")))
warnings.filterwarnings("ignore")
from regime_ood import renyi2_entropy, cluster_separation
from v2_extract_fast import extract_features  # NEW path
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

NL = chr(10)
MODEL = sys.argv[1] if len(sys.argv) > 1 else "Qwen/Qwen2.5-1.5B"
N_TRIVIA = 18
N_HOTPOT = 12


def sharp_an_old(qv, K, b):
    z = b * (K @ qv)
    p = np.exp(z - z.max()); p /= p.sum()
    Kc = K - (p[:, None] * K).sum(0)
    return 1.0 - (b / qv.shape[0]) * float((p[:, None] * Kc * Kc).sum())


def extract_old(out_attentions, store, lo, H, kvH, hd, beta):
    """Exact production loop from v2_extract.py:96-114. Returns per-head means and
    also the full per-position arrays (for value-level corr)."""
    feat = {}
    raw = {"e": [], "f": [], "d": []}  # flattened per (L,h,position)
    for L, attn in enumerate(out_attentions):
        A = attn[0].float().cpu().numpy()
        qa = store[(L, "q")][0].float().cpu().numpy().reshape(-1, H, hd)
        ka = np.repeat(store[(L, "k")][0].float().cpu().numpy().reshape(-1, kvH, hd), H // kvH, axis=1)
        Nt = A.shape[1]
        for h in range(H):
            es, fs, dd = [], [], []
            for i in range(lo, Nt):
                w = A[h, i, :i + 1]; w = w / w.sum()
                es.append(renyi2_entropy(w))
                dd.append(cluster_separation(w, ka[:i + 1, h]))
                fs.append(sharp_an_old(qa[i, h], ka[:i + 1, h], beta))
            if es:
                feat["e_" + str(L) + "_" + str(h)] = float(np.mean(es))
                feat["f_" + str(L) + "_" + str(h)] = float(np.mean(fs))
                feat["d_" + str(L) + "_" + str(h)] = float(np.mean(dd))
                raw["e"].extend(es); raw["f"].extend(fs); raw["d"].extend(dd)
    return feat, raw


def extract_new_raw(out_attentions, store, lo, H, kvH, hd, beta):
    """Same NEW logic but also emit per-(L,h,position) flattened values for corr,
    in the SAME order as extract_old (L, then h, then position)."""
    from regime_ood.metrics_fast import normalize_keys, cluster_separation_idx
    raw = {"e": [], "f": [], "d": []}
    for L, attn in enumerate(out_attentions):
        A = attn[0].float().cpu().numpy()
        qa = store[(L, "q")][0].float().cpu().numpy().reshape(-1, H, hd)
        ka = np.repeat(store[(L, "k")][0].float().cpu().numpy().reshape(-1, kvH, hd), H // kvH, axis=1)
        Nt = A.shape[1]
        if Nt <= lo:
            continue
        kn = [normalize_keys(ka[:, h]) for h in range(H)]
        for h in range(H):
            for i in range(lo, Nt):
                ip1 = i + 1
                w = A[h, i, :ip1]; w = w / w.sum()
                raw["e"].append(renyi2_entropy(w))
                K = ka[:ip1, h]; q = qa[i, h]
                z = beta * (K @ q); p = np.exp(z - z.max()); p /= p.sum()
                Kc = K - (p[:, None] * K).sum(0)
                raw["f"].append(1.0 - (beta / hd) * float((p[:, None] * Kc * Kc).sum()))
                raw["d"].append(cluster_separation_idx(w, kn[h][:ip1]))
    return raw


def corr(a, b):
    a = np.asarray(a); b = np.asarray(b)
    if a.size < 2 or np.std(a) < 1e-15 or np.std(b) < 1e-15:
        return 1.0 if np.allclose(a, b) else 0.0
    return float(np.corrcoef(a, b)[0, 1])


def split_half_sb(mat):
    """mat: (examples, features). Spearman-Brown corrected split-half reliability,
    median over features of corr(even-half mean, odd-half mean) across feature dims.
    Mirrors F3/B2 style: random split of examples, correlate per-feature means."""
    rng = np.random.default_rng(0)
    n = mat.shape[0]
    perm = rng.permutation(n)
    a = mat[perm[: n // 2]].mean(0)
    b = mat[perm[n // 2: 2 * (n // 2)]].mean(0)
    r = corr(a, b)
    return 2 * r / (1 + r) if r > -1 else r


def main():
    dev = "mps"
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager", dtype=torch.float32).to(dev).eval()
    cfg = model.config
    H = cfg.num_attention_heads
    kvH = getattr(cfg, "num_key_value_heads", H) or H
    hd = cfg.hidden_size // H
    beta = 1.0 / np.sqrt(hd)
    store = {}
    handles = []
    mods = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("Attention")]

    def mk(idx, w):
        def hk(mod, i, o):
            store[(idx, w)] = o.detach()
        return hk

    for idx, (_, m) in enumerate(mods):
        handles.append(m.q_proj.register_forward_hook(mk(idx, "q")))
        handles.append(m.k_proj.register_forward_hook(mk(idx, "k")))

    triv = list(load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:" + str(N_TRIVIA) + "]"))
    hot = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:" + str(N_HOTPOT) + "]"))
    prompts = []
    for x in triv:
        prompts.append(("trivia", "Question: ", x["question"] + NL + "Answer:"))
    for x in hot:
        ctx = " ".join(" ".join(s) for s in x["context"]["sentences"])[:3000]
        prompts.append(("hotpot", "Context: " + ctx + NL + "Question: ", x["question"] + NL + "Answer:"))

    raw_old = {"trivia": {"e": [], "f": [], "d": []}, "hotpot": {"e": [], "f": [], "d": []}}
    raw_new = {"trivia": {"e": [], "f": [], "d": []}, "hotpot": {"e": [], "f": [], "d": []}}
    feat_old_rows = []
    feat_new_rows = []
    t_old = {"trivia": 0.0, "hotpot": 0.0}
    t_new = {"trivia": 0.0, "hotpot": 0.0}
    c_old = {"trivia": 0, "hotpot": 0}

    for kind, prefix, qtext in prompts:
        store.clear()
        prompt = prefix + qtext
        q_start = len(tok(prefix)["input_ids"])
        enc = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        atts = [a.clone() for a in out.attentions]
        st = {k: v.clone() for k, v in store.items()}
        Ntot = enc["input_ids"].shape[1]
        lo = min(max(q_start, 2), Ntot - 1)

        t = time.time()
        fo, ro = extract_old(atts, st, lo, H, kvH, hd, beta)
        t_old[kind] += time.time() - t; c_old[kind] += 1

        t = time.time()
        fn = extract_features(atts, st, lo, H, kvH, hd, beta)
        t_new[kind] += time.time() - t

        rn = extract_new_raw(atts, st, lo, H, kvH, hd, beta)
        for typ in ("e", "f", "d"):
            raw_old[kind][typ].extend(ro[typ]); raw_new[kind][typ].extend(rn[typ])
        feat_old_rows.append(fo)
        feat_new_rows.append(fn)
        print(".", end="", flush=True)
    print()

    for hnd in handles:
        hnd.remove()

    print("=== value-level corr(old,new) PER KIND, per (layer,head,position) [" + MODEL.split("/")[-1] + "] ===")
    gate_ok = True
    for kind in ("trivia", "hotpot"):
        for typ in ("e", "f", "d"):
            o = raw_old[kind][typ]; nw = raw_new[kind][typ]
            c = corr(o, nw); n = len(o)
            maxabs = float(np.max(np.abs(np.asarray(o) - np.asarray(nw)))) if n else 0.0
            status = "OK" if c >= 0.999 else "FAIL"
            if c < 0.999:
                gate_ok = False
            print(f"  {kind:6s} {typ}: corr={c:.6f} n={n} max|diff|={maxabs:.3e} [{status}]")

    # head-mean corr: validates the ACTUAL production extract_features (vectorized flatness)
    print("=== per-head-mean corr(old extract, new extract_features) ===")
    fkeys = sorted(set().union(*[set(r) for r in feat_new_rows]))
    fkeys = [k for k in fkeys if k[:2] in ("e_", "f_", "d_")]
    for typ, pre in (("e", "e_"), ("f", "f_"), ("d", "d_")):
        ks = [k for k in fkeys if k.startswith(pre)]
        ov = np.array([[ro2.get(k, np.nan) for k in ks] for ro2 in feat_old_rows]).ravel()
        nv = np.array([[rn2.get(k, np.nan) for k in ks] for rn2 in feat_new_rows]).ravel()
        m = ~(np.isnan(ov) | np.isnan(nv))
        c = corr(ov[m], nv[m])
        maxabs = float(np.max(np.abs(ov[m] - nv[m]))) if m.any() else 0.0
        status = "OK" if c >= 0.999 else "FAIL"
        if c < 0.999:
            gate_ok = False
        print(f"  {typ}: corr={c:.6f} n={int(m.sum())} max|diff|={maxabs:.3e} [{status}]")

    keys = sorted(set().union(*[set(r) for r in feat_new_rows]))
    keys = [k for k in keys if k[:2] in ("e_", "f_", "d_")]
    mat = np.array([[r.get(k, np.nan) for k in keys] for r in feat_new_rows])
    print("=== split-half Spearman-Brown reliability (NEW per-head means) ===")
    for typ, pre in (("e", "e_"), ("f", "f_"), ("d", "d_")):
        cols = [j for j, k in enumerate(keys) if k.startswith(pre)]
        sb = split_half_sb(mat[:, cols])
        print(f"  {typ}: SB={sb:.4f}")

    print("=== per-example wall time (feature extraction only) ===")
    for kind in ("trivia", "hotpot"):
        if c_old[kind]:
            o = t_old[kind] / c_old[kind]; nw = t_new[kind] / c_old[kind]
            print(f"  {kind}: OLD={o:.3f}s NEW={nw:.3f}s speedup={o / nw:.2f}x  (n={c_old[kind]})")

    print("GATE:", "PASS" if gate_ok else "FAIL (corr<0.999 -> production replacement BLOCKED)")
    sys.exit(0 if gate_ok else 1)


main()
