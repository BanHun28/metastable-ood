"""V2 feature extraction (FAST): numerically equivalent to v2_extract.py, optimized for
long-context (hotpot). Same e_/f_/d_ definitions; cluster_separation is computed idx-only
(no full N x N gram) and keys are unit-normalized once per layer. Resumable."""
import sys, time, string, argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/src")))
warnings.filterwarnings("ignore")
from regime_ood import renyi2_entropy
from regime_ood.metrics_fast import normalize_keys, cluster_separation_idx
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
NL = chr(10)


def norm(s):
    s = s.lower().strip()
    s = "".join(c for c in s if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


# STEP1-adopted grading (scratch_grading_probe.py:36-67): SQuAD-normalized EM OR token-F1>0.5.
def squad_norm(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))


def f1_token(pred, gold):
    pt = squad_norm(pred).split(); gt = squad_norm(gold).split()
    if not pt or not gt:
        return float(pt == gt)
    common = {}
    for w in pt:
        common[w] = min(pt.count(w), gt.count(w))
    nsame = sum(common.values())
    if nsame == 0:
        return 0.0
    prec = nsame / len(pt); rec = nsame / len(gt)
    return 2 * prec * rec / (prec + rec)


def grade_em_f1(pred_raw, golds):
    pn = squad_norm(pred_raw)
    for z in golds:
        if not z:
            continue
        if pn == squad_norm(z) or f1_token(pred_raw, z) > 0.5:
            return 1
    return 0


def extract_features(out_attentions, store, lo, H, kvH, hd, beta):
    """Per-(layer,head) mean of entropy/flatness/delta over positions [lo, Nt).

    entropy/flatness vectorized over the head axis; delta via idx-only cluster_separation
    on per-layer pre-normalized keys."""
    feat = {}
    for L, attn in enumerate(out_attentions):
        A = attn[0].float().cpu().numpy()                                  # (H, Nt, Nt)
        qa = store[(L, "q")][0].float().cpu().numpy().reshape(-1, H, hd)    # (Nt, H, hd)
        ka = np.repeat(store[(L, "k")][0].float().cpu().numpy().reshape(-1, kvH, hd),
                       H // kvH, axis=1)                                    # (Nt, H, hd)
        Nt = A.shape[1]
        if Nt <= lo:
            continue
        # pre-normalize keys once per (layer, head): row-independent, reused across positions
        kn = [normalize_keys(ka[:, h]) for h in range(H)]                  # list of (Nt, hd)
        es = np.zeros((Nt - lo, H))
        fs = np.zeros((Nt - lo, H))
        dd = np.zeros((Nt - lo, H))
        for pi, i in enumerate(range(lo, Nt)):
            ip1 = i + 1
            w = A[:, i, :ip1]                                              # (H, i+1)
            w = w / w.sum(axis=1, keepdims=True)
            es[pi] = renyi2_entropy(w)                                     # (H,) vectorized
            q = qa[i]                                                      # (H, hd)
            for h in range(H):
                K = ka[:ip1, h]                                            # (i+1, hd)
                z = beta * (K @ q[h])
                p = np.exp(z - z.max()); p /= p.sum()
                Kc = K - (p[:, None] * K).sum(0)
                fs[pi, h] = 1.0 - (beta / hd) * float((p[:, None] * Kc * Kc).sum())
                dd[pi, h] = cluster_separation_idx(w[h], kn[h][:ip1])
        em = es.mean(0); fm = fs.mean(0); dm = dd.mean(0)
        for h in range(H):
            feat["e_" + str(L) + "_" + str(h)] = float(em[h])
            feat["f_" + str(L) + "_" + str(h)] = float(fm[h])
            feat["d_" + str(L) + "_" + str(h)] = float(dm[h])
    return feat


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    if args.dataset not in ("trivia", "hotpot"):
        sys.exit("STEP3 supports trivia/hotpot only, got: " + args.dataset)
    outp = RES / ("v2featfastN_" + short + "_" + args.dataset + ".parquet")
    logp = RES / ("v2_extract_fast_" + short + "_" + args.dataset + ".log")

    def log(s):
        print(s, flush=True)
        open(logp, "a").write(s + NL)

    if outp.exists():
        print("SKIP exists")
        return
    open(logp, "w").close()
    dev = "mps"
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="eager", dtype=torch.float32).to(dev).eval()
    cfg = model.config
    H = cfg.num_attention_heads
    kvH = getattr(cfg, "num_key_value_heads", H) or H
    hd = cfg.hidden_size // H
    beta = 1.0 / np.sqrt(hd)
    log(short + "/" + args.dataset + " H=" + str(H) + " kv=" + str(kvH) + " hd=" + str(hd))
    store = {}
    handles = []
    mods = [(n, m) for n, m in model.named_modules() if type(m).__name__.endswith("Attention")]

    def mk(idx, w):
        def h(mod, i, o):
            store[(idx, w)] = o.detach()
        return h

    for idx, (_, m) in enumerate(mods):
        handles.append(m.q_proj.register_forward_hook(mk(idx, "q")))
        handles.append(m.k_proj.register_forward_hook(mk(idx, "k")))

    if args.dataset == "trivia":
        ds = list(load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation[:" + str(args.n) + "]"))
        def build(x):
            return ("Question: ", x["question"] + NL + "Answer:")
        def golds(x):
            return [x["answer"]["value"]] + list(x["answer"].get("aliases", []))
        mcqa = False
    elif args.dataset == "hotpot":
        ds = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:" + str(args.n) + "]"))
        def build(x):
            ctx = " ".join(" ".join(s) for s in x["context"]["sentences"])[:3000]
            return ("Context: " + ctx + NL + "Question: ", x["question"] + NL + "Answer:")
        def golds(x):
            return [x["answer"]]
        mcqa = False
    else:
        ds = list(load_dataset("openlifescienceai/medmcqa", split="validation[:" + str(args.n) + "]"))
        def build(x):
            return ("Question: ", x["question"] + NL + "Answer:")
        mcqa = True
    rows = []
    t0 = time.time()
    for si, x in enumerate(ds):
        store.clear()
        prefix, qtext = build(x)
        prompt = prefix + qtext
        q_start = len(tok(prefix)["input_ids"])
        enc = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        Ntot = enc["input_ids"].shape[1]
        lo = min(max(q_start, 2), Ntot - 1)
        feat = extract_features(out.attentions, store, lo, H, kvH, hd, beta)
        if not mcqa:
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
            dec = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            first = dec.split(NL)[0]
            feat["label"] = grade_em_f1(first, golds(x))
        else:
            opts = [x["opa"], x["opb"], x["opc"], x["opd"]]
            scores = []
            for op in opts:
                e2 = tok(prompt + " " + str(op), return_tensors="pt").to(dev)
                with torch.no_grad():
                    lp = torch.log_softmax(model(**e2).logits[0, :-1], -1)
                ids = e2["input_ids"][0, 1:]
                n_opt = tok(" " + str(op), return_tensors="pt")["input_ids"].shape[1]
                scores.append(lp[range(len(ids)), ids][-n_opt:].mean().item())
            feat["label"] = int(np.argmax(scores) == x["cop"])
        rows.append(feat)
        if (si + 1) % 100 == 0:
            log("  " + str(si + 1) + "/" + str(len(ds)) + " " + str(int(time.time() - t0)) + "s acc=" + str(round(float(np.mean([r["label"] for r in rows])), 2)))
    for hnd in handles:
        hnd.remove()
    df = pd.DataFrame(rows)
    df.to_parquet(outp)
    log("DONE N=" + str(len(df)) + " acc=" + str(round(float(df["label"].mean()), 2)) + " feats=" + str(df.shape[1] - 1) + " in " + str(int(time.time() - t0)) + "s")


if __name__ == "__main__":
    main()
