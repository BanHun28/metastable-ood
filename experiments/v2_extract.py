"""V2 feature extraction (question-section only): per-head entropy/flatness(analytic)/delta averaged
over QUESTION tokens (paper-aligned, fast on long-context hotpot), plus correctness label. Resumable."""
import sys, time, string, argparse, warnings
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/src")))
warnings.filterwarnings("ignore")
from regime_ood import renyi2_entropy, cluster_separation
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

RES = Path("/Users/banhun/banhun28/lab/metastable-ood/results")
NL = chr(10)

def norm(s):
    s = s.lower().strip()
    s = "".join(c for c in s if c not in string.punctuation)
    return " ".join(w for w in s.split() if w not in ("a", "an", "the"))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--n", type=int, default=600)
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    outp = RES / ("v2_feat_" + short + "_" + args.dataset + ".parquet")
    logp = RES / ("v2_extract_" + short + "_" + args.dataset + ".log")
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
    def sharp_an(qv, K, b):
        z = b * (K @ qv)
        p = np.exp(z - z.max())
        p /= p.sum()
        Kc = K - (p[:, None] * K).sum(0)
        return 1.0 - (b / qv.shape[0]) * float((p[:, None] * Kc * Kc).sum())
    # build returns (prefix_text, question_text); we aggregate features over tokens AT/AFTER question start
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
        q_start = len(tok(prefix)["input_ids"])  # first question-section token index
        enc = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        Ntot = enc["input_ids"].shape[1]
        lo = min(max(q_start, 2), Ntot - 1)  # aggregate positions [lo, Ntot)
        feat = {}
        for L, attn in enumerate(out.attentions):
            A = attn[0].float().cpu().numpy()
            qa = store[(L, "q")][0].float().cpu().numpy().reshape(-1, H, hd)
            ka = np.repeat(store[(L, "k")][0].float().cpu().numpy().reshape(-1, kvH, hd), H // kvH, axis=1)
            Nt = A.shape[1]
            for h in range(H):
                es = []
                fs = []
                dd = []
                for i in range(lo, Nt):
                    w = A[h, i, :i + 1]
                    w = w / w.sum()
                    es.append(renyi2_entropy(w))
                    dd.append(cluster_separation(w, ka[:i + 1, h]))
                    fs.append(sharp_an(qa[i, h], ka[:i + 1, h], beta))
                if es:
                    feat["e_" + str(L) + "_" + str(h)] = float(np.mean(es))
                    feat["f_" + str(L) + "_" + str(h)] = float(np.mean(fs))
                    feat["d_" + str(L) + "_" + str(h)] = float(np.mean(dd))
        if not mcqa:
            with torch.no_grad():
                g = model.generate(**enc, max_new_tokens=12, do_sample=False, pad_token_id=tok.eos_token_id)
            dec = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
            pred = norm(dec.split(NL)[0])
            feat["label"] = int(any(norm(z) in pred or pred in norm(z) for z in golds(x) if z))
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

main()
