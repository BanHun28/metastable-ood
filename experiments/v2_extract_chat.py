"""V2 feature extraction (CHAT): same e_/f_/d_ features as v2_extract_fast.py, but the prompt
goes through the model's chat template (Qwen3 no-think via enable_thinking=False), matching the
presumed regime of 2602.13699. Question-section boundary q_start is computed by tokenizing the
templated prompt up to the last occurrence of the raw question text (rindex: ctx may contain it)."""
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
    """Per-(layer,head) mean of entropy/flatness/delta over positions [lo, Nt). Identical to
    v2_extract_fast.py:extract_features."""
    feat = {}
    for L, attn in enumerate(out_attentions):
        A = attn[0].float().cpu().numpy()                                  # (H, Nt, Nt)
        qa = store[(L, "q")][0].float().cpu().numpy().reshape(-1, H, hd)    # (Nt, H, hd)
        ka = np.repeat(store[(L, "k")][0].float().cpu().numpy().reshape(-1, kvH, hd),
                       H // kvH, axis=1)                                    # (Nt, H, hd)
        Nt = A.shape[1]
        if Nt <= lo:
            continue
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
    ap.add_argument("--smoke", action="store_true", help="separate output name + decode first 5")
    args = ap.parse_args()
    short = args.model.split("/")[-1]
    if args.dataset not in ("trivia", "hotpot"):
        sys.exit("chat extract supports trivia/hotpot only, got: " + args.dataset)
    suf = "_smoke" if args.smoke else ""
    outp = RES / ("v2featchat_" + short + "_" + args.dataset + suf + ".parquet")
    logp = RES / ("v2_extract_chat_" + short + "_" + args.dataset + suf + ".log")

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
    log(short + "/" + args.dataset + " H=" + str(H) + " kv=" + str(kvH) + " hd=" + str(hd) + " (chat template, no-think)")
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
            return "Question: " + x["question"] + NL + "Answer with just the answer, briefly."
        def golds(x):
            return [x["answer"]["value"]] + list(x["answer"].get("aliases", []))
    else:
        ds = list(load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation[:" + str(args.n) + "]"))
        def build(x):
            ctx = " ".join(" ".join(s) for s in x["context"]["sentences"])[:3000]
            return "Context: " + ctx + NL + "Question: " + x["question"] + NL + "Answer with just the answer, briefly."
        def golds(x):
            return [x["answer"]]
    rows = []
    t0 = time.time()
    for si, x in enumerate(ds):
        store.clear()
        user_msg = build(x)
        prompt = tok.apply_chat_template([{"role": "user", "content": user_msg}],
                                         tokenize=False, add_generation_prompt=True,
                                         enable_thinking=False)
        qtext = x["question"]
        pre = prompt[:prompt.rindex(qtext)]
        q_start = len(tok(pre)["input_ids"])
        enc = tok(prompt, return_tensors="pt").to(dev)
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        Ntot = enc["input_ids"].shape[1]
        lo = min(max(q_start, 2), Ntot - 1)
        feat = extract_features(out.attentions, store, lo, H, kvH, hd, beta)
        with torch.no_grad():
            g = model.generate(**enc, max_new_tokens=16, do_sample=False, pad_token_id=tok.eos_token_id)
        dec = tok.decode(g[0][enc["input_ids"].shape[1]:], skip_special_tokens=True)
        first = dec.split(NL)[0]
        feat["label"] = grade_em_f1(first, golds(x))
        rows.append(feat)
        if args.smoke and si < 5:
            log("--- sample " + str(si) + " ---")
            log("Q: " + qtext)
            log("GOLD: " + golds(x)[0])
            log("GEN: " + repr(dec))
            log("label=" + str(feat["label"]))
        if (si + 1) % 100 == 0:
            log("  " + str(si + 1) + "/" + str(len(ds)) + " " + str(int(time.time() - t0)) + "s acc=" + str(round(float(np.mean([r["label"] for r in rows])), 2)))
    for hnd in handles:
        hnd.remove()
    df = pd.DataFrame(rows)
    df.to_parquet(outp)
    log("DONE N=" + str(len(df)) + " acc=" + str(round(float(df["label"].mean()), 2)) + " feats=" + str(df.shape[1] - 1) + " in " + str(int(time.time() - t0)) + "s")


if __name__ == "__main__":
    main()
