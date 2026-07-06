"""NEW prereg v2-sym Stage A/A' — Llama-3.1-8B SYMMETRIC feature re-extraction.

De-confounds the original C3 (trivia=question-rows/closed-book vs hotpot=full-section/open-book).
BOTH domains are aggregated over the SAME "Question: {q}" token rows; hotpot prompt KEEPS the
open-book context (only the row-selection changes). Per-row entropy is also key-count normalized
(Stage A'): H2_norm = H2 / log(n_keys), n_keys = causal key count at that query position = pos+1
(position-only -> data-independent, no leakage). PRIMARY feature = normalized entropy.

Reuses verbatim (no reimplementation): user_span / flatness_layer / build_prompt(trivia) /
build_prompt(hotpot) / build_user / SYSTEM, from the locked Stage-3 scripts.

Outputs (NEW files; never overwrite existing):
  results/v2_qsec_sym_llama8b_trivia.npz, results/v2_qsec_sym_llama8b_hotpot.npz
  keys: Xe_norm (PRIMARY), Xe_raw (sensitivity), Xf (flatness as-is), y(existing em), i,
        truncated, parse_fail, qspans, fullspans

  uv run python scripts/v2_qsec_sym_llama8b.py --check   # 5 ex/domain: spans/norm/trivia-match
  uv run python scripts/v2_qsec_sym_llama8b.py           # full 600/domain
"""
import sys, json, time, argparse, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore")
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset

sys.path.insert(0, str(Path("/Users/banhun/banhun28/lab/metastable-ood/scripts")))
from v2_qsec_llama8b_trivia import (user_span, flatness_layer, load_labels,
                                    MODEL, SEED, N, RES, build_prompt as build_prompt_trivia)
from v2_qsec_llama8b_hotpot import build_prompt as build_prompt_hotpot, build_user

TRI_JSONL = RES / "v2_regate_trivia_llama8b_n600.jsonl"
HOT_JSONL = RES / "v2_regate_hotpot_llama8b_n600.jsonl"
TRI_OUT = RES / "v2_qsec_sym_llama8b_trivia.npz"
HOT_OUT = RES / "v2_qsec_sym_llama8b_hotpot.npz"
EXIST_TRI = RES / "v2_qsec_llama8b_trivia.npz"   # for raw-reproduction assert


def extract(model, tok, cfg_pack, loader, build_prompt_fn, full_content_fn, jsonl_path,
            out_npz, check_only=False, raw_ref=None):
    Hh, L, kvH, hd, beta, n_rep, D = cfg_pack
    labels = load_labels(jsonl_path)
    ds = loader()
    for si in range(N):
        assert ds[si]["question"] == labels[si]["question"], "row mismatch at i=" + str(si)

    store = {}
    handles = []
    li = 0
    for name, m in model.named_modules():
        if type(m).__name__.endswith("Attention"):
            handles.append(m.q_proj.register_forward_hook(
                (lambda i_: lambda mod, inp, out: store.__setitem__((i_, "q"), out.detach()))(li)))
            handles.append(m.k_proj.register_forward_hook(
                (lambda i_: lambda mod, inp, out: store.__setitem__((i_, "k"), out.detach()))(li)))
            li += 1
    assert li == L

    nrun = 5 if check_only else N
    XEr = np.zeros((N, D)); XEn = np.zeros((N, D)); XF = np.zeros((N, D))
    qspans = np.zeros((N, 2), dtype=np.int64)
    fullspans = np.zeros((N, 2), dtype=np.int64)
    t0 = time.time()
    for si in range(nrun):
        x = ds[si]
        store.clear()
        prompt = build_prompt_fn(tok, x)
        flo, fhi, ids = user_span(tok, prompt, full_content_fn(x))         # full user turn
        # rstrip: Llama chat template applies `| trim` to content -> trailing whitespace of the
        # question (HotpotQA has 34/600 such) is absent in the rendered prompt. no-op for trivia.
        qlo, qhi, _ = user_span(tok, prompt, ("Question: " + x["question"]).rstrip())
        assert flo <= qlo and qhi <= fhi, "question span outside user span"
        assert 0 < qlo < qhi <= len(ids), "bad q span"
        qspans[si] = (qlo, qhi); fullspans[si] = (flo, fhi)
        enc = tok(prompt, return_tensors="pt").to("mps")
        with torch.no_grad():
            out = model(**enc, output_attentions=True)
        pos = qlo + np.arange(qhi - qlo)            # absolute query positions of the q rows
        nkeys = pos + 1                              # causal key count at each q row
        logk = np.log(np.maximum(nkeys, 2)).astype(np.float64)  # pos>=qlo>0 => nkeys>=2
        featEr = np.empty(D); featEn = np.empty(D); featF = np.empty(D)
        for l in range(L):
            q = store[(l, "q")][0].float().reshape(-1, Hh, hd)
            k = store[(l, "k")][0].float().reshape(-1, kvH, hd)
            featF[l * Hh:(l + 1) * Hh] = flatness_layer(q, k, qlo, qhi, beta, n_rep).cpu().numpy()
            A = out.attentions[l][0].float().cpu().numpy()
            rows = A[:, qlo:qhi, :]
            rs = rows.sum(-1)
            assert np.allclose(rs, 1.0, atol=1e-2), f"row not normalized at layer {l}"
            rows = rows / rs[..., None]
            H2 = -np.log(np.clip((rows ** 2).sum(-1), 1e-12, None))   # (H, S)
            featEr[l * Hh:(l + 1) * Hh] = H2.mean(-1)
            featEn[l * Hh:(l + 1) * Hh] = (H2 / logk[None, :]).mean(-1)
            del A, rows, q, k
        XEr[si] = featEr; XEn[si] = featEn; XF[si] = featF
        del out
        store.clear(); torch.mps.empty_cache()
        if check_only:
            print(f"--- i={si} full=[{flo},{fhi}) q=[{qlo},{qhi}) qlen={qhi-qlo} "
                  f"nkeys[{int(nkeys[0])}..{int(nkeys[-1])}]")
            print(f"    q_decoded={tok.decode(ids[qlo:qhi])[:90]!r}")
            print(f"    Hraw[{featEr.min():.3f},{featEr.max():.3f}] m{featEr.mean():.3f} | "
                  f"Hnorm[{featEn.min():.3f},{featEn.max():.3f}] m{featEn.mean():.3f} | "
                  f"flat[{featF.min():.4f},{featF.max():.4f}]")
            if raw_ref is not None:
                d = np.abs(featEr - raw_ref["Xe"][si])
                print(f"    raw-vs-existing max|diff|={d.max():.2e} (existing q-rows? expect ~0 only "
                      f"if existing also q-rows; hotpot existing=full-section so DIFFERS by design)")
        elif (si + 1) % 50 == 0:
            el = time.time() - t0
            print(f"  {si+1}/{N} {int(el)}s ({el/(si+1):.2f}s/ex)", flush=True)
    for h in handles:
        h.remove()
    if check_only:
        return None
    y = np.array([int(labels[si]["em"]) for si in range(N)], dtype=int)
    trunc = np.array([bool(labels[si]["truncated"]) for si in range(N)])
    pfail = np.array([bool(labels[si]["parse_fail"]) for si in range(N)])
    ii = np.arange(N)
    np.savez(out_npz, Xe_norm=XEn, Xe_raw=XEr, Xf=XF, y=y, i=ii,
             truncated=trunc, parse_fail=pfail, qspans=qspans, fullspans=fullspans)
    print("saved", out_npz, flush=True)
    return {"Xe_raw": XEr, "Xe_norm": XEn, "Xf": XF}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, attn_implementation="eager",
                                                 dtype=torch.bfloat16).to("mps").eval()
    cfg = model.config
    Hh, L = cfg.num_attention_heads, cfg.num_hidden_layers
    kvH = cfg.num_key_value_heads
    hd = getattr(cfg, "head_dim", cfg.hidden_size // Hh)
    beta = 1.0 / np.sqrt(hd); n_rep = Hh // kvH; D = L * Hh
    cfg_pack = (Hh, L, kvH, hd, beta, n_rep, D)
    print(f"model dtype: {model.dtype}  L={L} H={Hh} kv={kvH} hd={hd} -> D={D}", flush=True)

    rng_seed = SEED

    def trivia_loader():
        full = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation")
        idx = np.random.default_rng(rng_seed).choice(len(full), size=N, replace=False)
        return full.select(idx)

    def hotpot_loader():
        full = load_dataset("hotpotqa/hotpot_qa", "distractor", split="validation")
        idx = np.random.default_rng(rng_seed).choice(len(full), size=N, replace=False)
        return full.select(idx)

    exist_tri = np.load(EXIST_TRI)

    if not args.check and TRI_OUT.exists():
        print("=== TRIVIA: skip re-extraction (npz exists, already validated) ===", flush=True)
        tri = {k: np.load(TRI_OUT)[k] for k in ("Xe_raw", "Xe_norm", "Xf")}
    else:
        print("=== TRIVIA (closed-book; question rows == full user turn) ===", flush=True)
        tri = extract(model, tok, cfg_pack, trivia_loader,
                      lambda tok, x: build_prompt_trivia(tok, x["question"]),
                      lambda x: "Question: " + x["question"], TRI_JSONL, TRI_OUT,
                      check_only=args.check, raw_ref=exist_tri)

    print("=== HOTPOT (open-book prompt; aggregate over question rows only) ===", flush=True)
    extract(model, tok, cfg_pack, hotpot_loader,
            build_prompt_hotpot, lambda x: build_user(x).strip(), HOT_JSONL, HOT_OUT,
            check_only=args.check)

    if not args.check and tri is not None:
        # Validation: re-extracted trivia raw entropy must reproduce the existing q-row npz
        # (existing trivia was ALREADY question-token rows -> expect near-exact match).
        d = np.abs(tri["Xe_raw"] - exist_tri["Xe"])
        print(f"[VALIDATION] trivia Xe_raw vs existing v2_qsec_llama8b_trivia.npz: "
              f"max|diff|={d.max():.3e} mean|diff|={d.mean():.3e}", flush=True)


if __name__ == "__main__":
    main()
