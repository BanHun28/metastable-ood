"""Leakage·geometry probe (thesis pilot).

Question: attention leakage L = 1 - max_j p_j 가 key 기하(코사인)로 어디까지
설명되고 어디서 깨지는가. H1(sanity: 지표↔L) · H2(기하 예측, 핵심) 검증.

    uv run python scripts/leakage_geometry_probe.py --model EleutherAI/pythia-160m --n-seq 200

지표·regime 정의는 새로 만들지 않고 src/regime_ood 에서 import 한다.
post-rotary q,k 는 apply_rotary_pos_emb 몽키패치로 캡처(convention 추측 금지).
"""
from __future__ import annotations
import argparse, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from regime_ood.metrics import (  # noqa: E402
    k_eff, renyi2_entropy, h_norm, m1, count_k, cluster_separation,
)
from regime_ood.regime import classify, Thresholds  # noqa: E402
from regime_ood.utils import RESULTS, set_seed  # noqa: E402

warnings.filterwarnings("ignore")
ROOT = Path(__file__).resolve().parents[1]
PLOTS = ROOT / "plots"


def short_name(model_name: str) -> str:
    return model_name.split("/")[-1]


def regime_label(k_eff_val: float, delta_group: float, th=None) -> str:
    """classify -> {single, metastable, global}. global ≡ averaging."""
    r = classify(k_eff_val, delta_group, th).value
    return "global" if r == "averaging" else r


def metric_block(p_full: np.ndarray, keys: np.ndarray) -> dict:
    """All axis-1 + axis-2 metrics for one query distribution p_full over keys[:t+1].

    p_full : (t+1,) probs (sum 1).  keys : (t+1, hd) post-rotary keys.
    """
    return dict(
        L=float(1.0 - p_full.max()),
        max_p=float(p_full.max()),
        k_eff=k_eff(p_full),
        IPR=float(1.0 / k_eff(p_full)),
        renyi2=renyi2_entropy(p_full),
        h_norm=h_norm(p_full),
        m1=m1(p_full),
        count_k=count_k(p_full, 0.9),
        delta_group=float(cluster_separation(p_full, keys)),
    )


def capture_post_rotary(model):
    """Wrap module-global apply_rotary_pos_emb to capture (q_rot,k_rot) per layer call.

    B=1 forward 이므로 한 forward 동안 호출 순서 == layer 순서.
    Returns (captured_list, restore_fn).
    """
    import transformers.models.gpt_neox.modeling_gpt_neox as gneox
    captured = []
    orig = gneox.apply_rotary_pos_emb

    def wrapper(q, k, cos, sin, unsqueeze_dim=1):
        qr, kr = orig(q, k, cos, sin, unsqueeze_dim)
        captured.append((qr.detach().float(), kr.detach().float()))  # (1,H,N,hd)
        return qr, kr

    gneox.apply_rotary_pos_emb = wrapper

    def restore():
        gneox.apply_rotary_pos_emb = orig

    return captured, restore


def load_sequences(tok, n_seq, max_tok, seed):
    from datasets import load_dataset
    # canonical "wikitext" script id is deprecated in datasets 4.x; Salesforce mirror
    # serves the identical wikitext-2-raw-v1 test split.
    ds = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    lines = [t for t in ds["text"] if t.strip()]
    rng = np.random.default_rng(seed)
    rng.shuffle(lines)
    seqs = []
    for line in lines:
        enc = tok(line, return_tensors="pt", truncation=True, max_length=max_tok)
        ids = enc["input_ids"]
        if ids.shape[1] >= 32:  # need t>=16 with room for competitors
            seqs.append(ids)
        if len(seqs) >= n_seq:
            break
    return seqs


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    sname = short_name(args.model)

    tok = AutoTokenizer.from_pretrained(args.model)
    # Pythia default checkpoint dtype is fp16. The post-rotary keys carry massive
    # activations (|q·k| ~ 4e4), so fp16 matmul rounds logits onto a coarse grid and
    # Δ_obs no longer matches log(p_j/p_k*). Loading fp32 makes the q·k matmul exact
    # enough that the accuracy gate passes (~5e-7). bf16 would have the same problem.
    model = AutoModelForCausalLM.from_pretrained(
        args.model, attn_implementation="eager", dtype=torch.float32).eval()

    attn0 = model.gpt_neox.layers[0].attention
    scaling = float(getattr(attn0, "scaling", attn0.head_size ** -0.5))
    print(f"[info] model={args.model} scaling={scaling:.6g} "
          f"n_layer={model.config.num_hidden_layers} n_head={model.config.num_attention_heads}")

    seqs = load_sequences(tok, args.n_seq, args.max_tok, args.seed)
    print(f"[info] loaded {len(seqs)} sequences")

    captured, restore = capture_post_rotary(model)

    per_query_rows = []
    pair_rows = []
    max_abs_identity = 0.0   # accuracy gate: Δ_obs vs log(p_j/p_{k*})
    n_identity_checked = 0

    try:
        for si, ids in enumerate(seqs):
            captured.clear()
            with torch.no_grad():
                out = model(input_ids=ids, output_attentions=True)
            attentions = out.attentions  # tuple[L] of (1,H,N,N) float32 (eager softmax fp32)
            N = ids.shape[1]
            nL = len(attentions)
            H = attentions[0].shape[1]

            # candidate query positions t>=16
            cand_t = np.arange(16, N)
            if cand_t.size == 0:
                continue
            n_take = min(args.t_stride, cand_t.size)
            ts = rng.choice(cand_t, size=n_take, replace=False)

            for L in range(nL):
                A = attentions[L][0].float().cpu().numpy()  # (H,N,N)
                q_rot, k_rot = captured[L]                   # (1,H,N,hd)
                q_lh = q_rot[0].cpu().numpy()                # (H,N,hd)
                k_lh = k_rot[0].cpu().numpy()                # (H,N,hd)
                # Reproduce the model's logit matmul exactly (fp32 batched matmul),
                # so Δ_obs derived from it == log(p_j/p_k*). Per-pair numpy dots would
                # accumulate differently on the massive-activation magnitudes.
                logits_all = (torch.matmul(q_rot[0], k_rot[0].transpose(1, 2)) * scaling
                              ).cpu().numpy()                # (H,N,N) fp32
                for h in range(H):
                    keys_h = k_lh[h]                          # (N,hd)
                    q_h = q_lh[h]                             # (N,hd)
                    logits_h = logits_all[h]                  # (N,N)
                    for t in ts:
                        t = int(t)
                        m = t + 1
                        p = A[h, t, :m].astype(np.float64)
                        s = p.sum()
                        if s <= 0:
                            continue
                        p = p / s
                        keys = keys_h[:m]                    # (m,hd)

                        # --- sink-included metrics ---
                        # regime labels are assigned in a post-pass, using a delta_sep
                        # threshold calibrated to THIS run's delta_group distribution
                        # (project v1c approach: real keys center delta near 0, not 0.10).
                        mb = metric_block(p, keys)

                        # --- sink-excluded (drop position 0, renormalize) ---
                        if m > 1:
                            p_ns = p[1:].copy()
                            s_ns = p_ns.sum()
                        else:
                            p_ns = p[1:].copy()
                            s_ns = 0.0
                        if s_ns > 0:
                            p_ns = p_ns / s_ns
                            keys_ns = keys[1:]
                            mb_ns = metric_block(p_ns, keys_ns)
                        else:
                            mb_ns = {k: np.nan for k in mb}

                        # --- competitor geometry (H2) ---
                        kstar = int(p.argmax())
                        # attended set via count_k mass=0.9 -> top indices
                        order = np.argsort(p)[::-1]
                        csum = np.cumsum(p[order])
                        kc = int((csum < 0.9).sum() + 1)
                        attended = order[:kc]
                        comps = [j for j in attended if j != kstar][:8]

                        k_star = keys[kstar].astype(np.float64)
                        # logits from the model's own matmul row (not per-pair numpy dots)
                        logit_row = logits_h[t, :m].astype(np.float64)
                        beta_fix = float(logit_row[kstar])    # = top logit z_{k*}

                        n_comp = len(comps)
                        beta_fit = np.nan
                        r2_fit = np.nan
                        relerr_lpred_fix = np.nan
                        if n_comp >= 1:
                            kj = keys[comps].astype(np.float64)            # (c,hd)
                            delta_obs = logit_row[comps] - logit_row[kstar]  # (c,)
                            # cos(k_star, k_j) post-rotary
                            nstar = np.linalg.norm(k_star)
                            nj = np.linalg.norm(kj, axis=1)
                            alpha = (kj @ k_star) / np.clip(nj * nstar, 1e-12, None)
                            am1 = alpha - 1.0
                            delta_pred_fix = beta_fix * am1
                            denom = float(np.sum(am1 * am1))
                            if denom > 1e-18:
                                beta_fit = float(np.sum(am1 * delta_obs) / denom)
                                pred_fit = beta_fit * am1
                                # R2 of fit
                                ss_res = float(np.sum((delta_obs - pred_fit) ** 2))
                                ss_tot = float(np.sum((delta_obs - delta_obs.mean()) ** 2))
                                r2_fit = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else np.nan
                                delta_pred_fit = pred_fit
                            else:
                                delta_pred_fit = np.full_like(am1, np.nan)

                            # accuracy gate: Δ_obs == log(p_j / p_{k*})
                            # fp32 attention probs cannot represent log-ratios of
                            # near-zero entries -> check only where p_j > 1e-5 (fp32
                            # prob resolution). Δ_obs comes from the model's own logit
                            # matmul, so the identity is exact above that floor.
                            with np.errstate(divide="ignore"):
                                log_ratio = np.log(p[comps] / p[kstar])
                            gate_mask = np.asarray(p[comps]) > 1e-5
                            if gate_mask.any():
                                md = float(np.max(
                                    np.abs(delta_obs[gate_mask] - log_ratio[gate_mask])))
                                if md > max_abs_identity:
                                    max_abs_identity = md
                                n_identity_checked += int(gate_mask.sum())

                            # L_pred_fix = sum exp(Δ_pred_fix)/(1+sum...)
                            ssum = float(np.sum(np.exp(delta_pred_fix)))
                            l_pred_fix = ssum / (1.0 + ssum)
                            l_obs = mb["L"]
                            if l_obs > 1e-9:
                                relerr_lpred_fix = abs(l_pred_fix - l_obs) / l_obs

                            # competitor-pair rows (regime joined in post-pass via qid)
                            qid = len(per_query_rows)
                            for jj in range(n_comp):
                                pair_rows.append(dict(
                                    qid=qid, seq=si, layer=L, head=h, t=t, L=l_obs,
                                    delta_obs=float(delta_obs[jj]),
                                    delta_pred_fix=float(delta_pred_fix[jj]),
                                    delta_pred_fit=float(delta_pred_fit[jj]),
                                    alpha_j=float(alpha[jj]),
                                ))

                        per_query_rows.append(dict(
                            seq=si, layer=L, head=h, t=t,
                            L=mb["L"], p_sink=float(p[0]), max_p=mb["max_p"],
                            k_eff=mb["k_eff"], IPR=mb["IPR"], renyi2=mb["renyi2"],
                            h_norm=mb["h_norm"], m1=mb["m1"], count_k=int(mb["count_k"]),
                            delta_group=mb["delta_group"],
                            L_nosink=mb_ns["L"], max_p_nosink=mb_ns["max_p"],
                            k_eff_nosink=mb_ns["k_eff"], IPR_nosink=mb_ns["IPR"],
                            renyi2_nosink=mb_ns["renyi2"], h_norm_nosink=mb_ns["h_norm"],
                            m1_nosink=mb_ns["m1"],
                            count_k_nosink=(int(mb_ns["count_k"]) if not np.isnan(mb_ns["count_k"]) else -1),
                            delta_group_nosink=mb_ns["delta_group"],
                            n_comp=n_comp, beta_fix=beta_fix, beta_fit=beta_fit,
                            R2_fit=r2_fit, relerr_Lpred_fix=relerr_lpred_fix,
                        ))
            if (si + 1) % 25 == 0:
                print(f"[info] processed {si + 1}/{len(seqs)} seqs, "
                      f"{len(per_query_rows)} query rows")
    finally:
        restore()

    # ---- accuracy gate ----
    print(f"\n[GATE] Δ_obs ≡ log(p_j/p_k*) checked on {n_identity_checked} queries, "
          f"max abs diff = {max_abs_identity:.3e} (atol 1e-3)")
    gate_pass = max_abs_identity < 1e-3
    assert gate_pass, (
        f"Accuracy gate FAILED: max abs diff {max_abs_identity:.3e} >= 1e-3")
    print("[GATE] PASS")

    pq = pd.DataFrame(per_query_rows)
    pairs = pd.DataFrame(pair_rows)

    # ---- regime calibration (project v1c approach) ----
    # classify()/Thresholds are imported, but the default delta_sep=0.10 is
    # synthetic-calibrated; real post-rotary keys center delta_group near 0, so it
    # collapses everything to averaging. Calibrate delta_sep to this run's median
    # delta_group (the v1c "above-median == separated" rule) and pass it to classify.
    delta_sep_cal = float(pq["delta_group"].median())
    th = Thresholds(delta_sep=delta_sep_cal)
    print(f"[info] calibrated delta_sep (median delta_group) = {delta_sep_cal:.4f}")
    pq["regime"] = [regime_label(k, d, th) for k, d in
                    zip(pq["k_eff"], pq["delta_group"])]
    pq["regime_nosink"] = [
        regime_label(k, d, th) if not (np.isnan(k) or np.isnan(d)) else "na"
        for k, d in zip(pq["k_eff_nosink"], pq["delta_group_nosink"])]
    # join regime onto competitor-pair rows by qid
    pairs = pairs.merge(pq[["regime"]].reset_index().rename(columns={"index": "qid"}),
                        on="qid", how="left")
    if len(pairs) > 50000:
        pairs = pairs.sample(n=50000, random_state=args.seed).reset_index(drop=True)

    RESULTS.mkdir(parents=True, exist_ok=True)
    pq_path = RESULTS / f"leakgeom_{sname}_perquery.parquet"
    pair_path = RESULTS / f"leakgeom_{sname}_pairs.parquet"
    pq.to_parquet(pq_path, index=False)
    pairs.to_parquet(pair_path, index=False)
    print(f"[io] wrote {pq_path} ({len(pq)} rows)")
    print(f"[io] wrote {pair_path} ({len(pairs)} rows)")

    analyze_and_plot(pq, pairs, sname, max_abs_identity, delta_sep_cal, args)


# ---------------------------------------------------------------------------
def _lin_r2(x, y):
    """OLS y = a*x + b ; return slope a, intercept b, R2."""
    x = np.asarray(x, float); y = np.asarray(y, float)
    if x.size < 2 or np.allclose(x, x[0]):
        return np.nan, np.nan, np.nan
    A = np.vstack([x, np.ones_like(x)]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    pred = a * x + b
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-18 else np.nan
    return a, b, float(r2)


def analyze_and_plot(pq, pairs, sname, max_abs_identity, delta_sep_cal, args):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS.mkdir(parents=True, exist_ok=True)

    # ---- H1 regression (low-L: k_eff ~ 1 + a*L) ----
    low = pq[pq["L"] < 0.3]
    a_h1, b_h1, r2_h1 = _lin_r2(low["L"], low["k_eff"])
    # entropy monotone in L: spearman sign
    from scipy.stats import spearmanr
    rho_ent, _ = spearmanr(pq["L"], pq["renyi2"])

    # ===== Plot A (H1) =====
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.5))
    samp = pq.sample(n=min(20000, len(pq)), random_state=0)
    ax[0].scatter(samp["L"], samp["renyi2"], s=2, alpha=0.2)
    ax[0].set_xlabel("L = 1 - max_p"); ax[0].set_ylabel("renyi2 entropy")
    ax[0].set_title(f"A1: entropy vs L (spearman rho={rho_ent:.3f})")
    ax[1].scatter(samp["L"], samp["k_eff"], s=2, alpha=0.2)
    xs = np.linspace(0, 0.3, 50)
    ax[1].plot(xs, 1 + a_h1 * xs, "r-", lw=2,
               label=f"k_eff≈1+{a_h1:.2f}·L (R²={r2_h1:.3f}, L<0.3)")
    ax[1].set_xlabel("L"); ax[1].set_ylabel("k_eff"); ax[1].legend()
    ax[1].set_title("A2: k_eff vs L")
    fig.tight_layout()
    fig.savefig(PLOTS / f"A_h1_{sname}.png", dpi=120); plt.close(fig)

    # ===== Plot B (H2): Δ_obs vs Δ_pred_fix, colored by L =====
    fig, ax = plt.subplots(figsize=(6, 5.5))
    pb = pairs.sample(n=min(30000, len(pairs)), random_state=0)
    sc = ax.scatter(pb["delta_pred_fix"], pb["delta_obs"], c=pb["L"],
                    s=3, alpha=0.3, cmap="viridis")
    lim = [min(pb["delta_pred_fix"].min(), pb["delta_obs"].min()),
           max(pb["delta_pred_fix"].max(), pb["delta_obs"].max())]
    ax.plot(lim, lim, "k--", lw=1, label="y=x")
    ax.set_xlabel("Δ_pred_fix = β_fix·(α_j-1)"); ax.set_ylabel("Δ_obs")
    ax.set_title("B (H2): Δ_obs vs Δ_pred_fix"); ax.legend()
    fig.colorbar(sc, ax=ax, label="L")
    fig.tight_layout()
    fig.savefig(PLOTS / f"B_h2_scatter_{sname}.png", dpi=120); plt.close(fig)

    # ---- L-bin fit quality ----
    bins = np.linspace(0, 1.0, 11)
    pqv = pq[pq["n_comp"] >= 1].copy()
    pqv["Lbin"] = pd.cut(pqv["L"], bins)
    grp = pqv.groupby("Lbin", observed=True)
    centers = [iv.mid for iv in grp.groups.keys()]
    med_relerr = grp["relerr_Lpred_fix"].median().values
    med_r2fit = grp["R2_fit"].median().values

    # ===== Plot C (core): fix relerr + fit R2 vs L-bin =====
    fig, ax1 = plt.subplots(figsize=(7, 5))
    ax1.plot(centers, med_relerr, "o-", color="crimson",
             label="fixed β: median relerr(L_pred vs L_obs)")
    ax1.set_xlabel("L bin center"); ax1.set_ylabel("median relerr (fixed β)", color="crimson")
    ax1.tick_params(axis="y", labelcolor="crimson")
    ax1.axhline(0.2, ls=":", color="crimson", alpha=0.5)
    ax2 = ax1.twinx()
    ax2.plot(centers, med_r2fit, "s-", color="navy",
             label="fit β: median R²_fit")
    ax2.set_ylabel("median R²_fit (fit β)", color="navy")
    ax2.tick_params(axis="y", labelcolor="navy")
    fig.suptitle("C (core): H2 fit quality by L-bin")
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="upper center", fontsize=8)
    fig.tight_layout()
    fig.savefig(PLOTS / f"C_h2_fit_by_Lbin_{sname}.png", dpi=120); plt.close(fig)

    # ===== Plot C' : same, per regime =====
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    colors = {"single": "green", "metastable": "orange", "global": "purple"}
    for reg, c in colors.items():
        sub = pqv[pqv["regime"] == reg]
        if len(sub) == 0:
            continue
        g = sub.groupby("Lbin", observed=True)
        cc = [iv.mid for iv in g.groups.keys()]
        ax[0].plot(cc, g["relerr_Lpred_fix"].median().values, "o-", color=c, label=reg)
        ax[1].plot(cc, g["R2_fit"].median().values, "s-", color=c, label=reg)
    ax[0].axhline(0.2, ls=":", color="gray")
    ax[0].set_xlabel("L bin"); ax[0].set_ylabel("median relerr (fixed β)")
    ax[0].set_title("C'1: fixed-β relerr by regime"); ax[0].legend()
    ax[1].set_xlabel("L bin"); ax[1].set_ylabel("median R²_fit (fit β)")
    ax[1].set_title("C'2: fit-β R² by regime"); ax[1].legend()
    fig.tight_layout()
    fig.savefig(PLOTS / f"Cprime_h2_fit_by_regime_{sname}.png", dpi=120); plt.close(fig)

    write_results_md(pq, pqv, pairs, sname, max_abs_identity, delta_sep_cal,
                     a_h1, r2_h1, rho_ent, centers, med_relerr, med_r2fit, args)


def _median_relerr_in_regime(pqv, reg):
    sub = pqv[pqv["regime"] == reg]["relerr_Lpred_fix"].dropna()
    return float(sub.median()) if len(sub) else float("nan")


def _corr_in_regime(pairs, reg):
    s = pairs[pairs["regime"] == reg]
    if len(s) < 5:
        return float("nan")
    return float(np.corrcoef(s["delta_pred_fix"], s["delta_obs"])[0, 1])


def write_results_md(pq, pqv, pairs, sname, max_abs_identity, delta_sep_cal,
                     a_h1, r2_h1, rho_ent, centers, med_relerr, med_r2fit, args):
    # H1 gate
    h1_pass = (r2_h1 > 0.9) and (rho_ent > 0)
    # H2 gates
    relerr_single = _median_relerr_in_regime(pqv, "single")
    relerr_meta = _median_relerr_in_regime(pqv, "metastable")
    relerr_global = _median_relerr_in_regime(pqv, "global")
    meta_worse = (relerr_meta > relerr_single) if not (
        np.isnan(relerr_meta) or np.isnan(relerr_single)) else False
    h2_pass = (relerr_single < 0.2) and meta_worse
    # denominator-free check: does Δ_pred_fix actually track Δ_obs?
    corr_single = _corr_in_regime(pairs, "single")
    corr_meta = _corr_in_regime(pairs, "metastable")
    corr_global = _corr_in_regime(pairs, "global")

    r2_single = float(pqv[pqv["regime"] == "single"]["R2_fit"].dropna().median()) \
        if len(pqv[pqv["regime"] == "single"]) else float("nan")
    r2_meta = float(pqv[pqv["regime"] == "metastable"]["R2_fit"].dropna().median()) \
        if len(pqv[pqv["regime"] == "metastable"]) else float("nan")

    # sink flip ratio: regime != regime_nosink (per-query); also per-head fraction
    valid = pq[pq["regime_nosink"] != "na"]
    flip_query = float((valid["regime"] != valid["regime_nosink"]).mean()) if len(valid) else float("nan")
    # per-head: does dominant regime flip?
    def dom(s):
        return s.value_counts().idxmax() if len(s) else None
    head_flips = 0; head_total = 0
    for (lyr, hd), g in valid.groupby(["layer", "head"]):
        d_in = dom(g["regime"]); d_ns = dom(g["regime_nosink"])
        head_total += 1
        if d_in != d_ns:
            head_flips += 1
    head_flip_ratio = head_flips / head_total if head_total else float("nan")

    reg_counts = pq["regime"].value_counts().to_dict()

    lines = []
    lines.append(f"# Leakage·Geometry Probe — {args.model}\n")
    lines.append(f"_n_seq={args.n_seq}, max_tok={args.max_tok}, t_stride={args.t_stride}, "
                 f"seed={args.seed}; {len(pq)} per-query rows._\n")
    lines.append("## Accuracy gate (extraction correctness)\n")
    lines.append(f"- Δ_obs ≡ log(p_j/p_k*) : max abs diff = **{max_abs_identity:.3e}** "
                 f"(atol 1e-3) → **{'PASS' if max_abs_identity < 1e-3 else 'FAIL'}**\n")

    lines.append("## H1 (sanity: 지표가 L을 본다)\n")
    lines.append(f"- low-L (L<0.3) regression `k_eff ≈ 1 + a·L`: a = **{a_h1:.3f}**, "
                 f"R² = **{r2_h1:.3f}** (gate R²>0.9)")
    lines.append(f"- entropy(renyi2) monotone in L: spearman ρ = **{rho_ent:.3f}** (gate ρ>0)")
    lines.append(f"- **H1: {'PASS' if h1_pass else 'FAIL'}** — "
                 f"{'low-L에서 k_eff가 L에 선형이고 엔트로피가 단조' if h1_pass else '게이트 미달'}.\n")

    lines.append("## H2 (기하 예측: 핵심)\n")
    lines.append(f"- corr(Δ_pred_fix, Δ_obs) by regime: single = **{corr_single:.3f}**, "
                 f"metastable = **{corr_meta:.3f}**, global = **{corr_global:.3f}** "
                 f"(denominator-free; 1이면 형태 정확)")
    lines.append(f"- median relerr(L_pred_fix vs L_obs) by regime: "
                 f"single = **{relerr_single:.3f}**, metastable = **{relerr_meta:.3f}**, "
                 f"global = **{relerr_global:.3f}** (single gate <0.2; single은 L_obs≈0 "
                 f"라 분모 작아 relerr 과대평가됨)")
    lines.append(f"- median R²_fit (query별 fit β) by regime: single = **{r2_single:.3f}**, "
                 f"metastable = **{r2_meta:.3f}** (음수 = 평균보다도 못함)")
    lines.append(f"- metastable이 single보다 relerr 악화: **{meta_worse}** "
                 f"(Δrelerr = {relerr_meta - relerr_single:+.3f})")
    lines.append(f"- **H2: {'PASS' if h2_pass else 'FAIL'}**\n")

    lines.append("## Regime 분포\n")
    lines.append(f"- regime은 imported `classify`/`Thresholds` 로 라벨링하되, delta_sep을 "
                 f"이 run의 delta_group median = **{delta_sep_cal:.4f}** 로 보정 "
                 f"(project v1c: 합성 0.10은 실제 post-rotary 키에서 전부 averaging으로 붕괴).")
    lines.append(f"- query 단위 (sink 포함): {reg_counts}")
    lines.append("## Sink 민감도\n")
    lines.append(f"- sink 포함/제외가 classify 라벨을 뒤집는 query 비율: **{flip_query:.3f}**")
    lines.append(f"- sink 포함/제외가 head의 dominant regime을 뒤집는 head 비율: "
                 f"**{head_flip_ratio:.3f}** ({head_flips}/{head_total})\n")

    # final interpretation paragraph — diagnosis driven by denominator-free signals:
    # corr(Δ_pred_fix,Δ_obs) (form, fixed scale) and median R²_fit (form, best scale).
    lines.append("## 해석 (thesis metastable 관점) — 공식이 어디까지 맞고 어디서 깨지나\n")
    # form holds at single if the (α-1) lever explains Δ even with the best β (R²_fit>0)
    form_holds_single = (not np.isnan(r2_single)) and r2_single > 0.3
    form_holds_meta = (not np.isnan(r2_meta)) and r2_meta > 0.3
    fix_ok_single = (not np.isnan(corr_single)) and corr_single > 0.6

    if form_holds_single and not form_holds_meta:
        diag = (f"**형태가 single→metastable에서 깨진다**: query별 fit β R²이 single "
                f"({r2_single:.2f})에선 양호하나 metastable({r2_meta:.2f})에서 무너진다 — "
                f"고정 β까지 봐야 스케일/형태를 가르지만, fit β로도 Δ가 (α−1) 한 축으로 "
                f"설명 안 되므로 metastable은 **형태 문제**(다중 경쟁자/고차 상호작용). "
                f"thesis의 metastable '환원 불가'가 메커니즘 수준에서 재현됨.")
    elif (not form_holds_single) and (not form_holds_meta):
        diag = (f"**형태 문제 (전역)**: 코사인-선형 공식 Δ = β(α−1) 이 single에서조차 깨진다. "
                f"corr(Δ_pred_fix,Δ_obs)이 single={corr_single:.2f}, metastable={corr_meta:.2f}, "
                f"global={corr_global:.2f} 로 0 근처고, query별 fit β R²도 음수"
                f"(single={r2_single:.2f}, meta={r2_meta:.2f}) — 평균 예측보다 못하다. "
                f"원인: Pythia post-rotary 키의 **massive activation** 때문에 (a) 경쟁자 코사인 α가 "
                f"거의 1(median≈{pairs[pairs.regime!='na'].alpha_j.median():.3f})로 (α−1) 레버가 "
                f"소실되고 (b) β_fix=scaling·(q·k*)가 ±수천으로 폭주·부호 불안정해 "
                f"Δ_pred가 Δ_obs(order −1.5~−2.3)와 무관해진다. 즉 leakage는 단일 경쟁자 "
                f"코사인 기하로 환원되지 않는다 — 이는 스케일(β)이 아니라 **함수 형태** 자체의 실패다. "
                f"thesis 관점: metastable head의 leakage를 '키 코사인 한 축'으로 요약하려는 시도가 "
                f"이 모델에선 single 구간에서부터 부적합하며, 기하 예측의 *어긋남 시작점*은 "
                f"metastable이 아니라 massive-activation이 지배하는 retrieval 전반에 걸쳐 있다.")
    elif form_holds_single and form_holds_meta:
        diag = (f"**대체로 성립, 스케일만 흔들림**: fit β R²이 single({r2_single:.2f})·"
                f"metastable({r2_meta:.2f}) 모두 양호하니 코사인-선형 *형태*는 살아있고, "
                f"고정 β relerr(single={relerr_single:.2f}, meta={relerr_meta:.2f})의 악화는 "
                f"β 값(스케일) 문제다. metastable leakage는 기하로 설명 가능하나 scalar 하나로 "
                f"요약 안 됨 (thesis '독립 축'과 정합).")
    else:
        diag = (f"혼합 신호: corr(single={corr_single:.2f}, meta={corr_meta:.2f}), "
                f"fit R²(single={r2_single:.2f}, meta={r2_meta:.2f}), "
                f"고정 β relerr(single={relerr_single:.2f}, meta={relerr_meta:.2f}). "
                f"plots/C·C′ 곡선을 함께 보고 스케일/형태를 판정할 것.")
    lines.append(diag + "\n")

    out = ROOT / "results.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[io] wrote {out}")
    print("\n".join(lines[:30]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--n-seq", type=int, default=200)
    ap.add_argument("--max-tok", type=int, default=128)
    ap.add_argument("--t-stride", type=int, default=32, help="random t positions per seq")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    run(args)


if __name__ == "__main__":
    main()
