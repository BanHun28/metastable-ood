"""Follow-up B — is the H2 negative ("Δ ≠ β(α−1)") due to the *cosine definition*
(massive-activation contamination) or genuine geometry-irrelevance?

Reuses the extraction pipeline of scripts/leakage_geometry_probe.py:
  - capture_post_rotary  (apply_rotary_pos_emb monkeypatch, q & k)
  - load_sequences       (wikitext-2 test)
  - short_name
  - metrics / classify / cluster_separation  (project src, no new defs)
and the same invariants: fp32 load, model-identical torch matmul for logits,
sink incl/excl, causal t>=16, scaling = model attention.scaling, accuracy assert
Δ_obs ≡ log(p_j/p_k*) (atol 1e-3).

Variants of the key-similarity α (k* vs competitor k_j), all in ONE model load:
  b0  cos over full head_dim (=64)                       [baseline, prev single corr 0.24]
  b1  cos after dropping each head's top-m dominant dims (m in {1,2,3})
  b2  cos over rotary dims only [0:rotary_ndims]
For each: Δ_pred = β·(α−1) with β = fixed (scaling·q·k*) and β = per-query LSQ fit.
  b3  stratify H2 by quartile of a_qk = cos(q, k*) (post-rotary) — does geometry
      only live where q≈k* (true retrieval)?

    uv run python scripts/leakage_geometry_probe_B.py --model EleutherAI/pythia-160m --n-seq 200
"""
from __future__ import annotations
import argparse, importlib.util, sys, warnings
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from regime_ood.metrics import k_eff, cluster_separation          # noqa: E402
from regime_ood.regime import classify, Thresholds                # noqa: E402
from regime_ood.utils import RESULTS, set_seed                     # noqa: E402

# import the extraction primitives from the probe written in follow-up A
_spec = importlib.util.spec_from_file_location(
    "leakage_geometry_probe", ROOT / "scripts" / "leakage_geometry_probe.py")
_probe = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_probe)
capture_post_rotary = _probe.capture_post_rotary
load_sequences = _probe.load_sequences
short_name = _probe.short_name

warnings.filterwarnings("ignore")
PLOTS_B = ROOT / "plots_B"


def regime_label(k_eff_val, delta_group, th):
    r = classify(k_eff_val, delta_group, th).value
    return "global" if r == "averaging" else r


def cos_drop(k_star, k_j, drop_idx):
    """cos(k*, k_j) after zeroing dims in drop_idx (per-head dominant dims)."""
    a = k_star.copy(); b = k_j.copy()
    if len(drop_idx):
        a = np.delete(a, drop_idx)
        b = np.delete(b, drop_idx, axis=-1)
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b, axis=-1)
    return (b @ a) / np.clip(nb * na, 1e-12, None)


def run(args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    set_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    sname = short_name(args.model)

    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForCausalLM.from_pretrained(
        args.model, attn_implementation="eager", dtype=torch.float32).eval()

    cfg = model.config
    head_dim = cfg.hidden_size // cfg.num_attention_heads
    attn0 = model.gpt_neox.layers[0].attention
    scaling = float(getattr(attn0, "scaling", head_dim ** -0.5))
    rotary_ndims = int(getattr(attn0, "rotary_ndims",
                               round(head_dim * cfg.rope_parameters.get("partial_rotary_factor", 1.0))))
    nL = cfg.num_hidden_layers
    H = cfg.num_attention_heads
    print(f"[info] {args.model} head_dim={head_dim} rotary_ndims={rotary_ndims} "
          f"(rotary [0:{rotary_ndims}], non-rotary [{rotary_ndims}:{head_dim}]) "
          f"L={nL} H={H} scaling={scaling:.6g}")

    seqs = load_sequences(tok, args.n_seq, args.max_tok, args.seed)
    print(f"[info] loaded {len(seqs)} sequences")

    captured, restore = capture_post_rotary(model)

    # ---- PASS 1: per-(layer,head,dim) magnitude over all tokens (Step 0) ----
    # one model load; cheap forward sweep, accumulate sums only (no big cache).
    sum_sq = np.zeros((nL, H, head_dim))   # sum k_d^2
    sum_abs = np.zeros((nL, H, head_dim))  # sum |k_d|
    n_tok = np.zeros((nL, H))
    try:
        for ids in seqs:
            captured.clear()
            with torch.no_grad():
                model(input_ids=ids, output_attentions=False)
            for L in range(nL):
                _, k_rot = captured[L]                 # (1,H,N,hd)
                k = k_rot[0].cpu().numpy()             # (H,N,hd)
                sum_sq[L] += (k ** 2).sum(axis=1)
                sum_abs[L] += np.abs(k).sum(axis=1)
                n_tok[L] += k.shape[1]
    finally:
        pass  # keep patch active for pass 2

    mean_sq = sum_sq / n_tok[:, :, None]
    median_abs_proxy = sum_abs / n_tok[:, :, None]  # mean|k_d| (proxy; per-token median too heavy)
    # dominant dims per head: top-5 by mean k_d^2
    dom_top5 = np.argsort(mean_sq, axis=-1)[:, :, ::-1][:, :, :5]   # (L,H,5)
    # is each head's #1 dominant dim rotary or non-rotary?
    dom1 = dom_top5[:, :, 0]
    frac_dom_rotary = float((dom1 < rotary_ndims).mean())
    # top-3 dims to drop for b1 (m up to 3)
    dom_top3 = dom_top5[:, :, :3]

    print(f"[step0] fraction of heads whose #1 massive dim is ROTARY: {frac_dom_rotary:.3f} "
          f"(non-rotary: {1 - frac_dom_rotary:.3f})")

    # ---- PASS 2: full H2 with all α variants ----
    variants = ["b0", "b1_m1", "b1_m2", "b1_m3", "b2"]
    pair_rows = []          # one row per (query, competitor): all variant deltas
    query_rows = []         # one row per query: regime, a_qk, beta_fix, fit-R2 per variant
    flip_rows = []          # delta_group b0 vs b1 -> regime label per query (for Table2 flip)
    max_abs_identity = 0.0
    n_identity_checked = 0

    try:
        for si, ids in enumerate(seqs):
            captured.clear()
            with torch.no_grad():
                out = model(input_ids=ids, output_attentions=True)
            attentions = out.attentions
            N = ids.shape[1]
            cand_t = np.arange(16, N)
            if cand_t.size == 0:
                continue
            ts = rng.choice(cand_t, size=min(args.t_stride, cand_t.size), replace=False)

            for L in range(nL):
                A = attentions[L][0].float().cpu().numpy()
                q_rot, k_rot = captured[L]
                logits_all = (torch.matmul(q_rot[0], k_rot[0].transpose(1, 2)) * scaling
                              ).cpu().numpy()             # (H,N,N) fp32, model-identical
                q_lh = q_rot[0].cpu().numpy()
                k_lh = k_rot[0].cpu().numpy()
                for h in range(H):
                    drop3 = dom_top3[L, h]                # 3 dominant dims for this head
                    keys_h = k_lh[h]; q_h = q_lh[h]; logits_h = logits_all[h]
                    for t in ts:
                        t = int(t); m = t + 1
                        p = A[h, t, :m].astype(np.float64); s = p.sum()
                        if s <= 0:
                            continue
                        p = p / s
                        keys = keys_h[:m]
                        kstar = int(p.argmax())
                        order = np.argsort(p)[::-1]
                        csum = np.cumsum(p[order])
                        kc = int((csum < 0.9).sum() + 1)
                        comps = [j for j in order[:kc] if j != kstar][:8]
                        if len(comps) < 1:
                            continue
                        n_comp = len(comps)

                        q_t = q_h[t].astype(np.float64)
                        k_star = keys[kstar].astype(np.float64)
                        kj = keys[comps].astype(np.float64)           # (c,hd)
                        logit_row = logits_h[t, :m].astype(np.float64)
                        delta_obs = logit_row[comps] - logit_row[kstar]
                        beta_fix = float(logit_row[kstar])

                        # accuracy gate
                        with np.errstate(divide="ignore"):
                            log_ratio = np.log(p[comps] / p[kstar])
                        gmask = np.asarray(p[comps]) > 1e-5
                        if gmask.any():
                            md = float(np.max(np.abs(delta_obs[gmask] - log_ratio[gmask])))
                            max_abs_identity = max(max_abs_identity, md)
                            n_identity_checked += int(gmask.sum())

                        # a_qk = cos(q_t, k*) post-rotary (b3 stratifier)
                        a_qk = float((q_t @ k_star) /
                                     np.clip(np.linalg.norm(q_t) * np.linalg.norm(k_star), 1e-12, None))

                        # ---- alpha variants ----
                        nstar_full = np.linalg.norm(k_star)
                        nj_full = np.linalg.norm(kj, axis=1)
                        alpha = {
                            "b0": (kj @ k_star) / np.clip(nj_full * nstar_full, 1e-12, None),
                            "b1_m1": cos_drop(k_star, kj, drop3[:1]),
                            "b1_m2": cos_drop(k_star, kj, drop3[:2]),
                            "b1_m3": cos_drop(k_star, kj, drop3[:3]),
                            "b2": cos_drop(  # rotary only = drop all non-rotary dims
                                k_star, kj, np.arange(rotary_ndims, head_dim)),
                        }

                        qrow = dict(seq=si, layer=L, head=h, t=t,
                                    L=float(1 - p.max()), k_eff=k_eff(p),
                                    a_qk=a_qk, n_comp=n_comp, beta_fix=beta_fix)
                        for v in variants:
                            am1 = alpha[v] - 1.0
                            dpred_fix = beta_fix * am1
                            denom = float(np.sum(am1 * am1))
                            if denom > 1e-18:
                                bfit = float(np.sum(am1 * delta_obs) / denom)
                                pred_fit = bfit * am1
                                ss_res = float(np.sum((delta_obs - pred_fit) ** 2))
                                ss_tot = float(np.sum((delta_obs - delta_obs.mean()) ** 2))
                                r2_fit = (1 - ss_res / ss_tot) if ss_tot > 1e-18 else np.nan
                            else:
                                bfit, r2_fit = np.nan, np.nan
                                pred_fit = np.full_like(am1, np.nan)
                            qrow[f"R2fit_{v}"] = r2_fit
                            qrow[f"betafit_{v}"] = bfit
                            for jj in range(n_comp):
                                pair_rows.append(dict(
                                    qid=len(query_rows), variant=v, layer=L, head=h, t=t,
                                    L=qrow["L"], a_qk=a_qk,
                                    delta_obs=float(delta_obs[jj]),
                                    delta_pred_fix=float(dpred_fix[jj]),
                                    delta_pred_fit=float(pred_fit[jj]),
                                    alpha_j=float(alpha[v][jj])))
                        # delta_group with b0 keys and b1(m1)-cleaned keys for regime flip
                        dg_b0 = float(cluster_separation(p, keys))
                        keys_clean = np.delete(keys, drop3[:1], axis=-1)
                        dg_b1 = float(cluster_separation(p, keys_clean))
                        qrow["delta_group_b0"] = dg_b0
                        qrow["delta_group_b1"] = dg_b1
                        query_rows.append(qrow)
            if (si + 1) % 50 == 0:
                print(f"[pass2] {si + 1}/{len(seqs)} seqs, {len(query_rows)} queries")
    finally:
        restore()

    print(f"\n[GATE] Δ_obs ≡ log(p_j/p_k*) checked on {n_identity_checked} pairs, "
          f"max abs diff = {max_abs_identity:.3e} (atol 1e-3)")
    assert max_abs_identity < 1e-3, f"Accuracy gate FAILED: {max_abs_identity:.3e}"
    print("[GATE] PASS")

    qdf = pd.DataFrame(query_rows)
    pdf = pd.DataFrame(pair_rows)

    # regime via calibrated delta_sep (project v1c: run median of delta_group)
    dsep_b0 = float(qdf["delta_group_b0"].median())
    dsep_b1 = float(qdf["delta_group_b1"].median())
    th_b0 = Thresholds(delta_sep=dsep_b0)
    th_b1 = Thresholds(delta_sep=dsep_b1)
    qdf["regime"] = [regime_label(k, d, th_b0)
                     for k, d in zip(qdf["k_eff"], qdf["delta_group_b0"])]
    qdf["regime_b1"] = [regime_label(k, d, th_b1)
                        for k, d in zip(qdf["k_eff"], qdf["delta_group_b1"])]
    flip_ratio = float((qdf["regime"] != qdf["regime_b1"]).mean())
    print(f"[info] delta_sep b0={dsep_b0:.4f} b1={dsep_b1:.4f}; regime flip b0->b1 = {flip_ratio:.3f}")

    # join regime onto pair rows
    pdf = pdf.merge(qdf[["regime"]].reset_index().rename(columns={"index": "qid"}),
                    on="qid", how="left")

    RESULTS.mkdir(parents=True, exist_ok=True)
    qp = RESULTS / f"leakgeomB_{sname}_query.parquet"
    pp = RESULTS / f"leakgeomB_{sname}_pairs.parquet"
    qdf.to_parquet(qp, index=False)
    if len(pdf) > 300000:
        pdf = pdf.sample(n=300000, random_state=args.seed).reset_index(drop=True)
    pdf.to_parquet(pp, index=False)
    print(f"[io] wrote {qp} ({len(qdf)}), {pp} ({len(pdf)})")

    return dict(sname=sname, model=args.model, qdf=qdf, pdf=pdf, variants=variants,
                head_dim=head_dim, rotary_ndims=rotary_ndims, nL=nL, H=H,
                mean_sq=mean_sq, mean_abs=median_abs_proxy, dom_top5=dom_top5,
                frac_dom_rotary=frac_dom_rotary, dsep_b0=dsep_b0, dsep_b1=dsep_b1,
                flip_ratio=flip_ratio, max_abs_identity=max_abs_identity, args=args)


# ---------------------------------------------------------------------------
def corr(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    mask = np.isfinite(a) & np.isfinite(b)
    if mask.sum() < 5 or np.std(a[mask]) < 1e-12 or np.std(b[mask]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(a[mask], b[mask])[0, 1])


def table1(res):
    """rows=variants, cols=per-regime corr(Δpred_fix,Δobs) & median fit-R2."""
    pdf, qdf, variants = res["pdf"], res["qdf"], res["variants"]
    regimes = ["single", "metastable", "global"]
    rows = []
    for v in variants:
        sub = pdf[pdf["variant"] == v]
        row = {"variant": v}
        for reg in regimes:
            s = sub[sub["regime"] == reg]
            row[f"corr_{reg}"] = corr(s["delta_pred_fix"], s["delta_obs"])
            # median fit-R2 from query-level table
            qreg = qdf[qdf["regime"] == reg]
            row[f"R2fit_{reg}"] = float(qreg[f"R2fit_{v}"].median())
        rows.append(row)
    return pd.DataFrame(rows)


def make_plots(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS_B.mkdir(parents=True, exist_ok=True)
    sname = res["sname"]; pdf = res["pdf"]; qdf = res["qdf"]; variants = res["variants"]

    # Plot A: Δ_obs vs Δ_pred_fix per variant, colored by L, diagonal
    fig, ax = plt.subplots(1, len(variants), figsize=(4 * len(variants), 4), squeeze=False)
    for i, v in enumerate(variants):
        s = pdf[pdf["variant"] == v]
        s = s.sample(n=min(15000, len(s)), random_state=0)
        a = ax[0][i]
        sc = a.scatter(s["delta_pred_fix"], s["delta_obs"], c=s["L"], s=3, alpha=0.3, cmap="viridis")
        lim = [np.nanpercentile(s["delta_pred_fix"], 1), np.nanpercentile(s["delta_pred_fix"], 99)]
        a.plot(lim, lim, "k--", lw=1)
        a.set_xlim(lim); a.set_title(f"{v}\ncorr={corr(s['delta_pred_fix'], s['delta_obs']):.2f}")
        a.set_xlabel("Δ_pred_fix"); a.set_ylabel("Δ_obs" if i == 0 else "")
    fig.colorbar(sc, ax=ax[0][-1], label="L")
    fig.suptitle("Plot A: Δ_obs vs Δ_pred_fix by α-variant")
    fig.tight_layout(); fig.savefig(PLOTS_B / f"A_variants_{sname}.png", dpi=120); plt.close(fig)

    # Plot B: corr & fit-R2 by a_qk quartile, within single regime (b0 vs best variant)
    single = qdf[qdf["regime"] == "single"].copy()
    if len(single) > 20:
        single["aqk_q"] = pd.qcut(single["a_qk"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        psingle = pdf[pdf["regime"] == "single"].merge(
            single[["aqk_q"]].reset_index().rename(columns={"index": "qid"}), on="qid", how="inner")
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        for v in ["b0", "b1_m1", "b2"]:
            sub = psingle[psingle["variant"] == v]
            cs = [corr(sub[sub.aqk_q == q]["delta_pred_fix"], sub[sub.aqk_q == q]["delta_obs"])
                  for q in ["Q1", "Q2", "Q3", "Q4"]]
            ax[0].plot(["Q1", "Q2", "Q3", "Q4"], cs, "o-", label=v)
            r2 = [single[single.aqk_q == q][f"R2fit_{v}"].median() for q in ["Q1", "Q2", "Q3", "Q4"]]
            ax[1].plot(["Q1", "Q2", "Q3", "Q4"], r2, "s-", label=v)
        ax[0].set_title("b3: corr(Δpred_fix,Δobs) by a_qk quartile (single)")
        ax[0].set_xlabel("a_qk = cos(q,k*) quartile"); ax[0].set_ylabel("corr"); ax[0].legend()
        ax[0].axhline(0.5, ls=":", c="gray")
        ax[1].set_title("b3: median fit-R2 by a_qk quartile (single)")
        ax[1].set_xlabel("a_qk quartile"); ax[1].set_ylabel("median fit-R2"); ax[1].legend()
        ax[1].axhline(0, ls=":", c="gray")
        fig.tight_layout(); fig.savefig(PLOTS_B / f"B_aqk_quartile_{sname}.png", dpi=120); plt.close(fig)
        b3_corr = {v: [corr(psingle[(psingle.variant == v) & (psingle.aqk_q == q)]["delta_pred_fix"],
                            psingle[(psingle.variant == v) & (psingle.aqk_q == q)]["delta_obs"])
                       for q in ["Q1", "Q2", "Q3", "Q4"]] for v in ["b0", "b1_m1", "b2"]}
    else:
        b3_corr = {}
    return b3_corr


def write_md(res, t1, b3_corr):
    sname = res["sname"]; nL = res["nL"]; H = res["H"]
    rot = res["rotary_ndims"]; hd = res["head_dim"]
    dom = res["dom_top5"]; mean_sq = res["mean_sq"]

    # Table 2: massive-dim location + flip ratio
    dom1 = dom[:, :, 0]
    n_rot = int((dom1 < rot).sum()); n_nonrot = int((dom1 >= rot).sum())
    # example dominant dims (first 3 heads of layers 0, mid, last)
    lines = []
    lines.append(f"# Follow-up B — leakage geometry: cosine-definition vs geometry-irrelevance ({res['model']})\n")
    lines.append(f"_n_seq={res['args'].n_seq}, max_tok={res['args'].max_tok}, "
                 f"t_stride={res['args'].t_stride}, seed={res['args'].seed}; "
                 f"{len(res['qdf'])} queries._\n")

    lines.append("## Table 2 — massive-dim location & regime flip\n")
    lines.append(f"- head_dim={hd}, rotary [0:{rot}], non-rotary [{rot}:{hd}].")
    lines.append(f"- #1 massive dim (max mean k_d²) is **ROTARY in {n_rot}/{nL*H} heads, "
                 f"NON-ROTARY in {n_nonrot}/{nL*H}** (rotary fraction {res['frac_dom_rotary']:.3f}).")
    # how concentrated: ratio of top dim energy to total
    top1_energy = np.take_along_axis(mean_sq, dom[:, :, :1], axis=-1).sum(-1)
    tot_energy = mean_sq.sum(-1)
    conc = float(np.median(top1_energy / np.clip(tot_energy, 1e-12, None)))
    lines.append(f"- median fraction of key energy in the single #1 dim: **{conc:.3f}** "
                 f"(high => one massive dim dominates the dot product).")
    lines.append(f"- regime label flip (classify with b0 keys vs b1 outlier-dropped keys): "
                 f"**{res['flip_ratio']:.3f}** (delta_sep b0={res['dsep_b0']:.4f}, b1={res['dsep_b1']:.4f}).\n")

    lines.append("## Table 1 (core) — corr(Δ_pred_fix, Δ_obs) & median fit-R² by α-variant × regime\n")
    lines.append("| variant | corr single | corr meta | corr global | R²fit single | R²fit meta | R²fit global |")
    lines.append("|---|---|---|---|---|---|---|")
    for _, r in t1.iterrows():
        lines.append(f"| {r['variant']} | {r['corr_single']:.3f} | {r['corr_metastable']:.3f} | "
                     f"{r['corr_global']:.3f} | {r['R2fit_single']:.3f} | {r['R2fit_metastable']:.3f} | "
                     f"{r['R2fit_global']:.3f} |")
    lines.append("")

    b0_single = float(t1[t1.variant == "b0"]["corr_single"].iloc[0])
    best_var = t1.loc[t1["corr_single"].idxmax()]
    best_single = float(best_var["corr_single"])
    lines.append(f"- baseline b0 single corr = **{b0_single:.3f}**; best variant "
                 f"**{best_var['variant']}** single corr = **{best_single:.3f}**.\n")

    lines.append("## b3 — a_qk (=cos(q,k*)) quartile trend within single regime\n")
    if b3_corr:
        for v, cs in b3_corr.items():
            lines.append(f"- {v}: corr by a_qk quartile Q1→Q4 = "
                         f"[{', '.join(f'{c:.2f}' for c in cs)}]")
        q4 = max((cs[-1] for cs in b3_corr.values() if np.isfinite(cs[-1])), default=float("nan"))
    else:
        lines.append("- (single regime too small for a_qk stratification)")
        q4 = float("nan")
    lines.append("")

    # branch decision
    recovered = best_single > 0.5
    b3_recovered = np.isfinite(q4) and q4 > 0.5
    lines.append("## 분기 판정\n")
    if recovered:
        verdict = ("**(i) 양성 — massive activation이 측정 오염**: b0 코사인의 single corr="
                   f"{b0_single:.2f} 가 {best_var['variant']} 에서 {best_single:.2f}(>0.5)로 회복. "
                   "지배 차원/non-rotary 성분을 제거한 올바른 유사도면 Δ=β(α−1) 형태가 "
                   "single-retrieval을 설명한다. 이전 H2 음성은 코사인 정의 탓이었다.")
    elif b3_recovered:
        verdict = ("**(ii) 조건부 양성 — 진짜 retrieval head에서만 유효**: 변형으론 약하나 "
                   f"a_qk(=cos(q,k*)) 상위 사분위에서 single corr이 {q4:.2f}(>0.5)로 회복. "
                   "기하는 q≈k* 인 진짜 retrieval 질의에서만 산다.")
    else:
        verdict = ("**(iii) 강한 음성 — 코사인으로 환원 불가**: b1(지배차원 드롭)·b2(회전부만)·"
                   f"b3(a_qk 층화) 어느 것도 single corr을 0.5 위로 못 올림(b0={b0_single:.2f}, "
                   f"best={best_single:.2f}, a_qk Q4={q4:.2f}). leakage는 단일 경쟁자 코사인 "
                   "유사도로 환원되지 않는다.")
    lines.append(verdict + "\n")

    lines.append("## thesis (metastable / fixed-point) 관점\n")
    if recovered or b3_recovered:
        lines.append(
            "기하가 (전부 또는 retrieval head에 한해) 살아있다면, metastable의 leakage는 "
            "'키 코사인 유사도'라는 단일 축으로 부분 설명되며, fixed-point 관점에서 metastable은 "
            "k*와 경쟁자가 키-공간에서 가까운(α→1) 영역으로 재서술된다. 다만 그 설명은 massive "
            "activation을 걷어낸 *부분공간* 코사인에서만 성립하므로, scalar 엔트로피가 보는 것과 "
            "다른 축(C2 비환원성)이라는 thesis 주장과 충돌하지 않는다.\n")
    else:
        lines.append(
            "기하가 single 구간에서조차 코사인으로 환원되지 않으면, metastable leakage는 단일 "
            "경쟁자-쌍 기하가 아니라 다중 경쟁자 분포·massive-activation 지배 logit의 산물이다. "
            "fixed-point 관점에서 metastable은 '키 코사인이 만드는 얕은 우물'이 아니라 massive "
            "차원이 만드는 비등방 에너지면 위의 상태이며, 이는 코사인 유사도로 요약하려는 어떤 "
            "scalar로도 포착되지 않는다 — thesis의 비환원성(C2)을 메커니즘 수준에서 강화한다.\n")

    out = ROOT / "results_B.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"[io] wrote {out}")
    print("\n".join(lines))
    return recovered, b3_recovered


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="EleutherAI/pythia-160m")
    ap.add_argument("--n-seq", type=int, default=200)
    ap.add_argument("--max-tok", type=int, default=128)
    ap.add_argument("--t-stride", type=int, default=32)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = run(args)
    t1 = table1(res)
    b3_corr = make_plots(res)
    write_md(res, t1, b3_corr)


if __name__ == "__main__":
    main()
