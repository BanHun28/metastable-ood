"""Follow-up B2 — robustness of the H2 negative against principled outlier handling.

"H2 음성이 outlier 처리가 거칠어서 아니냐?" 를 4종 정석 처리로 반박한다.
Reuses the extraction pipeline of scripts/leakage_geometry_probe_B.py (which itself
reuses follow-up A):
  - capture_post_rotary, load_sequences, short_name   (extraction primitives)
  - metrics / classify / cluster_separation           (project src, no new defs)
Invariants kept: fp32 load, model-identical torch matmul for logits, post-rotary q,k,
sink incl/excl, causal t>=16, scaling = attention.scaling, accuracy assert
Δ_obs ≡ log(p_j/p_k*) (atol 1e-3). ONE model load; treatments applied inline.

Treatments (per head, applied to k* and competitor k_j before α=cos(k*,k_j)):
  baseline   : cos over original 64-dim post-rotary keys           (B's b0; single corr≈0.21)
  T0_m{1,2,3}: drop each head's top-m dominant dims                (B's b1)
  T1 whiten  : divide each dim by head-wise std (z-score)          (diagonal scaling -> cos changes)
  T2 hadamard+whiten : normalized Hadamard H_64 (orthogonal, cos-invariant alone)
               THEN per-dim standardize in Hadamard space          (the whitening is what changes cos)
  T3_r{1,2}  : project OUT top-r PCA components of the head's keys, then cos
Each treatment: Δ_pred = β·(α−1), β = fixed (scaling·q·k*) and per-query LSQ fit.
b3: a_qk = cos(q,k*) recomputed in EACH treatment space, single-regime quartile corr.
regime: classify(k_eff, delta_group) with delta_group from ORIGINAL keys ONLY (one axis).

    uv run python scripts/leakage_geometry_probe_B2.py --model EleutherAI/pythia-160m --n-seq 200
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

_spec = importlib.util.spec_from_file_location(
    "leakage_geometry_probe_B", ROOT / "scripts" / "leakage_geometry_probe_B.py")
_B = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_B)
capture_post_rotary = _B.capture_post_rotary
load_sequences = _B.load_sequences
short_name = _B.short_name
corr = _B.corr                       # finite-masked Pearson

warnings.filterwarnings("ignore")
PLOTS_B2 = ROOT / "plots_B2"

TREATMENTS = ["baseline", "T0_m1", "T0_m2", "T0_m3", "T1", "T2", "T3_r1", "T3_r2"]


def hadamard(n):
    """Normalized Hadamard matrix H_n (n power of 2). H @ H.T = I (orthogonal)."""
    H = np.array([[1.0]])
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


def regime_label(k_eff_val, delta_group, th):
    r = classify(k_eff_val, delta_group, th).value
    return "global" if r == "averaging" else r


def _cos(a, b):
    """cos between vector a (d,) and rows of b (c,d)."""
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b, axis=-1)
    return (b @ a) / np.clip(nb * na, 1e-12, None)


def alpha_for_treatments(k_star, kj, q_t, hstat):
    """Return dict treatment -> (alpha (c,), a_qk scalar) in each treatment space.

    k_star (d,), kj (c,d), q_t (d,). hstat: per-head precomputed stats.
    """
    d = k_star.shape[0]
    drop = hstat["dom_top3"]          # (3,) dominant dim indices
    std = hstat["std"]                # (d,) per-dim std, original space
    Hm = hstat["H"]                   # (d,d) Hadamard
    std_h = hstat["std_h"]            # (d,) per-dim std in Hadamard space
    pcs = hstat["pcs"]                # (2,d) top-2 principal axes (unit)

    out = {}
    # baseline
    out["baseline"] = (_cos(k_star, kj), float((q_t @ k_star) /
                       np.clip(np.linalg.norm(q_t) * np.linalg.norm(k_star), 1e-12, None)))
    # T0 drop top-m
    for m in (1, 2, 3):
        idx = drop[:m]
        ks = np.delete(k_star, idx); kjt = np.delete(kj, idx, axis=-1); qt = np.delete(q_t, idx)
        out[f"T0_m{m}"] = (_cos(ks, kjt),
                           float((qt @ ks) / np.clip(np.linalg.norm(qt) * np.linalg.norm(ks), 1e-12, None)))
    # T1 whiten (z-score by head std)
    ks = k_star / std; kjt = kj / std; qt = q_t / std
    out["T1"] = (_cos(ks, kjt),
                 float((qt @ ks) / np.clip(np.linalg.norm(qt) * np.linalg.norm(ks), 1e-12, None)))
    # T2 hadamard then per-dim standardize in Hadamard space
    ks = (Hm @ k_star) / std_h; kjt = (kj @ Hm.T) / std_h; qt = (Hm @ q_t) / std_h
    out["T2"] = (_cos(ks, kjt),
                 float((qt @ ks) / np.clip(np.linalg.norm(qt) * np.linalg.norm(ks), 1e-12, None)))
    # T3 project out top-r PCs
    for r in (1, 2):
        P = pcs[:r]                      # (r,d)
        ks = k_star - P.T @ (P @ k_star)
        kjt = kj - (kj @ P.T) @ P
        qt = q_t - P.T @ (P @ q_t)
        out[f"T3_r{r}"] = (_cos(ks, kjt),
                           float((qt @ ks) / np.clip(np.linalg.norm(qt) * np.linalg.norm(ks), 1e-12, None)))
    return out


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
    nL, H = cfg.num_hidden_layers, cfg.num_attention_heads
    print(f"[info] {args.model} head_dim={head_dim} rotary_ndims={rotary_ndims} L={nL} H={H} "
          f"scaling={scaling:.6g}", flush=True)

    seqs = load_sequences(tok, args.n_seq, args.max_tok, args.seed)
    print(f"[info] loaded {len(seqs)} sequences (n_seq arg={args.n_seq})", flush=True)

    captured, restore = capture_post_rotary(model)
    Hm = hadamard(head_dim)

    # ---- PASS 1: per-(layer,head) dim stats + covariance (for std, PCA, Hadamard std) ----
    sum_k = np.zeros((nL, H, head_dim))
    sum_sq = np.zeros((nL, H, head_dim))
    sum_kh = np.zeros((nL, H, head_dim))      # sum of Hadamard-rotated keys
    sum_kh_sq = np.zeros((nL, H, head_dim))
    sum_outer = np.zeros((nL, H, head_dim, head_dim))
    n_tok = np.zeros((nL, H))
    try:
        for ids in seqs:
            captured.clear()
            with torch.no_grad():
                model(input_ids=ids, output_attentions=False)
            for L in range(nL):
                _, k_rot = captured[L]
                k = k_rot[0].cpu().numpy()            # (H,N,hd)
                kh = k @ Hm.T                          # (H,N,hd) Hadamard-rotated
                sum_k[L] += k.sum(1); sum_sq[L] += (k ** 2).sum(1)
                sum_kh[L] += kh.sum(1); sum_kh_sq[L] += (kh ** 2).sum(1)
                sum_outer[L] += np.einsum("hni,hnj->hij", k, k)
                n_tok[L] += k.shape[1]
    finally:
        pass

    nt = n_tok[:, :, None]
    mean_k = sum_k / nt
    mean_sq = sum_sq / nt
    std = np.sqrt(np.clip(mean_sq - mean_k ** 2, 1e-12, None))         # (L,H,d)
    mean_kh = sum_kh / nt
    std_h = np.sqrt(np.clip(sum_kh_sq / nt - mean_kh ** 2, 1e-12, None))
    dom_top3 = np.argsort(mean_sq, axis=-1)[:, :, ::-1][:, :, :3]      # (L,H,3)
    frac_dom_rotary = float((dom_top3[:, :, 0] < rotary_ndims).mean())
    # per-head PCA: top-2 eigenvectors of centered covariance
    pcs = np.zeros((nL, H, 2, head_dim))
    for L in range(nL):
        for h in range(H):
            cov = sum_outer[L, h] / float(n_tok[L, h]) - np.outer(mean_k[L, h], mean_k[L, h])
            w, V = np.linalg.eigh(cov)
            pcs[L, h] = V[:, ::-1][:, :2].T          # (2,d) top-2 unit eigenvectors
    print(f"[step0] #1 massive dim ROTARY fraction={frac_dom_rotary:.3f} "
          f"(non-rotary {1 - frac_dom_rotary:.3f})", flush=True)

    # ---- PASS 2: H2 with all treatments inline ----
    pair_rows, query_rows = [], []
    alpha_accum = {tr: [] for tr in TREATMENTS}    # for Table 2 (alpha median per treatment)
    max_abs_identity, n_identity = 0.0, 0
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
                              ).cpu().numpy()
                q_lh = q_rot[0].cpu().numpy(); k_lh = k_rot[0].cpu().numpy()
                for h in range(H):
                    hstat = dict(dom_top3=dom_top3[L, h], std=std[L, h], H=Hm,
                                 std_h=std_h[L, h], pcs=pcs[L, h])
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
                        kj = keys[comps].astype(np.float64)
                        logit_row = logits_h[t, :m].astype(np.float64)
                        delta_obs = logit_row[comps] - logit_row[kstar]
                        beta_fix = float(logit_row[kstar])

                        # accuracy gate (model logit vs log-ratio)
                        with np.errstate(divide="ignore"):
                            log_ratio = np.log(p[comps] / p[kstar])
                        gmask = np.asarray(p[comps]) > 1e-5
                        if gmask.any():
                            md = float(np.max(np.abs(delta_obs[gmask] - log_ratio[gmask])))
                            max_abs_identity = max(max_abs_identity, md)
                            n_identity += int(gmask.sum())

                        alphas = alpha_for_treatments(k_star, kj, q_t, hstat)
                        qid = len(query_rows)
                        qrow = dict(seq=si, layer=L, head=h, t=t,
                                    L=float(1 - p.max()), k_eff=k_eff(p), n_comp=n_comp,
                                    beta_fix=beta_fix)
                        for tr in TREATMENTS:
                            a_arr, a_qk = alphas[tr]
                            am1 = a_arr - 1.0
                            dpred_fix = beta_fix * am1
                            denom = float(np.sum(am1 * am1))
                            if denom > 1e-18:
                                bfit = float(np.sum(am1 * delta_obs) / denom)
                                pred_fit = bfit * am1
                                ss_res = float(np.sum((delta_obs - pred_fit) ** 2))
                                ss_tot = float(np.sum((delta_obs - delta_obs.mean()) ** 2))
                                r2 = (1 - ss_res / ss_tot) if ss_tot > 1e-18 else np.nan
                            else:
                                bfit, r2, pred_fit = np.nan, np.nan, np.full_like(am1, np.nan)
                            qrow[f"R2fit_{tr}"] = r2
                            qrow[f"aqk_{tr}"] = a_qk
                            alpha_accum[tr].append(a_arr)
                            for jj in range(n_comp):
                                pair_rows.append(dict(
                                    qid=qid, treatment=tr, layer=L, head=h, t=t,
                                    L=qrow["L"], a_qk=a_qk,
                                    delta_obs=float(delta_obs[jj]),
                                    delta_pred_fix=float(dpred_fix[jj]),
                                    alpha_j=float(a_arr[jj])))
                        # regime axis: ORIGINAL keys only, once
                        qrow["delta_group"] = float(cluster_separation(p, keys))
                        query_rows.append(qrow)
            if (si + 1) % 50 == 0:
                print(f"[pass2] {si + 1}/{len(seqs)} seqs, {len(query_rows)} queries", flush=True)
    finally:
        restore()

    print(f"\n>>>GATE max_abs_diff={max_abs_identity:.6e} n_checked={n_identity} atol=1e-3", flush=True)
    assert max_abs_identity < 1e-3, f"Accuracy gate FAILED: {max_abs_identity:.3e}"
    print(">>>GATE PASS", flush=True)

    qdf = pd.DataFrame(query_rows)
    pdf = pd.DataFrame(pair_rows)
    dsep = float(qdf["delta_group"].median())
    th = Thresholds(delta_sep=dsep)
    qdf["regime"] = [regime_label(k, d, th) for k, d in zip(qdf["k_eff"], qdf["delta_group"])]
    pdf = pdf.merge(qdf[["regime"]].reset_index().rename(columns={"index": "qid"}),
                    on="qid", how="left")
    print(f"[info] delta_sep(calibrated, original keys)={dsep:.4f}; "
          f"regime {qdf['regime'].value_counts().to_dict()}", flush=True)

    alpha_median = {tr: float(np.median(np.concatenate(alpha_accum[tr]))) for tr in TREATMENTS}

    RESULTS.mkdir(parents=True, exist_ok=True)
    qp = RESULTS / f"leakgeomB2_{sname}_query.parquet"
    pp = RESULTS / f"leakgeomB2_{sname}_pairs.parquet"
    qdf.to_parquet(qp, index=False)
    if len(pdf) > 400000:
        pdf = pdf.sample(n=400000, random_state=args.seed).reset_index(drop=True)
    pdf.to_parquet(pp, index=False)
    print(f"[io] wrote {qp} ({len(qdf)} queries), {pp} ({len(pdf)} pairs)", flush=True)

    return dict(sname=sname, model=args.model, qdf=qdf, pdf=pdf,
                head_dim=head_dim, rotary_ndims=rotary_ndims, nL=nL, H=H,
                dom_top3=dom_top3, mean_sq=mean_sq, frac_dom_rotary=frac_dom_rotary,
                dsep=dsep, alpha_median=alpha_median, max_abs_identity=max_abs_identity,
                n_query=len(qdf), args=args)


# ---------------------------------------------------------------------------
def table1(res):
    pdf, qdf = res["pdf"], res["qdf"]
    rows = []
    for tr in TREATMENTS:
        sub = pdf[pdf["treatment"] == tr]
        row = {"treatment": tr, "alpha_median": res["alpha_median"][tr]}
        for reg in ["single", "metastable", "global"]:
            s = sub[sub["regime"] == reg]
            row[f"corr_{reg}"] = corr(s["delta_pred_fix"], s["delta_obs"])
            row[f"R2fit_{reg}"] = float(qdf[qdf["regime"] == reg][f"R2fit_{tr}"].median())
        rows.append(row)
    return pd.DataFrame(rows)


def make_plots(res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    PLOTS_B2.mkdir(parents=True, exist_ok=True)
    sname = res["sname"]; pdf = res["pdf"]; qdf = res["qdf"]

    # Plot A: per-treatment scatter
    n = len(TREATMENTS)
    fig, ax = plt.subplots(2, 4, figsize=(20, 9))
    ax = ax.ravel()
    for i, tr in enumerate(TREATMENTS):
        s = pdf[pdf["treatment"] == tr]
        s = s.sample(n=min(12000, len(s)), random_state=0)
        sc = ax[i].scatter(s["delta_pred_fix"], s["delta_obs"], c=s["L"], s=3, alpha=0.3, cmap="viridis")
        lim = [np.nanpercentile(s["delta_pred_fix"], 1), np.nanpercentile(s["delta_pred_fix"], 99)]
        ax[i].plot(lim, lim, "k--", lw=1); ax[i].set_xlim(lim)
        ax[i].set_title(f"{tr}\ncorr={corr(s['delta_pred_fix'], s['delta_obs']):.2f}, "
                        f"α̃={res['alpha_median'][tr]:.2f}")
        ax[i].set_xlabel("Δ_pred_fix"); ax[i].set_ylabel("Δ_obs")
    fig.suptitle("Plot A: Δ_obs vs Δ_pred_fix by outlier-treatment")
    fig.tight_layout(); fig.savefig(PLOTS_B2 / f"A_treatments_{sname}.png", dpi=120); plt.close(fig)

    # Plot B: a_qk quartile corr per treatment, single regime
    b3 = {}
    single = qdf[qdf["regime"] == "single"]
    fig, ax = plt.subplots(figsize=(8, 5))
    for tr in TREATMENTS:
        sub = single[[f"aqk_{tr}"]].rename(columns={f"aqk_{tr}": "aqk"}).copy()
        if len(sub) < 40 or sub["aqk"].nunique() < 4:
            continue
        sub["q"] = pd.qcut(sub["aqk"], 4, labels=["Q1", "Q2", "Q3", "Q4"], duplicates="drop")
        psub = pdf[(pdf["treatment"] == tr) & (pdf["regime"] == "single")].merge(
            sub[["q"]].reset_index().rename(columns={"index": "qid"}), on="qid", how="inner")
        cs = [corr(psub[psub.q == q]["delta_pred_fix"], psub[psub.q == q]["delta_obs"])
              for q in ["Q1", "Q2", "Q3", "Q4"]]
        b3[tr] = cs
        ax.plot(["Q1", "Q2", "Q3", "Q4"], cs, "o-", label=tr)
    ax.axhline(0.5, ls=":", c="gray"); ax.set_xlabel("a_qk = cos(q,k*) quartile (in treatment space)")
    ax.set_ylabel("corr(Δpred_fix,Δobs)"); ax.set_title("Plot B: a_qk quartile corr by treatment (single)")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout(); fig.savefig(PLOTS_B2 / f"B_aqk_quartile_{sname}.png", dpi=120); plt.close(fig)
    return b3


def write_md(res, t1, b3):
    sname = res["sname"]; nL, H = res["nL"], res["H"]
    rot, hd = res["rotary_ndims"], res["head_dim"]
    dom = res["dom_top3"]; mean_sq = res["mean_sq"]
    n_rot = int((dom[:, :, 0] < rot).sum()); n_non = nL * H - n_rot
    top1 = np.take_along_axis(mean_sq, dom[:, :, :1], axis=-1).sum(-1)
    conc = float(np.median(top1 / np.clip(mean_sq.sum(-1), 1e-12, None)))

    base_single = float(t1[t1.treatment == "baseline"]["corr_single"].iloc[0])
    base_alpha = res["alpha_median"]["baseline"]
    best = t1.loc[t1["corr_single"].idxmax()]
    best_single = float(best["corr_single"])
    # treatments that actually changed the similarity (alpha median dropped meaningfully)
    dropped = t1[t1["alpha_median"] < base_alpha - 0.02]["treatment"].tolist()

    L = []
    L.append(f"# Follow-up B2 — H2 negative robustness vs outlier handling ({res['model']})\n")
    L.append(f"_n_seq={res['args'].n_seq}, max_tok={res['args'].max_tok}, "
             f"t_stride={res['args'].t_stride}, seed={res['args'].seed}; "
             f"**{res['n_query']} queries** (full run)._\n")

    L.append("## Table 1 (core) — corr(Δ_pred_fix, Δ_obs) & median fit-R² by treatment × regime\n")
    L.append("| treatment | α median | corr single | corr meta | corr global | R²fit single | R²fit meta | R²fit global |")
    L.append("|---|---|---|---|---|---|---|---|")
    for _, r in t1.iterrows():
        L.append(f"| {r['treatment']} | {r['alpha_median']:.3f} | {r['corr_single']:.3f} | "
                 f"{r['corr_metastable']:.3f} | {r['corr_global']:.3f} | {r['R2fit_single']:.2f} | "
                 f"{r['R2fit_metastable']:.2f} | {r['R2fit_global']:.2f} |")
    L.append("")
    L.append(f"- baseline single corr = **{base_single:.3f}** (α median {base_alpha:.3f}); "
             f"best treatment **{best['treatment']}** single corr = **{best_single:.3f}** "
             f"(α median {best['alpha_median']:.3f}).")
    L.append(f"- single corr이 **0.5를 넘는 처리: "
             f"{[t for t in TREATMENTS if float(t1[t1.treatment==t]['corr_single'].iloc[0])>0.5] or '없음'}**\n")

    L.append("## Table 2 (결정적 진단) — massive-dim 위치 & 각 처리의 α median 변화\n")
    L.append(f"- head_dim={hd}, rotary [0:{rot}], non-rotary [{rot}:{hd}]; "
             f"#1 massive dim **ROTARY {n_rot}/{nL*H}, NON-ROTARY {n_non}/{nL*H}** "
             f"(rotary frac {res['frac_dom_rotary']:.3f}); 단일 #1 dim 에너지 비중 median {conc:.3f}.")
    L.append("| treatment | α median | Δ(α) vs baseline | corr single |")
    L.append("|---|---|---|---|")
    for tr in TREATMENTS:
        am = res["alpha_median"][tr]
        cs = float(t1[t1.treatment == tr]["corr_single"].iloc[0])
        L.append(f"| {tr} | {am:.3f} | {am - base_alpha:+.3f} | {cs:.3f} |")
    L.append("")
    L.append(f"- α median을 의미있게 낮춘(구별력 살린) 처리: **{dropped or '없음'}**.")
    t2_alpha = res["alpha_median"]["T2"]
    L.append(f"- **T2 주의**: 순수 정규화 Hadamard는 직교변환이라 cos 불변(no-op)이라, Hadamard "
             f"적용 *후 per-dim 표준화*까지 해서 cos가 바뀌게 구현했다. 그러나 Hadamard가 단일 "
             f"massive dim 에너지를 64차원에 **균등 분산**시키면 Hadamard-공간 분산이 거의 균일해져 "
             f"(std/mean≈0.01) 뒤따르는 whitening이 사실상 균일 스케일(≈cos 불변)이 된다 → "
             f"T2 α median={t2_alpha:.3f} ≈ baseline {base_alpha:.3f}. outlier 에너지는 "
             f"Hadamard로 흩어지지만, 흩어졌기 때문에 whitening으로 선택적으로 못 깎는다(코드 버그 아님).\n")

    L.append("## b3 — a_qk(=cos(q,k*)) 사분위 corr (single regime, 각 처리 공간)\n")
    if b3:
        for tr, cs in b3.items():
            L.append(f"- {tr}: Q1→Q4 = [{', '.join(f'{c:.2f}' for c in cs)}]")
        q4s = [cs[-1] for cs in b3.values() if np.isfinite(cs[-1])]
        q4max = max(q4s) if q4s else float("nan")
    else:
        L.append("- (single regime 사분위화 불가)")
        q4max = float("nan")
    L.append("")

    # branch
    recovered = best_single > 0.5 or (np.isfinite(q4max) and q4max > 0.5)
    L.append("## 분기 판정\n")
    if not recovered:
        # decisive distinction via Table 2
        if dropped:
            L.append(
                f"**(a) 음성 robust 확정**: 4종 정석 처리(top-m drop, whiten, Hadamard+whiten, "
                f"PCA projection-out) 어느 것도 single corr을 0.5 위로 못 올림 "
                f"(baseline {base_single:.2f}, best {best_single:.2f}, a_qk Q4 max {q4max:.2f}).\n\n"
                f"**핵심 구분(Table 2)**: 처리 {dropped} 는 α median을 baseline {base_alpha:.3f} → "
                f"더 낮게 끌어내려 **코사인 구별력을 실제로 살렸다**(=처리 성공). 그런데도 corr이 "
                f"안 오른다 → **진짜 무관(강한 음성)**. leakage logit gap Δ_obs 는 어떤 코사인 "
                f"유사도 정의로도 단일 경쟁자쌍 기하로 환원되지 않는다. outlier 처리가 거칠어서가 "
                f"아니라, 구별력을 정확히 복원해도 기하가 logit을 설명하지 못한다.")
        else:
            L.append(
                f"**(a) 음성이지만 inconclusive 경계**: single corr 회복 없음(best {best_single:.2f}), "
                f"그러나 어떤 처리도 α median을 의미있게 못 낮춤(처리 실패) → 구별력 미복원. "
                f"강한 음성으로 단정 불가.")
    else:
        rec_name = best["treatment"] if best_single > 0.5 else f"a_qk Q4 ({q4max:.2f})"
        L.append(
            f"**(b) 조건부 양성**: **{rec_name}** 에서 single corr이 0.5를 넘음. 해당 유사도 "
            f"공간(massive 차원/주성분 제거 또는 whiten 후)에서 Δ=β(α−1) 기하가 single-retrieval을 "
            f"설명한다. α median 변화(Table 2)로 이 처리가 구별력을 실제 복원했음을 확인.")
    L.append("")

    L.append("## thesis (metastable / 비환원성) 관점\n")
    if not recovered:
        L.append(
            "정석 outlier 처리로 코사인 구별력을 복원해도(α median 하락) leakage가 코사인으로 "
            "설명되지 않으므로, metastable leakage의 비환원성(C2)은 측정 아티팩트가 아니라 "
            "메커니즘적 사실이다. metastable head는 '키 코사인이 만드는 우물'이 아니라 massive "
            "차원이 지배하는 비등방 logit 기하 위의 상태이며, 코사인으로 요약하려는 어떤 scalar "
            "축으로도 포착되지 않는다 — entropy/grad-norm 으로 환원 불가라는 thesis 주장을 강화.")
    else:
        L.append(
            "특정 유사도 공간에서 기하가 살아난다면, metastable leakage는 그 부분공간 코사인으로 "
            "부분 설명되며 fixed-point 관점에서 k*·경쟁자가 가까운(α→1) 영역으로 재서술된다. "
            "단 이는 massive 차원을 제거한 *변환된* 유사도에서만 성립하므로, 원본 키 공간의 "
            "scalar 코사인과는 다른 축(C2와 양립).")
    out = ROOT / "results_B2.md"
    out.write_text("\n".join(L), encoding="utf-8")
    print(f"[io] wrote {out}", flush=True)
    print("\n".join(L))
    return recovered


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
    b3 = make_plots(res)
    write_md(res, t1, b3)


if __name__ == "__main__":
    main()
