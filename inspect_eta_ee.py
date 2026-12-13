#!/usr/bin/env python3
"""EE study: why particle gun and H->AA efficiencies differ, as a function of SC eta.

SC eta per eval object is read from the raw files (SC_eta_EE) and cached as
<eval_compact_dir>/eval_ee_sceta.npy (rows of eval_ee.h5), like eval_eb_sceta.npy for EB.
WP threshold: background fake rate --wp %, from background with ET >= 50. Objects ET >= 50
unless stated. Vertical dotted line: ES front edge |eta| = 1.653.

Outputs (PNG + EPS) in runs/<campaign>_eval/<run>/inspect_eta/:
  abseta_dist                        normalised |eta| distribution: gun, H->AA, background
  eff_vs_abseta                      gun vs H->AA (+ background fake rate)
  eff_vs_eta                         signed eta (both endcaps)
  eff_vs_abseta_by_{dr,et}_{gun,signal}   one curve per gen-dR / ET slice
  eff_vs_abseta_gun_vs_signal_by_dr  one panel per gen-dR slice, gun and H->AA overlaid
  eff_vs_dr_eta_reweighted           eff vs gen dR: gun, gun reweighted to the H->AA |eta|
                                     distribution (per dR slice), H->AA
  eta_summary.json                   numbers behind the reweighted plot
"""
import argparse
import json
import os

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_dr_report as M
from train_resnet_image_classifier import cms_label

ES_EDGE = 1.653
AETA_EDGES = np.round(np.concatenate([[1.479], np.arange(1.55, 2.5001, 0.05)]), 3)
DR_SLICES = [(0.0, 0.01), (0.01, 0.03), (0.03, 0.06), (0.06, 0.1), (0.1, 0.2)]
ET_SLICES = [(50, 100), (100, 200), (200, 400), (400, 1000), (1000, 3000)]
COLS = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]


def build_sceta(compact, cache):
    """Per compact row: SC eta from the raw file. Cached."""
    if os.path.exists(cache):
        return np.load(cache)
    with h5py.File(compact, "r") as f:
        raw = M._str(f["raw_file"][:])
        oraw = f["object_idx"][:].astype(np.int64)
    eta = np.full(len(raw), np.nan, dtype=np.float32)
    files, inv = np.unique(raw, return_inverse=True)
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(files) + 1))
    for k, path in enumerate(files):
        rows = order[bounds[k]:bounds[k + 1]]
        with h5py.File(path, "r") as r:
            eta[rows] = r["SC_eta_EE"][:][oraw[rows]]
        if (k + 1) % 500 == 0:
            print(f"  [sceta ee] {k + 1}/{len(files)} files", flush=True)
    np.save(cache, eta)
    return eta


def eff_points(x, sel, passed, edges, min_n=15):
    xs, ys, es = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = sel & (x >= lo) & (x < hi)
        n = int(m.sum())
        if n >= min_n:
            e = passed[m].mean(); xs.append(0.5 * (lo + hi)); ys.append(e); es.append(np.sqrt(e * (1 - e) / n))
        elif xs and not np.isnan(ys[-1]):
            xs.append(0.5 * (lo + hi)); ys.append(np.nan); es.append(np.nan)
    return xs, ys, es


def save(out, name):
    for ext in (".png", ".eps"):
        plt.savefig(os.path.join(out, name + ext), bbox_inches="tight")
    plt.close()


def deco(ax, title, ylab="efficiency", ylim=(0.0, 1.05)):
    ax.axvline(ES_EDGE, color="gray", ls=":", lw=1.2)
    ax.set_xlim(AETA_EDGES[0], AETA_EDGES[-1]); ax.set_ylim(*ylim)
    ax.set_xlabel("SC |η|"); ax.set_ylabel(ylab); ax.grid(True, alpha=0.3)
    ax.legend(fontsize=10, loc="lower left", title=title, title_fontsize=10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="dr0p2_mptflat_v1"); ap.add_argument("--run", default="cross_pt50_ee_es")
    ap.add_argument("--eval-compact-dir", default="compact_dr0p2_eval"); ap.add_argument("--wp", type=float, default=5.0)
    a = ap.parse_args()
    comp = f"{M.BASE}/{a.eval_compact_dir}/eval_ee.h5"
    d = f"{M.BASE}/runs/{a.campaign}_eval/{a.run}"
    out = os.path.join(d, "inspect_eta"); os.makedirs(out, exist_ok=True)
    z = np.load(f"{d}/eval_predictions.npz", allow_pickle=True)
    sid = M._str(z["sample_id"]); s, pt = z["score"], z["pt"]
    oidx = M.loader_order(comp)
    adr = M.build_adr(comp, "ee", comp.replace(".h5", "_adr.npy"))[oidx]
    eta = build_sceta(comp, comp.replace(".h5", "_sceta.npy"))[oidx]
    ae = np.abs(eta)
    hi = pt >= 50
    gun, haa, bkg = (sid == "gun") & hi, (sid == "haa") & hi, (sid == "background") & hi
    passed = s >= np.quantile(s[bkg], 1.0 - a.wp / 100.0)
    note = f"{a.run}, WP {a.wp:g}% (thr: bkg $E_T$≥50), $E_T$≥50"

    # 1. |eta| distributions
    plt.figure(figsize=(9, 6))
    for sel, lab, col in ((gun, "particle gun", "tab:blue"), (haa, "signal (H→AA)", "tab:green"),
                          (bkg, "background", "tab:gray")):
        plt.hist(ae[sel], bins=AETA_EDGES, density=True, histtype="step", lw=2, color=col, label=lab)
    plt.axvline(ES_EDGE, color="gray", ls=":", lw=1.2)
    plt.xlabel("SC |η|"); plt.ylabel("normalised"); plt.grid(True, alpha=0.3)
    plt.legend(title=f"{a.run}, $E_T$≥50"); cms_label(); save(out, "abseta_dist")

    # 2. eff vs |eta|, gun vs H->AA (+ bkg fake rate)
    fig, ax = plt.subplots(figsize=(9, 6.5))
    for sel, lab, col, mk in ((gun, "particle gun", "tab:blue", "o"), (haa, "signal (H→AA)", "tab:green", "^"),
                              (bkg, "background (fake rate)", "tab:gray", "s")):
        xs, ys, es = eff_points(ae, sel, passed, AETA_EDGES)
        ax.errorbar(xs, ys, yerr=es, marker=mk, ms=5, lw=1.5, color=col, capsize=2, label=lab)
    deco(ax, note); cms_label(ax); save(out, "eff_vs_abseta")

    # 3. signed eta
    edges = np.round(np.concatenate([np.arange(-2.5, -1.5499, 0.05), [-1.479], [1.479], np.arange(1.55, 2.5001, 0.05)]), 3)
    fig, ax = plt.subplots(figsize=(11, 6.5))
    for sel, lab, col, mk in ((gun, "particle gun", "tab:blue", "o"), (haa, "signal (H→AA)", "tab:green", "^")):
        m = np.abs(eta) >= 1.479
        xs, ys, es = eff_points(eta, sel & m, passed, edges)
        xs, ys, es = np.array(xs), np.array(ys, float), np.array(es, float)
        ys[np.abs(xs) < 1.479] = np.nan              # gap between the endcaps
        ax.errorbar(xs, ys, yerr=es, marker=mk, ms=5, lw=1.5, color=col, capsize=2, label=lab)
    for x in (-ES_EDGE, ES_EDGE):
        ax.axvline(x, color="gray", ls=":", lw=1.2)
    ax.set_xlim(-2.55, 2.55); ax.set_ylim(0, 1.05); ax.set_xlabel("SC η"); ax.set_ylabel("efficiency")
    ax.grid(True, alpha=0.3); ax.legend(loc="lower center", title=note, fontsize=10, title_fontsize=10)
    cms_label(ax); save(out, "eff_vs_eta")

    # 4. per dR / ET slice
    for key, var, slices, fmt in (("dr", adr, DR_SLICES, "ΔR {lo:g}-{hi:g}"),
                                  ("et", pt, ET_SLICES, "$E_T$ {lo:g}-{hi:g}")):
        for sname, base, lab in (("gun", gun, "particle gun"), ("signal", haa, "signal (H→AA)")):
            fig, ax = plt.subplots(figsize=(9, 6.5))
            for (lo, h), col in zip(slices, COLS):
                xs, ys, es = eff_points(ae, base & (var >= lo) & (var < h), passed, AETA_EDGES)
                if xs:
                    ax.errorbar(xs, ys, yerr=es, marker="o", ms=4, lw=1.5, color=col, capsize=2,
                                label=fmt.format(lo=lo, hi=h) + f" (n={int((base & (var >= lo) & (var < h)).sum())})")
            deco(ax, f"{lab}; {note}"); cms_label(ax); save(out, f"eff_vs_abseta_by_{key}_{sname}")

    # 5. gun vs H->AA per dR slice (panels)
    fig, axes = plt.subplots(1, len(DR_SLICES), figsize=(5 * len(DR_SLICES), 5.2), sharey=True)
    for ax, (lo, h) in zip(axes, DR_SLICES):
        sl = (adr >= lo) & (adr < h)
        for sel, lab, col, mk in ((gun & sl, "gun", "tab:blue", "o"), (haa & sl, "H→AA", "tab:green", "^")):
            xs, ys, es = eff_points(ae, sel, passed, AETA_EDGES)
            ax.errorbar(xs, ys, yerr=es, marker=mk, ms=4, lw=1.4, color=col, capsize=2, label=f"{lab} (n={int(sel.sum())})")
        deco(ax, f"ΔR {lo:g}-{h:g}")
    axes[0].set_title(note, loc="left", fontsize=9)
    fig.tight_layout(); save(out, "eff_vs_abseta_gun_vs_signal_by_dr")

    # 6. gun reweighted to the H->AA |eta| distribution, per dR slice
    summ = []
    for lo, h in DR_SLICES:
        sl = (adr >= lo) & (adr < h)
        g, sg = gun & sl, haa & sl
        hg, _ = np.histogram(ae[g], AETA_EDGES); hs, _ = np.histogram(ae[sg], AETA_EDGES)
        ib = np.clip(np.digitize(ae, AETA_EDGES) - 1, 0, len(AETA_EDGES) - 2)
        w = np.where(hg[ib] > 0, (hs[ib] / max(hs.sum(), 1)) / np.maximum(hg[ib] / max(hg.sum(), 1), 1e-12), 0.0)
        e_rw = float((w[g] * passed[g]).sum() / max(w[g].sum(), 1e-12))
        summ.append({"dr_lo": lo, "dr_hi": h, "n_gun": int(g.sum()), "n_haa": int(sg.sum()),
                     "eff_gun": float(passed[g].mean()), "eff_gun_eta_rw": e_rw, "eff_haa": float(passed[sg].mean()),
                     "median_abseta_gun": float(np.median(ae[g])), "median_abseta_haa": float(np.median(ae[sg]))})
    with open(os.path.join(out, "eta_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=1)
    xc = [0.5 * (r["dr_lo"] + r["dr_hi"]) for r in summ]
    plt.figure(figsize=(9, 6.5))
    for k, lab, col, mk in (("eff_gun", "particle gun", "tab:blue", "o"),
                            ("eff_gun_eta_rw", "particle gun, reweighted to H→AA |η|", "tab:cyan", "s"),
                            ("eff_haa", "signal (H→AA)", "tab:green", "^")):
        plt.plot(xc, [r[k] for r in summ], marker=mk, ms=7, lw=1.6, color=col, label=lab)
    plt.xlabel("gen ΔR"); plt.ylabel("efficiency"); plt.ylim(0, 1.05); plt.grid(True, alpha=0.3)
    plt.legend(loc="lower right", title=note, fontsize=10, title_fontsize=10); cms_label()
    save(out, "eff_vs_dr_eta_reweighted")
    for r in summ:
        print(f"dR {r['dr_lo']:g}-{r['dr_hi']:g}: gun {r['eff_gun']:.3f} (|eta| med {r['median_abseta_gun']:.2f}) "
              f"-> eta-rw {r['eff_gun_eta_rw']:.3f} | haa {r['eff_haa']:.3f} (|eta| med {r['median_abseta_haa']:.2f})")
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
