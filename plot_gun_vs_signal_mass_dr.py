#!/usr/bin/env python3
"""Particle gun vs H->AA at the same m_A: efficiency vs gen dR, one curve per m_A slice.

Gun objects are taken within +-15% of each H->AA mass point (0.4, 1, 2, 5, 10 GeV) and drawn as
lines vs gen dR (log bins); H->AA objects of that mass point are drawn as triangle markers in the
same colour and the same dR bins. One panel per ET slice. If the gun and H->AA at the same
(ET, m_A, dR) agree, the gun / signal difference is a difference in m_A (and ET) composition.

Threshold: background fake rate --wp % inside each ET slice (per-ET-slice threshold).

Output (PNG + EPS): runs/<campaign>_eval/<run>/inspect_gun_vs_signal/eff_vs_dr_by_mass_bkg<wp>
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_dr_report as M
from train_resnet_image_classifier import cms_label

ET_SLICES = [(50, 100), (100, 200), (200, 400), (400, 1000)]
MASS_POINTS = [(0.4, "tab:blue"), (1.0, "tab:orange"), (2.0, "tab:green"), (5.0, "tab:red"), (10.0, "tab:purple")]
DR_EDGES = np.array([0.001, 0.002, 0.003, 0.005, 0.0075, 0.01, 0.015, 0.02, 0.03, 0.045, 0.06, 0.08, 0.1, 0.15, 0.2])
MIN_N = 20


def eff_points(x, sel, passed):
    xs, ys, es = [], [], []
    for lo, hi in zip(DR_EDGES[:-1], DR_EDGES[1:]):
        m = sel & (x >= lo) & (x < hi)
        n = int(m.sum())
        if n >= MIN_N:
            e = passed[m].mean(); xs.append(np.sqrt(lo * hi)); ys.append(e); es.append(np.sqrt(e * (1 - e) / n))
    return np.array(xs), np.array(ys), np.array(es)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="dr0p2_mptflat_v1"); ap.add_argument("--run", default="cross_pt50_ee_es")
    ap.add_argument("--eval-compact-dir", default="compact_dr0p2_eval"); ap.add_argument("--wp", type=float, default=5.0)
    a = ap.parse_args()
    det = "eb" if "_eb" in a.run else "ee"
    comp = f"{M.BASE}/{a.eval_compact_dir}/eval_{det}.h5"
    d = f"{M.BASE}/runs/{a.campaign}_eval/{a.run}"
    out = os.path.join(d, "inspect_gun_vs_signal"); os.makedirs(out, exist_ok=True)
    z = np.load(f"{d}/eval_predictions.npz", allow_pickle=True)
    sid = M._str(z["sample_id"]); s, pt, am = z["score"], z["pt"], z["a_mass"]
    adr = M.build_adr(comp, det, comp.replace(".h5", "_adr.npy"))[M.loader_order(comp)]
    gun, haa, bkg = sid == "gun", sid == "haa", sid == "background"

    fig, axes = plt.subplots(1, len(ET_SLICES), figsize=(6.2 * len(ET_SLICES), 6.2), sharey=True)
    for ax, (elo, ehi) in zip(axes, ET_SLICES):
        eb = (pt >= elo) & (pt < ehi)
        thr = np.quantile(s[bkg & eb], 1.0 - a.wp / 100.0)
        passed = s >= thr
        for m, col in MASS_POINTS:
            g = gun & eb & (np.abs(am - m) < 0.15 * m)
            h = haa & eb & (np.abs(am - m) < 0.05 * m)
            xs, ys, es = eff_points(adr, g, passed)
            if len(xs):
                ax.errorbar(xs, ys, yerr=es, ls="-", marker="o", ms=4, lw=1.6, color=col, capsize=2,
                            label=f"gun $m_A$={m:g}±15% (n={int(g.sum())})")
            xs, ys, es = eff_points(adr, h, passed)
            if len(xs):
                ax.errorbar(xs, ys, yerr=es, ls="none", marker="^", ms=9, color=col, mec="black", mew=0.8,
                            capsize=2, label=f"H→AA $m_A$={m:g} (n={int(h.sum())})")
        ax.set_xscale("log"); ax.set_xlim(DR_EDGES[0], DR_EDGES[-1]); ax.set_ylim(0, 1.05)
        ax.set_xlabel("gen ΔR"); ax.grid(True, which="both", alpha=0.3)
        ax.set_title(f"{elo:g} ≤ $E_T$ < {ehi:g}  (thr {thr:.3f}, bkg n={int((bkg & eb).sum())})", fontsize=12)
        ax.legend(fontsize=8, loc="lower left", ncol=1)
    axes[0].set_ylabel("efficiency")
    cms_label(axes[0])
    fig.suptitle(f"{a.campaign}/{a.run}: line = particle gun, ▲ = H→AA, same $m_A$ colour; "
                 f"WP {a.wp:g}% per $E_T$ slice", fontsize=13)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    tag = M.WPS[[w for w, _ in M.WPS].index(a.wp)][1] if a.wp in [w for w, _ in M.WPS] else f"{a.wp:g}"
    for ext in (".png", ".eps"):
        fig.savefig(os.path.join(out, f"eff_vs_dr_by_mass_bkg{tag}{ext}"), bbox_inches="tight")
    plt.close(fig)
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
