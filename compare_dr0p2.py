#!/usr/bin/env python3
"""Cross-run comparison plots for the dr0p2 campaigns, from each run's eval_predictions.npz.

Written to runs/dr0p2_comparison/ (PNG + EPS):
  multitask_eff_vs_mass_<cfg>_bkg{2p5,05,10}   classifier efficiency vs true m_A (objects ET >= 50,
        WP threshold from background ET >= 50): pT-balanced vs log-m flat vs pT x m/pT flat weights;
        particle gun = line (m_A bins), H->AA = markers at the nominal mass points
  massreg_response_<cfg>   mass-regression-only runs (log, asinh, dc1, dc2, dc3): median predicted
        m_A vs true m_A for gun ET >= 50, gun 50 <= ET < 300, and H->AA (nominal points)
"""
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import eval_gunheavy as E
import make_dr_report as M
from train_resnet_image_classifier import cms_label

R = "/eos/user/y/yeo/4l/runs"
OUT = os.path.join(R, "dr0p2_comparison")
CFGS = ("eb", "ee_es", "ee_noes")
MT = [("dr0p2_v1", "pT-balanced", "tab:gray"), ("dr0p2_mflat_v1", "log $m_A$ flat", "tab:blue"),
      ("dr0p2_mptflat_v1", "pT x $m_A$/pT flat", "tab:red")]
MR = [("massreg_dr0p2_v1", "", "log $m_A$", "tab:gray"), ("massreg_dc_dr0p2_v1", "_asinh", "asinh", "black"),
      ("massreg_dc_dr0p2_v1", "_dc1", "asinh + DC [-1,0]", "tab:blue"),
      ("massreg_dc_dr0p2_v1", "_dc2", "asinh + DC [-2,0]", "tab:green"),
      ("massreg_dc_dr0p2_v1", "_dc3", "asinh + DC [-3,0]", "tab:red")]
RESP_EDGES = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0])


def load(campaign, run):
    z = np.load(os.path.join(R, f"{campaign}_eval", run, "eval_predictions.npz"), allow_pickle=True)
    sid = M._str(z["sample_id"])
    return sid, (z["score"] if "score" in z.files else None), z["pt"], z["a_mass"], z["m_pred"]


def save(fig_or_plt, name):
    for ext in (".png", ".eps"):
        fig_or_plt.savefig(os.path.join(OUT, name + ext))


def multitask(cfg):
    data = {c: load(c, f"cross_pt50_{cfg}") for c, _, _ in MT}
    for wp, wtag in M.WPS:
        plt.figure(figsize=(9, 6.5))
        hg, hs = [], []
        for c, lab, col in MT:
            sid, s, pt, am, _ = data[c]
            hi = pt >= 50
            bkg, gun, haa = (sid == "background"), (sid == "gun") & hi, (sid == "haa") & hi
            passed = s >= np.quantile(s[bkg & hi], 1.0 - wp / 100.0)
            xs, ys, ye, xe = M.eff_curve(am, gun, passed, M.MASS_EDGES)
            hg.append(plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="-", marker="o", ms=4, lw=1.6, color=col,
                                   capsize=2, elinewidth=0.8, label=f"particle gun, {lab}"))
            nom = M.nominal_point(np.where(haa, am, 1.0))
            px = [m for m in M.SIG_POINTS if (haa & (nom == m)).sum() >= M.MIN_DENOM]
            py = [passed[haa & (nom == m)].mean() for m in px]
            hs.append(plt.plot(px, py, ls="none", marker="^", ms=10, color=col, mec="black", mew=0.8,
                               label=f"signal (H→AA), {lab}")[0])
        plt.xlim(0.0, M.MASS_EDGES[-1]); plt.ylim(0.0, 1.05)
        plt.xlabel("true $m_A$ [GeV]"); plt.ylabel("efficiency")
        plt.grid(True, alpha=0.3)
        plt.legend(hg + hs, [h.get_label() for h in hg + hs], ncol=2, fontsize=10, loc="lower right",
                   title=f"{cfg}, bkg fake-rate WP {wp:g}% (thr: bkg $E_T$≥50), $E_T$≥50")
        cms_label()
        save(plt, f"multitask_eff_vs_mass_{cfg}_bkg{wtag}"); plt.close()


def median_curve(am, mp, sel):
    xs, ys = [], []
    for lo, hi in zip(RESP_EDGES[:-1], RESP_EDGES[1:]):
        s = sel & (am >= lo) & (am < hi)
        if s.sum() >= 20:
            xs.append(0.5 * (lo + hi)); ys.append(float(np.median(mp[s])))
    return xs, ys


def massreg(cfg):
    fig, ax = plt.subplots(1, 3, figsize=(20, 6.5))
    for c, suf, lab, col in MR:
        sid, _, pt, am, mp = load(c, f"cross_pt50_{cfg}{suf}")
        gun = sid == "gun"
        for a, sel in ((ax[0], gun & (pt >= 50)), (ax[1], gun & (pt >= 50) & (pt < 300))):
            xs, ys = median_curve(am, mp, sel)
            a.plot(xs, ys, "o-", ms=4, lw=1.6, color=col, label=lab)
        haa = sid == "haa"
        nom = M.nominal_point(np.where(haa, am, 1.0))
        px = [m for m in M.SIG_POINTS if (haa & (nom == m)).sum() >= 20]
        ax[2].plot(px, [np.median(mp[haa & (nom == m)]) for m in px], "^-", ms=9, lw=1.4, color=col, label=lab)
    titles = ("particle gun, $E_T$≥50", "particle gun, 50≤$E_T$<300", "signal (H→AA)")
    for a, t in zip(ax, titles):
        a.plot([0, 12], [0, 12], "r--", lw=1)
        a.set_xlim(0, 12); a.set_ylim(-0.5, 13)
        a.set_xlabel("true $m_A$ [GeV]"); a.set_ylabel("median predicted $m_A$ [GeV]")
        a.grid(True, alpha=0.3); a.legend(loc="upper left", fontsize=11, title=f"{cfg}: {t}")
    cms_label(ax[0])
    fig.tight_layout(); save(fig, f"massreg_response_{cfg}"); plt.close(fig)


def main():
    os.makedirs(OUT, exist_ok=True)
    for cfg in CFGS:
        multitask(cfg)
        massreg(cfg)
        print(f"[ok] {cfg} -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
