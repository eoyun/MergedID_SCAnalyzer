#!/usr/bin/env python3
"""Efficiency vs reco SC ET with the H->AA signal split by m_A point.

  eff_vs_pt_sigmass_<thr>_bkg<wp>
      solid + triangles : H->AA, one curve per m_A point (0.4, 1, 2, 5, 10 GeV)
      dashed            : particle gun with m_A within +-15% of the same point (same colour)
      gray              : particle gun, all m_A
      red dashed        : background fake rate
Threshold modes (same as the eval reports):
  thrAll    one threshold from all background            (report/)
  thrET50   one threshold from background ET >= 50        (report_thrET50/)
  thrETbin  threshold per ET bin, fake rate = WP per bin  (report_thrETbin/)

Output (PNG + EPS): runs/<campaign>_eval/<run>/inspect_gun_vs_signal/
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import make_dr_report as M
from train_resnet_image_classifier import cms_label

MASS_POINTS = [(0.4, "tab:blue"), (1.0, "tab:orange"), (2.0, "tab:green"), (5.0, "tab:red"), (10.0, "tab:purple")]
THR_MODES = ("thrAll", "thrET50", "thrETbin")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="dr0p2_mptflat_v1"); ap.add_argument("--run", default="cross_pt50_ee_es")
    a = ap.parse_args()
    d = f"{M.BASE}/runs/{a.campaign}_eval/{a.run}"
    out = os.path.join(d, "inspect_gun_vs_signal"); os.makedirs(out, exist_ok=True)
    z = np.load(f"{d}/eval_predictions.npz", allow_pickle=True)
    sid = M._str(z["sample_id"]); score, pt, am = z["score"], z["pt"], z["a_mass"]
    gun, haa, bkg = sid == "gun", sid == "haa", sid == "background"
    nom = M.nominal_point(np.where(haa, am, 1.0))
    edges = M.PT_EDGES

    for mode in THR_MODES:
        if mode == "thrETbin":
            s, groups = M.etbin_calibrate(score, pt, bkg, edges)
            ref = bkg
            note = "thr per $E_T$ bin"
        else:
            s = score
            ref = bkg & (pt >= 50) if mode == "thrET50" else bkg
            note = "thr: bkg $E_T$≥50" if mode == "thrET50" else "thr: all bkg"
        for wp, wtag in M.WPS:
            passed = s >= np.quantile(s[ref], 1.0 - wp / 100.0) if mode != "thrETbin" else s >= 1.0 - wp / 100.0
            plt.figure(figsize=(10, 8))
            xs, ys, ye, xe = M.eff_curve(pt, gun, passed, edges)
            plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="-", marker="o", ms=3, lw=2.2, color="gray", alpha=0.8,
                         capsize=1.5, elinewidth=0.7, label="particle gun, all $m_A$")
            for m, col in MASS_POINTS:
                xs, ys, ye, xe = M.eff_curve(pt, haa & (nom == m), passed, edges)
                if xs:
                    plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="-", marker="^", ms=6, lw=1.6, color=col,
                                 mec="black", mew=0.5, capsize=1.5, elinewidth=0.7, label=f"H→AA $m_A$={m:g} GeV")
                xs, ys, ye, xe = M.eff_curve(pt, gun & (np.abs(am - m) < 0.15 * m), passed, edges)
                if xs:
                    plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="--", marker="o", ms=3, lw=1.2, color=col,
                                 mfc="white", capsize=1.5, elinewidth=0.7, label=f"gun $m_A$={m:g}±15%")
            xs, ys, ye, xe = M.eff_curve(pt, bkg, passed, edges)
            plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="--", marker="s", ms=3, lw=1.2, color="tab:red",
                         capsize=1.5, elinewidth=0.7, label="background fake rate")
            plt.xscale("log"); plt.ylim(0.0, 1.05)
            plt.xlabel(r"reco SC $E_T$ [GeV]"); plt.ylabel("efficiency / fake rate"); plt.grid(True, alpha=0.3)
            plt.legend(title=f"{a.run}, WP {wp:g}% ({note})", loc="upper center", bbox_to_anchor=(0.5, -0.12),
                       ncol=3, fontsize=10, title_fontsize=11)
            cms_label()
            for ext in (".png", ".eps"):
                plt.savefig(os.path.join(out, f"eff_vs_pt_sigmass_{mode}_bkg{wtag}{ext}"), bbox_inches="tight")
            plt.close()
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
