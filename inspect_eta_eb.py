#!/usr/bin/env python3
"""EB boundary study: efficiency vs SC eta and vs ET in |eta| slices, from eval_predictions.npz.

SC eta per eval object comes from <eval_compact_dir>/eval_eb_sceta.npy (rows of eval_eb.h5).
WP threshold: background fake rate --wp %, from background with ET >= 50.

Outputs (PNG + EPS) in runs/<campaign>_eval/<run>/inspect_eta/:
  eff_vs_eta_ET70-100        gun (all), gun in the region (dR 0.08-0.12 or m_A 25-50), H->AA;
                             objects with 70 <= ET < 100
  eff_vs_et_by_abseta_{gun,signal}   |eta| < 1.2, 1.2-1.3, 1.3-1.479
  frac_edge_vs_et            fraction of objects with |eta| > 1.3 per ET bin (gun, H->AA, bkg)
  eff_vs_et_by_abseta_gun_mA{lo}-{hi}   same as above per true-m_A slice
  eff_vs_eta_by_et_{gun,signal}      efficiency vs SC eta, one curve per ET slice
  eff_vs_eta_by_dr_{gun,signal}      efficiency vs SC eta, one curve per gen-dR slice (ET >= 50)
  eff_vs_eta_by_mass_{gun,signal}    efficiency vs SC eta, one curve per m_A slice / point (ET >= 50)
  eff_vs_abseta_by_{dr,mass}_{gun,signal}_ET70-100   same, 70 <= ET < 100 only, folded |eta| in wide bins
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import eval_gunheavy as E
import make_dr_report as M
from train_resnet_image_classifier import cms_label

ABSETA = [(0.0, 1.2, "|η|<1.2", "tab:blue"), (1.2, 1.3, "1.2≤|η|<1.3", "tab:orange"),
          (1.3, 1.479, "1.3≤|η|<1.479", "tab:red")]
ET_EDGES = np.array([50, 60, 70, 80, 100, 125, 150, 200, 300, 500, 1000, 3000], dtype=float)
MASS_SLICES = [(0.1, 3.0), (3.0, 10.0), (10.0, 25.0), (25.0, 50.0)]


def eff_points(x, sel, passed, edges, min_n=15):
    xs, ys, es = [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = sel & (x >= lo) & (x < hi)
        n = int(m.sum())
        if n >= min_n:
            e = passed[m].mean(); xs.append(0.5 * (lo + hi)); ys.append(e); es.append(np.sqrt(e * (1 - e) / n))
        elif xs and not np.isnan(ys[-1]):   # break the line across bins with too few objects
            xs.append(0.5 * (lo + hi)); ys.append(np.nan); es.append(np.nan)
    return xs, ys, es


def save(out, name):
    for ext in (".png", ".eps"):
        plt.savefig(os.path.join(out, name + ext), bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="dr0p2_mptflat_v1"); ap.add_argument("--run", default="cross_pt50_eb")
    ap.add_argument("--eval-compact-dir", default="compact_dr0p2_eval"); ap.add_argument("--wp", type=float, default=5.0)
    a = ap.parse_args()
    comp = f"{M.BASE}/{a.eval_compact_dir}/eval_eb.h5"
    d = f"{M.BASE}/runs/{a.campaign}_eval/{a.run}"
    out = os.path.join(d, "inspect_eta"); os.makedirs(out, exist_ok=True)
    z = np.load(f"{d}/eval_predictions.npz", allow_pickle=True)
    sid = M._str(z["sample_id"]); s, pt, am = z["score"], z["pt"], z["a_mass"]
    oidx = M.loader_order(comp)
    adr = M.build_adr(comp, "eb", comp.replace(".h5", "_adr.npy"))[oidx]
    eta = np.load(comp.replace(".h5", "_sceta.npy"))[oidx]
    ae = np.abs(eta)
    gun, haa, bkg = sid == "gun", sid == "haa", sid == "background"
    passed = s >= np.quantile(s[bkg & (pt >= 50)], 1.0 - a.wp / 100.0)
    note = f"WP {a.wp:g}% (thr: bkg $E_T$≥50)"

    # 1. eff vs eta at 70 <= ET < 100
    et = (pt >= 70) & (pt < 100)
    region = ((adr >= 0.08) & (adr < 0.12)) | ((am >= 25) & (am < 50))
    edges = np.round(np.arange(-1.5, 1.5001, 0.1), 3)
    plt.figure(figsize=(10, 6.5))
    for sel, lab, col, mk in ((gun & et, "particle gun, all", "tab:blue", "o"),
                              (gun & et & region, "particle gun, ΔR 0.08-0.12 or $m_A$ 25-50", "tab:red", "s"),
                              (haa & et, "signal (H→AA)", "tab:green", "^")):
        xs, ys, es = eff_points(eta, sel, passed, edges, min_n=8)
        plt.errorbar(xs, ys, yerr=es, xerr=0.05, ls="-", marker=mk, ms=4, lw=1.4, color=col, capsize=2,
                     label=f"{lab} (n={int(sel.sum())})")
    for v in (-1.479, 1.479):
        plt.axvline(v, color="gray", ls="--", lw=1)
    plt.ylim(0, 1.05); plt.xlim(-1.55, 1.55)
    plt.xlabel(r"SC $\eta$"); plt.ylabel("efficiency"); plt.grid(True, alpha=0.3)
    plt.legend(title=f"70≤$E_T$<100 GeV, {note}", loc="lower center", fontsize=11)
    cms_label(); save(out, "eff_vs_eta_ET70-100")

    # 2. eff vs ET in |eta| slices
    for who, base, lab in (("gun", gun, "particle gun"), ("signal", haa, "signal (H→AA)")):
        plt.figure(figsize=(9, 6.5))
        for lo, hi, l, col in ABSETA:
            sel = base & (ae >= lo) & (ae < hi)
            xs, ys, es = eff_points(pt, sel, passed, ET_EDGES)
            plt.errorbar(xs, ys, yerr=es, ls="-", marker="o", ms=4, lw=1.5, color=col, capsize=2,
                         label=f"{l} (n={int(sel.sum())})")
        plt.xscale("log"); plt.ylim(0, 1.05); plt.xlabel(r"reco SC $E_T$ [GeV]"); plt.ylabel("efficiency")
        plt.grid(True, alpha=0.3); plt.legend(title=f"{lab}, {note}", loc="lower right", fontsize=11)
        cms_label(); save(out, f"eff_vs_et_by_abseta_{who}")
    for lo_m, hi_m in MASS_SLICES:
        plt.figure(figsize=(9, 6.5))
        for lo, hi, l, col in ABSETA:
            sel = gun & (ae >= lo) & (ae < hi) & (am >= lo_m) & (am < hi_m)
            xs, ys, es = eff_points(pt, sel, passed, ET_EDGES)
            plt.errorbar(xs, ys, yerr=es, ls="-", marker="o", ms=4, lw=1.5, color=col, capsize=2,
                         label=f"{l} (n={int(sel.sum())})")
        plt.xscale("log"); plt.ylim(0, 1.05); plt.xlabel(r"reco SC $E_T$ [GeV]"); plt.ylabel("efficiency")
        plt.grid(True, alpha=0.3)
        plt.legend(title=f"particle gun {lo_m:g}≤$m_A$<{hi_m:g} GeV, {note}", loc="lower right", fontsize=11)
        cms_label(); save(out, f"eff_vs_et_by_abseta_gun_mA{lo_m:g}-{hi_m:g}".replace(".", "p"))

    # 2b. eff vs eta, one curve per ET slice
    et_slices = [(50, 70), (70, 100), (100, 150), (150, 300), (300, 500), (500, np.inf)]
    cols = plt.get_cmap("viridis")(np.linspace(0, 0.92, len(et_slices)))
    for who, base, lab in (("gun", gun, "particle gun"), ("signal", haa, "signal (H→AA)")):
        plt.figure(figsize=(10, 7))
        for (lo, hi), col in zip(et_slices, cols):
            sel = base & (pt >= lo) & (pt < hi)
            xs, ys, es = eff_points(eta, sel, passed, edges, min_n=8)
            l = f"{lo:g}≤$E_T$<{hi:g} GeV" if np.isfinite(hi) else f"$E_T$≥{lo:g} GeV"
            plt.errorbar(xs, ys, yerr=es, xerr=0.05, ls="-", marker="o", ms=3.5, lw=1.4, color=col,
                         capsize=1.5, elinewidth=0.7, label=f"{l} (n={int(sel.sum())})")
        for v in (-1.479, 1.479):
            plt.axvline(v, color="gray", ls="--", lw=1)
        plt.ylim(0, 1.05); plt.xlim(-1.55, 1.55)
        plt.xlabel(r"SC $\eta$"); plt.ylabel("efficiency"); plt.grid(True, alpha=0.3)
        plt.legend(title=f"{lab}, {note}", loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=11)
        cms_label(); save(out, f"eff_vs_eta_by_et_{who}")

    # 2c. eff vs eta, one curve per gen-dR slice and per m_A slice (objects with ET >= 50)
    def eta_plot(name, base, slices, title):
        cols = plt.get_cmap("viridis")(np.linspace(0, 0.92, len(slices)))
        plt.figure(figsize=(10, 7))
        for (l, m), col in zip(slices, cols):
            sel = base & m & (pt >= 50)
            xs, ys, es = eff_points(eta, sel, passed, edges, min_n=8)
            plt.errorbar(xs, ys, yerr=es, xerr=0.05, ls="-", marker="o", ms=3.5, lw=1.4, color=col,
                         capsize=1.5, elinewidth=0.7, label=f"{l} (n={int(sel.sum())})")
        for v in (-1.479, 1.479):
            plt.axvline(v, color="gray", ls="--", lw=1)
        plt.ylim(0, 1.05); plt.xlim(-1.55, 1.55)
        plt.xlabel(r"SC $\eta$"); plt.ylabel("efficiency"); plt.grid(True, alpha=0.3)
        plt.legend(title=f"{title}, $E_T$≥50, {note}", loc="upper center", bbox_to_anchor=(0.5, -0.12),
                   ncol=2, fontsize=11)
        cms_label(); save(out, name)
    dr_sl = [(f"{lo:g}≤ΔR<{hi:g}", (adr >= lo) & (adr < hi)) for lo, hi in M.SLICE_DR]
    nom = M.nominal_point(np.where(haa, am, 1.0))
    m_sl = {"gun": [(f"{lo:g}≤$m_A$<{hi:g} GeV", (am >= lo) & (am < hi)) for lo, hi in M.SLICE_MASS_GUN],
            "signal": [(f"$m_A$={m:g} GeV", nom == m) for m in M.SIG_POINTS]}
    for who, base, lab in (("gun", gun, "particle gun"), ("signal", haa, "signal (H→AA)")):
        eta_plot(f"eff_vs_eta_by_dr_{who}", base, dr_sl, lab)
        eta_plot(f"eff_vs_eta_by_mass_{who}", base, m_sl[who], lab)

    # 2d. same slices, 70 <= ET < 100 only, folded |eta| in wide bins (gun has ~300 objects here)
    ae_edges = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.3, 1.4, 1.479])
    et_w = (pt >= 70) & (pt < 100)
    for who, base, lab in (("gun", gun, "particle gun"), ("signal", haa, "signal (H→AA)")):
        for kind, slices in (("dr", dr_sl), ("mass", m_sl[who])):
            cols = plt.get_cmap("viridis")(np.linspace(0, 0.92, len(slices)))
            plt.figure(figsize=(10, 7))
            for (l, m), col in zip(slices, cols):
                sel = base & m & et_w
                xs, ys, es = eff_points(ae, sel, passed, ae_edges, min_n=5)
                xe = [0.5 * (ae_edges[i + 1] - ae_edges[i]) for i in range(len(ae_edges) - 1)
                      if 0.5 * (ae_edges[i] + ae_edges[i + 1]) in xs]
                plt.errorbar(xs, ys, yerr=es, ls="-", marker="o", ms=4, lw=1.5, color=col, capsize=2,
                             elinewidth=0.8, label=f"{l} (n={int(sel.sum())})")
            plt.axvline(1.479, color="gray", ls="--", lw=1)
            plt.ylim(0, 1.05); plt.xlim(0, 1.5)
            plt.xlabel(r"SC $|\eta|$"); plt.ylabel("efficiency"); plt.grid(True, alpha=0.3)
            plt.legend(title=f"{lab}, 70≤$E_T$<100 GeV, {note}", loc="upper center",
                       bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=11)
            cms_label(); save(out, f"eff_vs_abseta_by_{kind}_{who}_ET70-100")

    # 3. fraction of edge objects vs ET
    plt.figure(figsize=(9, 6.5))
    for base, lab, col in ((gun, "particle gun", "tab:blue"), (haa, "signal (H→AA)", "tab:green"),
                           (bkg, "background", "tab:red")):
        xs, ys = [], []
        for lo, hi in zip(ET_EDGES[:-1], ET_EDGES[1:]):
            m = base & (pt >= lo) & (pt < hi)
            if m.sum() >= 15:
                xs.append(0.5 * (lo + hi)); ys.append((ae[m] > 1.3).mean())
        plt.plot(xs, ys, "o-", color=col, label=lab)
    plt.axhline((1.479 - 1.3) / 1.479, color="gray", ls=":", label="flat in η expectation")
    plt.xscale("log"); plt.ylim(0, 1.0); plt.xlabel(r"reco SC $E_T$ [GeV]"); plt.ylabel(r"fraction with |η|>1.3")
    plt.grid(True, alpha=0.3); plt.legend(loc="upper right"); cms_label(); save(out, "frac_edge_vs_et")

    # summary numbers
    for who, base in (("gun", gun), ("haa", haa)):
        row = []
        for lo, hi, l, _ in ABSETA:
            m = base & (pt >= 50) & (ae >= lo) & (ae < hi)
            row.append(f"{l}: n={int(m.sum())} eff={passed[m].mean():.3f}")
        print(f"[{who} ET>=50] " + " | ".join(row))
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
