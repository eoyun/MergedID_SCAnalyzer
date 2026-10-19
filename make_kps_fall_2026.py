#!/usr/bin/env python3
"""KPS Fall 2026 figures: 4 plots per gunheavy_v1 run, width:height = 2:1, PNG + EPS.

  mass_pred_vs_true_linear_gun_0to55   gun true vs predicted m_A, range 0-55 GeV
  eff_fake_9curve_20GeV_H2000          9-curve, H->AA signal restricted to H = 2000 GeV
  mass_pred_dist_signal_H2000          H->AA predicted-mass distribution, H = 2000 GeV
  roc_linear_H2000                     ROC (linear FPR), H->AA restricted to H = 2000 GeV
  roc_log_H2000                        ROC (log FPR),    H->AA restricted to H = 2000 GeV

Built from each run's eval_predictions.npz (no GPU). H mass per object comes from the
same row-order rebuild + sample_H_mass lookup as regen_gunheavy_eval_hmass.py.

Usage: make_kps_fall_2026.py [run_name ...]   (default: all runs in gunheavy_v1_eval)
"""
import glob
import os
import sys

import numpy as np

import eval_gunheavy as E
import regen_gunheavy_eval_hmass as H

EVAL = "/eos/user/y/yeo/4l/runs/gunheavy_v1_eval"
OUT = "/eos/user/y/yeo/4l/KPS_fall_2026"
FIGSIZE = (12, 6)       # width : height = 2 : 1
HMASS = 2000.0
LEGEND_FS_ROC = 24      # large legends for the poster
LEGEND_FS_MASS = 20
MASS_HEADROOM = 1.75    # y-range headroom so the 5-entry legend sits above the curves


def make(run):
    d = os.path.join(EVAL, run)
    z = np.load(os.path.join(d, "eval_predictions.npz"), allow_pickle=True)
    score, pt, a_mass, m_pred = z["score"], z["pt"], z["a_mass"], z["m_pred"]
    sid = np.array([s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in z["sample_id"]])

    oidx, raw, c_am, c_sid = H.compact_rows(H._detector(run))
    if not (len(oidx) == len(score) and np.array_equal(c_sid[oidx], sid) and np.allclose(c_am[oidx], a_mass)):
        raise RuntimeError(f"{run}: npz rows do not match the rebuilt compact order")
    gun, haa, bkg = sid == "gun", sid == "haa", sid == "background"
    files = raw[oidx]
    hm = H.h_mass_of_files(sorted(set(files[haa].tolist())))
    h_of_row = np.full(len(score), np.nan)
    h_of_row[haa] = [hm[p] for p in files[haa]]
    haa2k = haa & np.isclose(h_of_row, HMASS)

    out = os.path.join(OUT, run)
    os.makedirs(out, exist_ok=True)
    for ext in (".png", ".eps"):
        E.PLOT_EXT = ext
        E.plot_mass_linear(out, a_mass[gun], m_pred[gun], run, "mass_pred_vs_true_linear_gun",
                           ranges=[("_0to55", [0.0, 55.0])], figsize=FIGSIZE)
        E.plot_9curve(out, pt, score, gun, haa2k, bkg, run, figsize=FIGSIZE, legend_right=True)
        E.plot_signal_pred_1d(out, a_mass[haa2k], m_pred[haa2k], run, figsize=FIGSIZE,
                              legend_fontsize=LEGEND_FS_MASS, headroom=MASS_HEADROOM)
        E.plot_roc(out, score, gun, haa2k, bkg, scales=("log", "linear"), figsize=FIGSIZE,
                   legend_fontsize=LEGEND_FS_ROC)
        for base in ("eff_fake_9curve_20GeV", "mass_pred_dist_signal", "roc_linear", "roc_log"):
            os.replace(os.path.join(out, base + ext), os.path.join(out, f"{base}_H2000{ext}"))
    print(f"[ok] {run}: gun={int(gun.sum())} haa(H2000)={int(haa2k.sum())} bkg={int(bkg.sum())} -> {out}",
          flush=True)


def main():
    runs = sys.argv[1:] or sorted(os.path.basename(p.rstrip("/")) for p in glob.glob(EVAL + "/*/"))
    for r in runs:
        make(r)


if __name__ == "__main__":
    main()
