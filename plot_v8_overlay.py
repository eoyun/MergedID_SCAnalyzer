#!/usr/bin/env python3
"""Overlay image vs track (MiniAOD, eb_all) unweighted 20 GeV-evaluation efficiency vs
gen A pT for the v8 campaign (pT >= 50 GeV training cut). One plot per background
fake-rate working point (2.5 / 5 / 10 %): colour = model, solid = signal efficiency,
dashed = background fake rate. Reads efficiency_vs_pt_test_bkg*_unw_20GeV_sample.json.

Usage: plot_v8_overlay.py [--campaign v8] [--det eb] [--cat all] [--out DIR]
"""
import argparse
import json
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_resnet_image_classifier import cms_label   # also applies the shared plot style

RUNS = "/eos/user/y/yeo/4l/runs"
WPS = [("2p5", "2.5%"), ("05", "5%"), ("10", "10%")]
MODELS = [("image", "image (ResNet)", "tab:blue"), ("track", "track (point transformer)", "tab:red")]
MIN_DENOM = 20


def series(rows, cls):
    x, y, xe, ylo, yhi = [], [], [], [], []
    for r in rows:
        if r["class_name"] != cls or r.get("denom", 0) < MIN_DENOM or not np.isfinite(r["efficiency"]):
            continue
        lo = float(r["pt_low"])
        hi = np.inf if r["pt_high"] in ("inf", float("inf")) else float(r["pt_high"])
        e = r["efficiency"]; err = r.get("efficiency_err", np.nan)
        x.append(lo if np.isinf(hi) else 0.5 * (lo + hi))
        xe.append(0.0 if np.isinf(hi) else 0.5 * (hi - lo))
        y.append(e)
        ylo.append(min(err, e) if np.isfinite(err) else 0.0)
        yhi.append(min(err, 1 - e) if np.isfinite(err) else 0.0)
    return x, y, xe, ylo, yhi


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="v8")
    ap.add_argument("--det", default="eb")
    ap.add_argument("--cat", default="all")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(RUNS, a.campaign, f"overlay_image_track_mini_{a.det}_{a.cat}")
    os.makedirs(out, exist_ok=True)
    for tag, label in WPS:
        plt.figure(figsize=(9, 8))
        for model, mlabel, color in MODELS:
            p = os.path.join(RUNS, a.campaign, f"{model}_mini_{a.det}_{a.cat}",
                             f"efficiency_vs_pt_test_bkg{tag}_unw_20GeV_sample.json")
            j = json.load(open(p)); rows = j if isinstance(j, list) else j["rows"]
            for cls, ls, mk, what in (("signal", "-", "o", "signal eff"), ("background", "--", "s", "bkg fake rate")):
                x, y, xe, lo, hi = series(rows, cls)
                if x:
                    plt.errorbar(x, y, yerr=[lo, hi], xerr=xe, ls=ls, marker=mk, ms=4, lw=1.6,
                                 color=color, capsize=2, elinewidth=0.8, label=f"{mlabel}: {what}")
        plt.xscale("log"); plt.ylim(0.0, 1.05)
        plt.xlabel(r"gen A $p_T$ [GeV]"); plt.ylabel("efficiency / fake rate")
        plt.grid(True, alpha=0.3)
        plt.legend(title=f"bkg fake-rate WP {label}", ncol=2, loc="upper center",
                   bbox_to_anchor=(0.5, -0.13), frameon=False)
        cms_label()
        for ext in (".png", ".eps"):
            plt.savefig(os.path.join(out, f"efficiency_vs_genpt_unw_20GeV_bkg{tag}_image_vs_track{ext}"))
        plt.close()
        print(f"[ok] WP {label} -> {out}")


if __name__ == "__main__":
    main()
