#!/usr/bin/env python3
"""Check plots for --mass-flat-log (train_multitask_cross_gun.py): original pT-balanced
weights vs the new (pT bin x log m_A)-flattened weights, recomputed with the trainer's own
functions (mass_flat_log_factors + rebalance_manifest_class_weights).

Per detector, written to <out>/ (PNG + EPS):
  weight_logm_<det>   gun weight sum vs true m_A (log bins): original vs flattened
  weight_pt_<det>     weight sum vs reco SC ET: gun original / gun flattened / background
  weight_2d_<det>     gun weight share in (ET, log m_A) cells: original | flattened

Usage: plot_mass_flat_weights.py [--split train] [--out DIR] [--min-count 20] [--bins 9]
"""
import argparse
import os

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

from pipeline.compact_manifest import load_compact_manifest
from train_resnet_image_classifier import rebalance_manifest_class_weights, cms_label
from train_multitask_cross_gun import mass_flat_log_factors, flat_pt_mpt_factors

COMPACT = "/eos/user/y/yeo/4l/compact_dr0p2_pt50/dr0p2_{det}.h5"


NEW_LABEL = {"logm": "flattened (pT x log $m_A$)", "ptmpt": "flattened (pT and $m_A$/pT)"}
SCHEME = "logm"
X_EDGES = np.geomspace(1e-4, 0.3, 11)   # log(m/pT) bins, as train_multitask_cross_gun --mpt-edges default


def weights(det, split, bins, min_count):
    c = COMPACT.format(det=det)
    _, sm, _ = load_compact_manifest(c)
    with h5py.File(c, "r") as f:
        am = f["a_mass"][:].astype(np.float32)
        pe = np.asarray(f.attrs["effective_pt_bin_edges"], dtype=np.float64)
    m = sm[split]
    me = np.geomspace(0.1, 50.0, bins + 1)
    if SCHEME == "logm":
        fac, _, _ = mass_flat_log_factors(m, am, me, pe, min_count)
    else:
        fac, _, _ = flat_pt_mpt_factors(m, am, X_EDGES, pe, min_count)
    m2 = dict(m)
    m2["weight"] = (m["weight"] * fac).astype(np.float32)
    old, _ = rebalance_manifest_class_weights(m)
    new, _ = rebalance_manifest_class_weights(m2)
    a = am[m["object_idx"]]
    return dict(a=a, pt=m["pt"], sig=(m["label"] == 1) & (a > 0), bkg=m["label"] == 0,
                w_old=old["weight"].astype(np.float64), w_new=new["weight"].astype(np.float64),
                me=me, pe=pe)


def neff(w):
    return w.sum() ** 2 / max((w ** 2).sum(), 1e-300)


def plot_logm(out, det, d, split):
    s, me = d["sig"], d["me"]
    jb = np.clip(np.digitize(d["a"][s], me) - 1, 0, len(me) - 2)
    plt.figure(figsize=(9, 6.5))
    for key, lab, col, ls in (("w_old", "original (pT-balanced)", "tab:gray", "--"),
                              ("w_new", NEW_LABEL[SCHEME], "tab:blue", "-")):
        w = d[key][s]
        h = np.bincount(jb, weights=w, minlength=len(me) - 1) / w.sum()
        ne = [neff(w[jb == j]) for j in range(len(me) - 1)]
        plt.stairs(h, me, lw=2.2, color=col, ls=ls,
                   label=f"{lab}; min $n_{{eff}}$/bin = {min(ne):.0f}")
    plt.axhline(1.0 / (len(me) - 1), color="tab:red", lw=1, ls=":", label="perfectly flat")
    plt.xscale("log"); plt.yscale("log"); plt.ylim(1e-3, 1.0)
    plt.xlabel("true $m_A$ [GeV]"); plt.ylabel("gun weight fraction per log-$m_A$ bin")
    plt.grid(True, alpha=0.3, which="both")
    plt.legend(title=f"{det.upper()} {split}, particle gun", loc="lower right")
    cms_label()
    plt.savefig(os.path.join(out, f"weight_logm_{det}{EXT}")); plt.close()


def plot_mpt(out, det, d, split):
    s, xe = d["sig"], X_EDGES
    x = d["a"][s] / np.maximum(d["pt"][s], 1e-6)
    jb = np.clip(np.digitize(x, xe) - 1, 0, len(xe) - 2)
    plt.figure(figsize=(9, 6.5))
    for key, lab, col, ls in (("w_old", "original (pT-balanced)", "tab:gray", "--"),
                              ("w_new", NEW_LABEL[SCHEME], "tab:blue", "-")):
        w = d[key][s]
        h = np.bincount(jb, weights=w, minlength=len(xe) - 1) / w.sum()
        ne = [neff(w[jb == j]) for j in range(len(xe) - 1)]
        plt.stairs(h, xe, lw=2.2, color=col, ls=ls, label=f"{lab}; min $n_{{eff}}$/bin = {min(ne):.0f}")
    plt.axhline(1.0 / (len(xe) - 1), color="tab:red", lw=1, ls=":", label="perfectly flat")
    plt.xscale("log"); plt.yscale("log"); plt.ylim(1e-3, 1.0)
    plt.xlabel(r"true $m_A$ / reco SC $E_T$  (edge bins include overflow)")
    plt.ylabel("gun weight fraction per bin")
    plt.grid(True, alpha=0.3, which="both")
    plt.legend(title=f"{det.upper()} {split}, particle gun", loc="lower right")
    cms_label()
    plt.savefig(os.path.join(out, f"weight_mpt_{det}{EXT}")); plt.close()


def plot_2d_mpt(out, det, d, split):
    s, xe = d["sig"], X_EDGES
    x = np.clip(d["a"][s] / np.maximum(d["pt"][s], 1e-6), xe[0] * 1.0001, xe[-1] * 0.9999)
    pe = d["pe"].copy(); pe[-1] = 3000.0; pe = pe[np.searchsorted(pe, 50.0):]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    zs = []
    for key in ("w_old", "w_new"):
        h, _, _ = np.histogram2d(np.clip(d["pt"][s], None, 2999.0), x, [pe, xe], weights=d[key][s])
        zs.append(h / h.sum())
    vmin = max(min(z[z > 0].min() for z in zs), 1e-6); vmax = max(z.max() for z in zs)
    for a, z, lab in zip(ax, zs, ("original (pT-balanced)", NEW_LABEL[SCHEME])):
        X, Y = np.meshgrid(pe, xe, indexing="ij")
        pc = a.pcolormesh(X, Y, np.ma.masked_less_equal(z, 0), norm=LogNorm(vmin, vmax), cmap="viridis")
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel(r"reco SC $E_T$ [GeV]"); a.set_ylabel(r"$m_A$ / $E_T$")
        a.text(1.0, 1.01, f"{det.upper()} {split} gun, {lab}", transform=a.transAxes,
               ha="right", va="bottom", fontsize=13)
        fig.colorbar(pc, ax=a, label="weight fraction")
    cms_label(ax[0])
    fig.tight_layout(); fig.savefig(os.path.join(out, f"weight_2d_mpt_{det}{EXT}")); plt.close(fig)


def plot_pt(out, det, d, split):
    pe = d["pe"].copy()
    pe[-1] = 3000.0   # overflow bin drawn up to 3 TeV
    pe = pe[pe >= 50]
    plt.figure(figsize=(9, 6.5))
    for sel, key, lab, col, ls, lw, al in (
            (d["sig"], "w_old", "gun, original", "tab:gray", "-", 6.0, 0.45),
            (d["sig"], "w_new", "gun, flattened", "tab:blue", "--", 2.0, 1.0),
            (d["bkg"], "w_new", "background", "tab:red", ":", 2.2, 1.0)):
        h, _ = np.histogram(np.clip(d["pt"][sel], None, 2999.0), pe, weights=d[key][sel])
        plt.stairs(h / h.sum(), pe, lw=lw, color=col, ls=ls, alpha=al, label=lab)
    plt.xscale("log"); plt.ylim(0.0, None)
    plt.xlabel(r"reco SC $E_T$ [GeV]"); plt.ylabel("weight fraction per $E_T$ bin")
    plt.grid(True, alpha=0.3)
    plt.legend(title=f"{det.upper()} {split}", loc="upper right")
    cms_label()
    plt.savefig(os.path.join(out, f"weight_pt_{det}{EXT}")); plt.close()


def plot_2d(out, det, d, split):
    s, me = d["sig"], d["me"]
    pe = d["pe"].copy()
    pe[-1] = 3000.0
    lo = np.searchsorted(pe, 50.0)
    pe = pe[lo:]
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    zs = []
    for key in ("w_old", "w_new"):
        h, _, _ = np.histogram2d(np.clip(d["pt"][s], None, 2999.0), d["a"][s], [pe, me], weights=d[key][s])
        zs.append(h / h.sum())
    vmin = max(min(z[z > 0].min() for z in zs), 1e-6)
    vmax = max(z.max() for z in zs)
    for a, z, lab in zip(ax, zs, ("original (pT-balanced)", NEW_LABEL[SCHEME])):
        X, Y = np.meshgrid(pe, me, indexing="ij")
        pc = a.pcolormesh(X, Y, np.ma.masked_less_equal(z, 0), norm=LogNorm(vmin, vmax), cmap="viridis")
        a.set_xscale("log"); a.set_yscale("log")
        a.set_xlabel(r"reco SC $E_T$ [GeV]"); a.set_ylabel("true $m_A$ [GeV]")
        a.text(1.0, 1.01, f"{det.upper()} {split} gun, {lab}", transform=a.transAxes,
               ha="right", va="bottom", fontsize=13)
        fig.colorbar(pc, ax=a, label="weight fraction")
    cms_label(ax[0])
    fig.tight_layout(); fig.savefig(os.path.join(out, f"weight_2d_{det}{EXT}")); plt.close(fig)


EXT = ".png"


def main():
    global EXT, SCHEME
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=("train", "val", "test"))
    ap.add_argument("--out", default="/eos/user/y/yeo/4l/runs/dr0p2_mflat_v1/weight_check")
    ap.add_argument("--min-count", type=int, default=20)
    ap.add_argument("--bins", type=int, default=9)
    ap.add_argument("--scheme", choices=("logm", "ptmpt"), default="logm",
                    help="logm = --mass-flat-log, ptmpt = --flat-pt-mpt (out default .../dr0p2_mptflat_v1/weight_check)")
    a = ap.parse_args()
    SCHEME = a.scheme
    if a.scheme == "ptmpt" and a.out == ap.get_default("out"):
        a.out = "/eos/user/y/yeo/4l/runs/dr0p2_mptflat_v1/weight_check"
    os.makedirs(a.out, exist_ok=True)
    for det in ("eb", "ee"):
        d = weights(det, a.split, a.bins, a.min_count)
        for EXT in (".png", ".eps"):
            plot_logm(a.out, det, d, a.split)
            plot_pt(a.out, det, d, a.split)
            plot_2d(a.out, det, d, a.split)
            plot_mpt(a.out, det, d, a.split)
            if SCHEME == "ptmpt":
                plot_2d_mpt(a.out, det, d, a.split)
        print(f"[ok] {det} {a.split} -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
