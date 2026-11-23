#!/usr/bin/env python3
"""Extra evaluation plots for a gun-style campaign (e.g. dr0p2_v1), per trained run.

Inputs per run: runs/<campaign>_eval/<run>/eval_predictions.npz (from eval_gunheavy.py),
plus a per-object gen dR cache for the eval compact (built once from the raw files and
saved next to the eval compact as eval_<det>_adr.npy, NaN for background).

gen dR of an object = A_DR of the A it comes from; the A is found by matching the object's
supercluster (eta, phi) to the event's A particles (closest in Delta R).

H->AA signal objects are kept only if dR < --signal-dr-max (default 0.2) in every plot.
The working-point threshold (background fake rate 2.5 / 5 / 10 %) comes from all background.

Written to runs/<campaign>_eval/<run>/report/ (PNG + EPS):
  mass_pred_vs_true_linear_gun_0to55, _0to10     gun true vs predicted m_A
  eff_vs_pt_bkg{2p5,05,10}                       gun eff, signal eff, bkg fake rate vs SC ET
  eff_vs_dr_bkg{2p5,05,10}                       gun eff, signal eff vs gen dR
  mass_pred_dist_signal_dR<max>                  H->AA predicted-mass distribution per mass point
  eff_vs_{pt,dr}_bkg*_msplit<cut>                (--mass-split) particle gun split at m_A < / >= cut

Usage:
  make_dr_report.py --campaign dr0p2_v1 --eval-compact-dir compact_dr0p2_eval [run ...]
  (default runs: every run in runs/<campaign>_eval/ that has eval_predictions.npz)
"""
import argparse
import glob
import os

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import eval_gunheavy as E
from train_resnet_image_classifier import cms_label
from pipeline.compact_manifest import load_compact_manifest
from build_event_level_weights import PT_BIN_EDGES_WITH_OVERFLOW

BASE = "/eos/user/y/yeo/4l"
WPS = [(2.5, "2p5"), (5.0, "05"), (10.0, "10")]
PT_EDGES = np.asarray(PT_BIN_EDGES_WITH_OVERFLOW, dtype=np.float64)
# 1,2,...,9 x 10^n edges from 1e-4 up to 0.1, then 0.2 (log x axis)
DR_EDGES = np.array(sorted({round(k * 10.0 ** e, 6) for e in (-4, -3, -2) for k in range(1, 10)} | {0.1, 0.2}))
MIN_DENOM = 20
STYLE = {"gun": ("particle gun", "tab:blue", "o", "-"),
         "signal": ("signal (H→AA)", "tab:green", "^", "-"),
         "background": ("background fake rate", "tab:red", "s", "--"),
         # A-mass split (--mass-split): low = m_A < cut, high = m_A >= cut
         "gun_lo": ("particle gun $m_A$<{c:g} GeV", "tab:blue", "o", "-"),
         "gun_hi": ("particle gun $m_A$≥{c:g} GeV", "tab:purple", "D", "-")}


def _str(a):
    return np.array([s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in a])


def loader_order(compact):
    """Compact rows in the order eval_gunheavy scored them (train+val+test manifests)."""
    _, sm, _ = load_compact_manifest(compact)
    return np.concatenate([sm[s]["object_idx"] for s in ("train", "val", "test")]).astype(np.int64)


def build_adr(compact, det, cache):
    """Per compact row: gen dR (A_DR) of the matched A; NaN for background. Cached."""
    if os.path.exists(cache):
        return np.load(cache)
    with h5py.File(compact, "r") as f:
        raw = _str(f["raw_file"][:])
        oraw = f["object_idx"][:].astype(np.int64)   # object index inside the raw file
        ev = f["event_idx"][:].astype(np.int64)
        sid = _str(f["sample_id"][:])
    adr = np.full(len(raw), np.nan, dtype=np.float32)
    need = np.nonzero(sid != "background")[0]
    files, inv = np.unique(raw[need], return_inverse=True)
    eta_k, phi_k = ("SC_eta_EB", "SC_phi_EB") if det == "eb" else ("SC_eta_EE", "SC_phi_EE")
    order = np.argsort(inv, kind="stable")
    bounds = np.searchsorted(inv[order], np.arange(len(files) + 1))
    for k, path in enumerate(files):
        rows = need[order[bounds[k]:bounds[k + 1]]]
        with h5py.File(path, "r") as r:
            se, sp = r[eta_k][:], r[phi_k][:]
            ae, ap, ad = r["A_eta"][:], r["A_phi"][:], r["A_DR"][:]
            aei = r["A_event_idx"][:].astype(np.int64)
        a_ord = np.argsort(aei, kind="stable")
        a_sorted = aei[a_ord]
        for i in rows:
            o, e = oraw[i], ev[i]
            lo, hi = np.searchsorted(a_sorted, e, "left"), np.searchsorted(a_sorted, e, "right")
            cand = a_ord[lo:hi]
            if cand.size == 0:
                continue
            dphi = np.abs(sp[o] - ap[cand])
            dphi = np.where(dphi > np.pi, 2 * np.pi - dphi, dphi)
            adr[i] = ad[cand[np.argmin(np.hypot(se[o] - ae[cand], dphi))]]
        if (k + 1) % 250 == 0:
            print(f"  [adr {det}] {k + 1}/{len(files)} files", flush=True)
    np.save(cache, adr)
    print(f"[adr {det}] saved {cache}", flush=True)
    return adr


def eff_curve(x, sel, passed, edges):
    xs, ys, ye, xe = [], [], [], []
    for i in range(len(edges) - 1):
        lo, hi = edges[i], edges[i + 1]
        m = sel & (x >= lo) & (x < hi)
        n = int(m.sum())
        if n < MIN_DENOM:
            continue
        e = float(passed[m].mean())
        xs.append(lo if np.isinf(hi) else 0.5 * (lo + hi))
        xe.append(0.0 if np.isinf(hi) else 0.5 * (hi - lo))
        ys.append(e)
        ye.append(float(np.sqrt(max(e * (1 - e), 0.0) / n)))
    return xs, ys, ye, xe


def plot_eff(out, fname, x, score, masks, bkg, wp, edges, xlabel, logx, thr_note="", legend_loc="lower right",
             mass_cut=None):
    thr = np.quantile(score[bkg], 1.0 - wp / 100.0)
    passed = score >= thr
    plt.figure(figsize=(9, 6.5))
    for name, mask in masks:
        label, color, mk, ls = STYLE[name]
        label = label.format(c=mass_cut) if mass_cut is not None else label
        xs, ys, ye, xe = eff_curve(x, mask, passed, edges)
        if xs:
            plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls=ls, marker=mk, ms=4, lw=1.6, color=color,
                         capsize=2, elinewidth=0.8, label=label)
    if logx:
        plt.xscale("log")
    plt.ylim(0.0, 1.05)
    plt.xlabel(xlabel); plt.ylabel("efficiency / fake rate")
    plt.grid(True, alpha=0.3)
    plt.legend(title=f"bkg fake-rate WP {wp:g}%{thr_note}", loc=legend_loc)
    cms_label()
    plt.savefig(os.path.join(out, fname + E.PLOT_EXT)); plt.close()


def make(campaign, run, compact_dir, dr_max, thr_min_et=0.0, mass_split=None):
    d = os.path.join(BASE, "runs", f"{campaign}_eval", run)
    det = "eb" if "_eb" in run else "ee"
    compact = os.path.join(BASE, compact_dir, f"eval_{det}.h5")
    z = np.load(os.path.join(d, "eval_predictions.npz"), allow_pickle=True)
    score, pt, a_mass, m_pred = z["score"], z["pt"], z["a_mass"], z["m_pred"]
    sid = _str(z["sample_id"])

    oidx = loader_order(compact)
    with h5py.File(compact, "r") as f:
        c_sid, c_am = _str(f["sample_id"][:]), f["a_mass"][:]
    if not (len(oidx) == len(score) and np.array_equal(c_sid[oidx], sid) and np.allclose(c_am[oidx], a_mass)):
        raise RuntimeError(f"{run}: npz rows do not match the rebuilt compact order")
    adr = build_adr(compact, det, os.path.join(BASE, compact_dir, f"eval_{det}_adr.npy"))[oidx]

    gun, bkg = sid == "gun", sid == "background"
    sig = (sid == "haa") & (adr < dr_max)
    tag = f"dR{dr_max:g}".replace(".", "p")
    # WP threshold from background objects with ET >= thr_min_et (0 = all background)
    thr_bkg = bkg & (pt >= thr_min_et)
    note = f" (thr: bkg $E_T$≥{thr_min_et:g})" if thr_min_et > 0 else ""
    out = os.path.join(d, "report" if thr_min_et <= 0 else f"report_thrET{thr_min_et:g}")
    os.makedirs(out, exist_ok=True)
    for ext in (".png", ".eps"):
        E.PLOT_EXT = ext
        E.plot_mass_linear(out, a_mass[gun], m_pred[gun], run, "mass_pred_vs_true_linear_gun",
                           ranges=[("_0to55", [0.0, 55.0]), ("_0to10", [0.0, 10.0])])
        for wp, wtag in WPS:
            plot_eff(out, f"eff_vs_pt_bkg{wtag}", pt, score,
                     [("gun", gun), ("signal", sig), ("background", bkg)], thr_bkg, wp,
                     PT_EDGES, r"reco SC $E_T$ [GeV]", True, note, "center right")
            plot_eff(out, f"eff_vs_dr_bkg{wtag}", adr, score,
                     [("gun", gun), ("signal", sig)], thr_bkg, wp,
                     DR_EDGES, r"gen $\Delta R$(e, e)", True, note)
        if mass_split:
            # only the particle gun (continuous true m_A) is split; H->AA signal stays one curve
            c = mass_split
            ms = [("gun_lo", gun & (a_mass < c)), ("gun_hi", gun & (a_mass >= c)), ("signal", sig)]
            mtag = f"_msplit{c:g}".replace(".", "p")
            for wp, wtag in WPS:
                plot_eff(out, f"eff_vs_pt_bkg{wtag}{mtag}", pt, score, ms + [("background", bkg)],
                         thr_bkg, wp, PT_EDGES, r"reco SC $E_T$ [GeV]", True, note, "center right", c)
                plot_eff(out, f"eff_vs_dr_bkg{wtag}{mtag}", adr, score, ms, thr_bkg, wp,
                         DR_EDGES, r"gen $\Delta R$(e, e)", True, note, "lower right", c)
        E.plot_9curve(out, pt, score, gun, sig, bkg, run, thr_mask=thr_bkg)
        E.plot_signal_pred_1d(out, a_mass[sig], m_pred[sig], run)
        os.replace(os.path.join(out, "mass_pred_dist_signal" + ext),
                   os.path.join(out, f"mass_pred_dist_signal_{tag}{ext}"))
    n_haa = int((sid == "haa").sum())
    print(f"[ok] {run}: gun={int(gun.sum())} signal dR<{dr_max:g}: {int(sig.sum())}/{n_haa} "
          f"bkg={int(bkg.sum())} | gun dR range [{np.nanmin(adr[gun]):.3f},{np.nanmax(adr[gun]):.3f}] -> {out}",
          flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True, help="e.g. dr0p2_v1")
    ap.add_argument("--eval-compact-dir", required=True, help="e.g. compact_dr0p2_eval (under /eos/.../4l)")
    ap.add_argument("--signal-dr-max", type=float, default=0.2)
    ap.add_argument("--thr-min-et", type=float, default=0.0,
                    help="set the WP threshold from background with ET >= this (e.g. the training cut); 0 = all")
    ap.add_argument("--mass-split", type=float, default=None,
                    help="also draw eff vs pT / dR with the particle gun split at m_A < / >= this (GeV)")
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    runs = a.runs or sorted(os.path.basename(os.path.dirname(p)) for p in
                            glob.glob(os.path.join(BASE, "runs", f"{a.campaign}_eval", "*", "eval_predictions.npz")))
    if not runs:
        print("no evaluated runs found"); return
    for r in runs:
        make(a.campaign, r, a.eval_compact_dir, a.signal_dr_max, a.thr_min_et, a.mass_split)


if __name__ == "__main__":
    main()
