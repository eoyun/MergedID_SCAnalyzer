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
  eff_vs_pt_by_{mass,dr}_{gun,signal}_bkg*       eff vs ET in m_A / gen-dR slices
  collapse_dr_by_{mass,et}_bkg*                  (--collapse) gun eff vs dR per m_A / ET slice
  diagnostics/gun_eff_threshold_comparison_bkg*  training-test eff vs eval gun eff (two thresholds)
  eff_vs_mass_allWP, eff_vs_mass_allWP_0to50_gun (gun only, m_A 0-50), eff_vs_mass_bkg*, eff_et_vs_mass_bkg*, et_vs_mass_counts   (--vs-mass)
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

BASE = os.environ.get("EVAL_BASE", "/eos/user/y/yeo/4l")   # EVAL_BASE = local mirror on Condor
WPS = [(2.5, "2p5"), (5.0, "05"), (10.0, "10")]
PT_EDGES = np.asarray(PT_BIN_EDGES_WITH_OVERFLOW, dtype=np.float64)
# 1,2,...,9 x 10^n edges from 1e-4 up to 0.1, then 0.2 (log x axis)
DR_EDGES = np.array(sorted({round(k * 10.0 ** e, 6) for e in (-4, -3, -2) for k in range(1, 10)} | {0.1, 0.2}))
MIN_DENOM = 20
# --vs-mass: true m_A bins (gun, continuous) and ET bins for the 2D maps
MASS_EDGES = np.array([0.0, 0.2, 0.4, 0.8, 1.2, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0])
# full gun mass range (eff_vs_mass_allWP_0to50_gun): fine below 4 GeV, then wider
MASS_EDGES_FULL = np.array([0.0, 0.2, 0.4, 0.8, 1.2, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 12.0, 15.0, 20.0,
                            25.0, 30.0, 35.0, 40.0, 45.0, 50.0])
SIG_POINTS = (0.4, 1.0, 2.0, 5.0, 10.0)
ET2D_EDGES = np.array([20, 30, 50, 70, 100, 150, 200, 300, 500, 1000, 3000], dtype=float)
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


def nominal_point(a_mass):
    """H->AA true m_A (small spread) -> nearest nominal mass point."""
    pts = np.asarray(SIG_POINTS)
    return pts[np.argmin(np.abs(np.log(a_mass[:, None] / pts[None, :])), axis=1)]


def plot_eff_vs_mass(out, fname, score, a_mass, gun, sig, thr, wp, thr_note):
    passed = score >= thr
    plt.figure(figsize=(9, 6.5))
    xs, ys, ye, xe = eff_curve(a_mass, gun, passed, MASS_EDGES)
    lab, col, mk, ls = STYLE["gun"]
    plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls=ls, marker=mk, ms=4, lw=1.6, color=col,
                 capsize=2, elinewidth=0.8, label=lab)
    nom = nominal_point(np.where(sig, a_mass, 1.0))
    px, py, pe = [], [], []
    for m0 in SIG_POINTS:
        sel = sig & (nom == m0)
        n = int(sel.sum())
        if n >= MIN_DENOM:
            e = float(passed[sel].mean())
            px.append(m0); py.append(e); pe.append(np.sqrt(max(e * (1 - e), 0.0) / n))
    lab, col, mk, _ = STYLE["signal"]
    plt.errorbar(px, py, yerr=pe, ls="none", marker=mk, ms=9, color=col, capsize=3,
                 label=lab + " (nominal $m_A$ points)")
    plt.xlim(0.0, MASS_EDGES[-1]); plt.ylim(0.0, 1.05)
    plt.xlabel("true $m_A$ [GeV]"); plt.ylabel("efficiency")
    plt.grid(True, alpha=0.3)
    plt.legend(title=f"bkg fake-rate WP {wp:g}%{thr_note}", loc="lower right")
    cms_label()
    plt.savefig(os.path.join(out, fname + E.PLOT_EXT)); plt.close()


def plot_eff_vs_mass_allwp(out, score, a_mass, gun, sig, thrs, thr_note, edges=MASS_EDGES,
                           draw_signal=True, fname="eff_vs_mass_allWP"):
    """All WPs overlaid: colour = WP; gun = line + circles, H->AA = large triangles
    (draw_signal=False: particle gun only)."""
    nom = nominal_point(np.where(sig, a_mass, 1.0))
    plt.figure(figsize=(9, 6.5))
    for (wp, _), (_, col), thr in zip(WPS, E.WPS, thrs):
        passed = score >= thr
        xs, ys, ye, xe = eff_curve(a_mass, gun, passed, edges)
        plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="-", marker="o", ms=4, lw=1.6, color=col,
                     capsize=2, elinewidth=0.8, label=f"particle gun, WP {wp:g}%")
        if not draw_signal:
            continue
        px, py, pe = [], [], []
        for m0 in SIG_POINTS:
            sel = sig & (nom == m0)
            n = int(sel.sum())
            if n >= MIN_DENOM:
                e = float(passed[sel].mean())
                px.append(m0); py.append(e); pe.append(np.sqrt(max(e * (1 - e), 0.0) / n))
        plt.errorbar(px, py, yerr=pe, ls="none", marker="^", ms=10, color=col, mec="black",
                     mew=0.8, capsize=3, label=f"signal (H→AA), WP {wp:g}%")
    plt.xlim(0.0, edges[-1]); plt.ylim(0.0, 1.05)
    plt.xlabel("true $m_A$ [GeV]"); plt.ylabel("efficiency")
    plt.grid(True, alpha=0.3)
    h, l = plt.gca().get_legend_handles_labels()   # column 1 = gun, column 2 = signal
    if draw_signal:
        plt.legend(h[0::2] + h[1::2], l[0::2] + l[1::2], title=f"bkg fake-rate WP{thr_note}",
                   loc="lower right", ncol=2, fontsize=11)
    else:
        plt.legend(h, l, title=f"bkg fake-rate WP{thr_note}", loc="lower right", fontsize=11)
    cms_label()
    plt.savefig(os.path.join(out, fname + E.PLOT_EXT)); plt.close()


# --collapse: gun eff vs gen dR, one curve per true-m_A bin / per ET slice
COLLAPSE_MASS = [(0.1, 0.4), (0.4, 1.2), (1.2, 3.0), (3.0, 6.0), (6.0, 12.0), (12.0, 25.0), (25.0, 50.0)]
COLLAPSE_ET = [(50, 100), (100, 200), (200, 500), (500, 1000), (1000, np.inf)]


def plot_collapse(out, fname, x, score, base, groups, var, unit, thr, wp, thr_note, xlabel, cmap="viridis"):
    passed = score >= thr
    cols = plt.get_cmap(cmap)(np.linspace(0, 0.9, len(groups)))
    plt.figure(figsize=(9, 6.5))
    for (lo, hi), col in zip(groups, cols):
        sel = base & (var >= lo) & (var < hi)
        xs, ys, ye, xe = eff_curve(x, sel, passed, DR_EDGES)
        if xs:
            lab = f"{lo:g} ≤ {unit} < {hi:g}" if np.isfinite(hi) else f"{unit} ≥ {lo:g}"
            plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="-", marker="o", ms=3.5, lw=1.4, color=col,
                         capsize=1.5, elinewidth=0.7, label=lab)
    plt.xscale("log"); plt.ylim(0.0, 1.05)
    plt.xlabel(xlabel); plt.ylabel("particle gun efficiency")
    plt.grid(True, alpha=0.3)
    plt.legend(title=f"bkg fake-rate WP {wp:g}%{thr_note}", loc="lower left", fontsize=11)
    cms_label()
    plt.savefig(os.path.join(out, fname + E.PLOT_EXT)); plt.close()


def plot_threshold_diagnostics(d, campaign, run, pt, score, gun, bkg):
    """<run>/diagnostics/gun_eff_threshold_comparison_bkg*: training-test signal efficiency
    (runs/<campaign>/<run>/efficiency_vs_pt_test_bkg*_unw.json) vs eval gun efficiency with the
    WP threshold from background ET >= 50 and from all background (ET >= 20)."""
    out = os.path.join(d, "diagnostics")
    os.makedirs(out, exist_ok=True)
    train_dir = os.path.join(BASE, "runs", campaign, run)
    for wp, wtag in WPS:
        plt.figure(figsize=(9, 8))
        jf = os.path.join(train_dir, f"efficiency_vs_pt_test_bkg{wtag}_unw.json")
        if os.path.exists(jf):
            import json
            rows = [r for r in json.load(open(jf)) if r["class_name"] == "signal" and r["denom"] > 0]
            x = [float(r["pt_low"]) if not np.isfinite(float(r["pt_high"])) else 0.5 * (float(r["pt_low"]) + float(r["pt_high"])) for r in rows]
            plt.plot(x, [r["efficiency"] for r in rows], "o-", color="black", lw=2, label="training test: signal eff")
        for sel, ls, mk, col, lab in ((bkg & (pt >= 50), "--", "s", "tab:blue", "bkg ET≥50"),
                                      (bkg, ":", "^", "tab:red", "all bkg ET≥20")):
            thr = np.quantile(score[sel], 1.0 - wp / 100.0)
            xs, ys, _, _ = eff_curve(pt, gun, score >= thr, PT_EDGES)
            plt.plot(xs, ys, ls=ls, marker=mk, color=col, label=f"eval gun eff, thr from {lab} ({thr:.3f})")
        plt.xscale("log"); plt.ylim(0.0, 1.05)
        plt.xlabel(r"reco SC $E_T$ [GeV]"); plt.ylabel("efficiency")
        plt.grid(True, alpha=0.3)
        plt.legend(title=f"bkg fake-rate WP {wp:g}%", loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=1)
        cms_label()
        plt.savefig(os.path.join(out, f"gun_eff_threshold_comparison_bkg{wtag}" + E.PLOT_EXT), bbox_inches="tight")
        plt.close()


# eff vs ET split into true-m_A or gen-dR slices (to locate the dip near ET ~ 100 GeV)
SLICE_MASS_GUN = [(0.1, 1.0), (1.0, 3.0), (3.0, 10.0), (10.0, 25.0), (25.0, 50.0)]
SLICE_DR = [(0.0, 0.002), (0.002, 0.005), (0.005, 0.01), (0.01, 0.03), (0.03, 0.1), (0.1, 0.2)]


def plot_eff_vs_pt_sliced(out, fname, pt, score, base, slices, thr_sel, wp, note, title, bkg, pt_edges):
    """slices: list of (label, mask). base: gun or signal mask; bkg fake rate drawn as reference."""
    passed = score >= np.quantile(score[thr_sel], 1.0 - wp / 100.0)
    cols = plt.get_cmap("viridis")(np.linspace(0, 0.92, len(slices)))
    plt.figure(figsize=(9, 7.5))
    for (lab, m), col in zip(slices, cols):
        xs, ys, ye, xe = eff_curve(pt, base & m, passed, pt_edges)
        if xs:
            plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="-", marker="o", ms=3.5, lw=1.5, color=col,
                         capsize=1.5, elinewidth=0.7, label=lab)
    xs, ys, ye, xe = eff_curve(pt, bkg, passed, pt_edges)
    plt.errorbar(xs, ys, yerr=ye, xerr=xe, ls="--", marker="s", ms=3, lw=1.2, color="tab:red",
                 capsize=1.5, elinewidth=0.7, label="background fake rate")
    plt.xscale("log"); plt.ylim(0.0, 1.05)
    plt.xlabel(r"reco SC $E_T$ [GeV]"); plt.ylabel("efficiency / fake rate")
    plt.grid(True, alpha=0.3)
    plt.legend(title=f"{title}, WP {wp:g}%{note}", loc="upper center", bbox_to_anchor=(0.5, -0.14),
               ncol=2, fontsize=11, title_fontsize=12)
    cms_label()
    plt.savefig(os.path.join(out, fname + E.PLOT_EXT), bbox_inches="tight"); plt.close()


def _grid(pt, ymass, sel, val=None):
    """(ET x mass) bin counts and, if val given, mean(val) per bin (NaN if n < MIN_DENOM)."""
    rng = [ET2D_EDGES, MASS_EDGES]
    n, _, _ = np.histogram2d(pt[sel], ymass[sel], bins=rng)
    if val is None:
        return n
    k, _, _ = np.histogram2d(pt[sel], ymass[sel], bins=rng, weights=val[sel].astype(float))
    with np.errstate(invalid="ignore", divide="ignore"):
        m = k / n
    m[n < MIN_DENOM] = np.nan
    return m


def _panel(ax, z, title, cmap, vmin=None, vmax=None, fmt=None, norm=None):
    X, Y = np.meshgrid(ET2D_EDGES, MASS_EDGES, indexing="ij")
    pc = ax.pcolormesh(X, Y, np.ma.masked_invalid(z), cmap=cmap, vmin=vmin, vmax=vmax, norm=norm,
                       shading="flat")
    ax.set_xscale("log"); ax.set_xlabel(r"reco SC $E_T$ [GeV]"); ax.set_ylabel("true $m_A$ [GeV]")
    ax.text(1.0, 1.01, title, transform=ax.transAxes, ha="right", va="bottom", fontsize=13)
    if fmt:
        for i in range(z.shape[0]):
            for j in range(z.shape[1]):
                if np.isfinite(z[i, j]):
                    ax.text(np.sqrt(ET2D_EDGES[i] * ET2D_EDGES[i + 1]),
                            0.5 * (MASS_EDGES[j] + MASS_EDGES[j + 1]), fmt(z[i, j]),
                            ha="center", va="center", fontsize=8)
    return pc


def plot_2d_counts(out, pt, a_mass, gun, sig):
    from matplotlib.colors import LogNorm
    nom = nominal_point(np.where(sig, a_mass, 1.0))
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    for a, z, t in ((ax[0], _grid(pt, a_mass, gun), "particle gun"),
                    (ax[1], _grid(pt, nom, sig), "signal (H→AA), nominal $m_A$")):
        z = np.where(z > 0, z, np.nan)
        pc = _panel(a, z, t, "viridis", norm=LogNorm(vmin=1, vmax=np.nanmax(z)),
                    fmt=lambda v: f"{v:.0f}")
        fig.colorbar(pc, ax=a, label="objects")
    cms_label(ax[0])
    fig.tight_layout(); fig.savefig(os.path.join(out, "et_vs_mass_counts" + E.PLOT_EXT)); plt.close(fig)


def plot_2d_eff(out, fname, pt, a_mass, score, gun, sig, thr, wp, thr_note):
    passed = score >= thr
    nom = nominal_point(np.where(sig, a_mass, 1.0))
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    for a, z, t in ((ax[0], _grid(pt, a_mass, gun, passed), "particle gun"),
                    (ax[1], _grid(pt, nom, sig, passed), "signal (H→AA), nominal $m_A$")):
        pc = _panel(a, z, f"{t}, WP {wp:g}%{thr_note}", "RdYlGn", 0.0, 1.0, fmt=lambda v: f"{v:.2f}")
        fig.colorbar(pc, ax=a, label="efficiency")
    cms_label(ax[0])
    fig.tight_layout(); fig.savefig(os.path.join(out, fname + E.PLOT_EXT)); plt.close(fig)


def etbin_calibrate(score, pt, bkg, edges, min_bkg=200):
    """Per-ET-bin background percentile of each score: inside every ET bin the background
    becomes uniform in [0, 1], so ONE threshold at (1 - WP) gives a background fake rate of WP
    in every ET bin (= an ET-dependent threshold on the raw score). Consecutive bins are merged
    until each group holds >= min_bkg background objects (the last group joins the previous)."""
    groups, cur = [], [edges[0]]
    for hi in edges[1:]:
        cur.append(hi)
        if (bkg & (pt >= cur[0]) & (pt < hi)).sum() >= min_bkg:
            groups.append((cur[0], hi)); cur = [hi]
    if len(cur) > 1:
        if groups:
            groups[-1] = (groups[-1][0], cur[-1])
        else:
            groups.append((cur[0], cur[-1]))
    cal = np.zeros_like(score, dtype=np.float64)
    for lo, hi in groups:
        m = (pt >= lo) & (pt < hi)
        sb = np.sort(score[bkg & m])
        cal[m] = np.searchsorted(sb, score[m], side="right") / max(len(sb), 1)
    return cal, groups


def make(campaign, run, compact_dir, dr_max, thr_min_et=0.0, mass_split=None, vs_mass=False,
         collapse=False, thr_mode="global"):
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
    if thr_mode == "etbin":   # ET-dependent threshold: background fake rate = WP in every ET bin
        score, groups = etbin_calibrate(score, pt, bkg, PT_EDGES)
        thr_bkg = bkg
        note = " (thr per $E_T$ bin)"
        out = os.path.join(d, "report_thrETbin")
        print(f"[etbin] ET groups: {[(float(a), float(b)) for a, b in groups]}", flush=True)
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
        # eff vs ET in m_A / dR slices (gun and H->AA separately)
        nom_s = nominal_point(np.where(sig, a_mass, 1.0))
        sl_mass = {"gun": [(f"{lo:g}≤$m_A$<{hi:g} GeV", (a_mass >= lo) & (a_mass < hi)) for lo, hi in SLICE_MASS_GUN],
                   "signal": [(f"$m_A$={m:g} GeV", nom_s == m) for m in SIG_POINTS]}
        sl_dr = [(f"{lo:g}≤ΔR<{hi:g}", (adr >= lo) & (adr < hi)) for lo, hi in SLICE_DR]
        for wp, wtag in WPS:
            for who, base, lab in (("gun", gun, "particle gun"), ("signal", sig, "signal (H→AA)")):
                plot_eff_vs_pt_sliced(out, f"eff_vs_pt_by_mass_{who}_bkg{wtag}", pt, score, base, sl_mass[who],
                                      thr_bkg, wp, note, lab, bkg, PT_EDGES)
                plot_eff_vs_pt_sliced(out, f"eff_vs_pt_by_dr_{who}_bkg{wtag}", pt, score, base, sl_dr,
                                      thr_bkg, wp, note, lab, bkg, PT_EDGES)
        if collapse:
            for wp, wtag in WPS:
                thr = np.quantile(score[thr_bkg], 1.0 - wp / 100.0)
                # mass slices restricted to ET >= 50 (trained range); ET slices over all masses
                plot_collapse(out, f"collapse_dr_by_mass_bkg{wtag}", adr, score, gun & (pt >= 50),
                              COLLAPSE_MASS, a_mass, "$m_A$ [GeV]", thr, wp, note,
                              r"gen $\Delta R$(e, e)   (particle gun, $E_T$≥50 GeV)")
                plot_collapse(out, f"collapse_dr_by_et_bkg{wtag}", adr, score, gun,
                              COLLAPSE_ET, pt, "$E_T$ [GeV]", thr, wp, note,
                              r"gen $\Delta R$(e, e)   (particle gun)", cmap="plasma")
        if vs_mass:
            plot_2d_counts(out, pt, a_mass, gun, sig)
            thrs = [np.quantile(score[thr_bkg], 1.0 - wp / 100.0) for wp, _ in WPS]
            plot_eff_vs_mass_allwp(out, score, a_mass, gun, sig, thrs, note)
            plot_eff_vs_mass_allwp(out, score, a_mass, gun, sig, thrs, note, edges=MASS_EDGES_FULL,
                                   draw_signal=False, fname="eff_vs_mass_allWP_0to50_gun")
            for wp, wtag in WPS:
                thr = np.quantile(score[thr_bkg], 1.0 - wp / 100.0)
                plot_eff_vs_mass(out, f"eff_vs_mass_bkg{wtag}", score, a_mass, gun, sig, thr, wp, note)
                plot_2d_eff(out, f"eff_et_vs_mass_bkg{wtag}", pt, a_mass, score, gun, sig, thr, wp, note)
        E.plot_9curve(out, pt, score, gun, sig, bkg, run, thr_mask=thr_bkg)
        if thr_mode == "global":   # diagnostics compare thresholds on the raw score
            plot_threshold_diagnostics(d, campaign, run, pt, score, gun, bkg)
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
    ap.add_argument("--thr-mode", choices=("global", "etbin"), default="global",
                    help="etbin: threshold per ET bin (bkg fake = WP in every ET bin) -> report_thrETbin/")
    ap.add_argument("--thr-min-et", type=float, default=0.0,
                    help="set the WP threshold from background with ET >= this (e.g. the training cut); 0 = all")
    ap.add_argument("--mass-split", type=float, default=None,
                    help="also draw eff vs pT / dR with the particle gun split at m_A < / >= this (GeV)")
    ap.add_argument("--vs-mass", action="store_true",
                    help="also draw eff vs true m_A, and (ET x m_A) count / efficiency maps")
    ap.add_argument("--collapse", action="store_true",
                    help="also draw gun eff vs gen dR per m_A bin and per ET slice (boost collapse test)")
    ap.add_argument("runs", nargs="*")
    a = ap.parse_args()
    runs = a.runs or sorted(os.path.basename(os.path.dirname(p)) for p in
                            glob.glob(os.path.join(BASE, "runs", f"{a.campaign}_eval", "*", "eval_predictions.npz")))
    if not runs:
        print("no evaluated runs found"); return
    for r in runs:
        make(a.campaign, r, a.eval_compact_dir, a.signal_dr_max, a.thr_min_et, a.mass_split, a.vs_mass, a.collapse,
             a.thr_mode)


if __name__ == "__main__":
    main()
