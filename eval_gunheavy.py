#!/usr/bin/env python3
"""Evaluate a trained gunheavy_v1 cross-attention model on the 3-class 20 GeV eval compact
(build_category_weights_gun_eval.py -> build_compact_dataset_gun.py). Scores every object,
splits by sample_id (gun / haa / background), and writes 6 plots:

  1. eff_fake_9curve_20GeV.png   : 3 WP (bkg fake 2.5/5/10%, GLOBAL threshold) x
                                   {bkg fake rate, gun efficiency, signal(H->AA) efficiency}
                                   vs reco SC ET  -> 9 curves in one plot.
  2. mass_pred_vs_true_linear_gun.png     : true vs pred m_A, linear, range [0,60], gun
  3. mass_pred_vs_true_linear_signal.png  : true vs pred m_A, linear, range [0,60], H->AA
  4. score_distribution_3class.png : gun / signal / background score overlay (normalized)
  5. roc_log.png     : ROC (FPR log axis)    gun-vs-bkg + signal-vs-bkg
  6. roc_linear.png  : ROC (FPR linear axis) gun-vs-bkg + signal-vs-bkg

Model is NOT retrained. WP threshold is a single global value (fraction of ALL background
passing = WP), matching the 18-way _20GeV_sample convention.
"""
import argparse
import os

import h5py
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader
from sklearn.metrics import roc_curve, auc as sk_auc

import multitask_common as mc
from pipeline.compact_manifest import load_compact_manifest
from train_fusion_cross_attention import CrossAttentionFusion, CombinedDataset, collate_combined
from train_resnet_image_classifier import (
    DetectorObjectDataset, image_in_channels, resolve_num_workers, cms_label)
from track_point_transformer import TrackPointCloudDataset, point_feature_dim, parse_track_types
from build_event_level_weights import PT_BIN_EDGES_WITH_OVERFLOW

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

WPS = [(2.5, "tab:blue"), (5.0, "tab:orange"), (10.0, "tab:green")]
ET_EDGES = np.asarray(PT_BIN_EDGES_WITH_OVERFLOW, dtype=np.float64)
MIN_DENOM = 20
# linear mass pred-vs-true: full range + two zoom-ins (suffix, [lo,hi])
MASS_RANGES = [("", [0.0, 60.0]), ("_0to10", [0.0, 10.0]), ("_0to5", [0.0, 5.0])]
PLOT_EXT = ".png"   # output format for all plots; set to ".eps" for vector (paper)


def build_model(detector, tt, include_es, a, extra_ch=0):
    in_ch = image_in_channels(detector, tt, include_es, include_track=False) + extra_ch
    bb = CrossAttentionFusion(in_channels=in_ch, point_feat_dim=point_feature_dim(tt),
                              backbone=a.backbone, d_model=a.d_model, num_heads=a.num_heads,
                              depth=a.depth, track_depth=a.track_depth, dropout=a.dropout)
    bb.head = nn.Identity()
    return mc.MultiTaskModel(bb, 2 * a.d_model)


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    S, R, O = [], [], []
    for b in loader:
        cls, reg = model(b["image"].to(device), b["points"].to(device), b["mask"].to(device))
        S.append(torch.sigmoid(cls).cpu().numpy())
        R.append(reg.cpu().numpy())
        O.append(b["object_idx"].numpy())
    return np.concatenate(S), np.concatenate(R), np.concatenate(O)


def _eff_vs_et(pt, sel_mask, passed):
    """efficiency (mean of `passed`) of objects in sel_mask, per ET bin, with binomial
    statistical error sqrt(eff*(1-eff)/n) and the bin half-width as x error."""
    x, y, ye, xe = [], [], [], []
    for i in range(len(ET_EDGES) - 1):
        lo, hi = ET_EDGES[i], ET_EDGES[i + 1]
        inb = sel_mask & (pt >= lo) & (pt < hi)
        d = int(inb.sum())
        if d < MIN_DENOM:
            continue
        e = float(passed[inb].mean())
        x.append(lo if np.isinf(hi) else 0.5 * (lo + hi))
        y.append(e)
        ye.append(float(np.sqrt(max(e * (1.0 - e), 0.0) / d)))
        xe.append(0.0 if np.isinf(hi) else 0.5 * (hi - lo))
    return np.asarray(x), np.asarray(y), np.asarray(ye), np.asarray(xe)


def plot_9curve(out, pt, score, gun, haa, bkg, tag, figsize=(9, 8), legend_right=False, thr_mask=None):
    plt.figure(figsize=figsize)
    for wp, color in WPS:
        # global WP threshold from background (or from a background subset, e.g. ET >= cut)
        thr = np.quantile(score[bkg if thr_mask is None else thr_mask], 1.0 - wp / 100.0)
        passed = score >= thr
        for mask, ls, mk, lbl in [(bkg, ":", "s", "bkg fake"),
                                   (gun, "-", "o", "gun eff"),
                                   (haa, "--", "^", "signal eff")]:
            x, y, ye, xe = _eff_vs_et(pt, mask, passed)
            if x.size:
                plt.errorbar(x, y, yerr=ye, xerr=xe, ls=ls, marker=mk, ms=3, lw=1.4,
                             color=color, capsize=2, elinewidth=0.8, label=f"{lbl} {wp:g}%")
    ax = plt.gca()
    plt.xscale("log"); plt.ylim(0.0, 1.05)
    plt.xlabel("reco SC $E_T$ [GeV]"); plt.ylabel("efficiency / fake-rate")
    cms_label(ax)
    plt.grid(True, alpha=0.3)
    if legend_right:   # wide figures: one column outside the axes on the right
        plt.legend(ncol=1, loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
    else:
        plt.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.13), frameon=False)
    plt.tight_layout(); plt.savefig(os.path.join(out, "eff_fake_9curve_20GeV" + PLOT_EXT)); plt.close()


def plot_mass_linear(out, m_true, m_pred, tag, base, ranges=None, figsize=(6, 6)):
    """Linear pred-vs-true at full range [0,60] plus zoom-ins [0,10] and [0,5].
    Files: <base>.png (full), <base>_0to10.png, <base>_0to5.png. No clipping — points
    outside a range are dropped so each zoom is a true zoom (no edge pile-up)."""
    fin = np.isfinite(m_true) & np.isfinite(m_pred) & (m_true > 0)
    m_true, m_pred = m_true[fin], m_pred[fin]
    mae = float(np.abs(m_pred - m_true).mean()) if len(m_true) else float("nan")
    for suf, lims in (ranges or MASS_RANGES):
        insel = (m_true >= lims[0]) & (m_true <= lims[1])
        plt.figure(figsize=figsize)
        plt.hist2d(m_true, m_pred, bins=60, range=[lims, lims], cmin=1)
        plt.plot(lims, lims, "r--", lw=1); plt.xlim(lims); plt.ylim(lims)
        plt.xlabel("true $m_A$ [GeV]"); plt.ylabel("predicted $m_A$ [GeV]")
        plt.colorbar(label="objects")
        mae_r = float(np.abs(m_pred[insel] - m_true[insel]).mean()) if insel.any() else float("nan")
        plt.text(0.05, 0.92, f"n={int(insel.sum())}\nMAE={mae_r:.2f} GeV",
                 transform=plt.gca().transAxes, va="top", fontsize=13,
                 bbox=dict(fc="white", alpha=0.7))
        plt.tight_layout(); cms_label(); plt.savefig(os.path.join(out, f"{base}{suf}" + PLOT_EXT)); plt.close()
    return mae


SIG_DIST_XRANGE = (0.0, 15.0)   # fixed axes for every mass_pred_dist_signal plot
SIG_DIST_YRANGE = (0.0, 1.0)


def plot_signal_pred_1d(out, m_true, m_pred, tag, figsize=(9, 6.5), legend_fontsize=None, headroom=1.0):
    """Signal (H->AA) has DISCRETE true A masses. Instead of a 2D scatter, draw the
    predicted-mass 1D distribution, one normalized histogram per true mass point,
    distinguished by legend. Dotted vertical line marks each true mass."""
    fin = np.isfinite(m_true) & np.isfinite(m_pred) & (m_true > 0)
    m_true, m_pred = m_true[fin], m_pred[fin]
    if not len(m_true):
        return
    # true masses cluster around nominal points (0.4,1,2,5,10,...) but with spread;
    # group by relative gap (split when consecutive sorted values jump by >1.5x).
    ms = np.sort(m_true)
    splits = np.where(ms[1:] > ms[:-1] * 1.5)[0] + 1
    groups = [g for g in np.split(ms, splits) if g.size]
    bins = np.linspace(SIG_DIST_XRANGE[0], SIG_DIST_XRANGE[1], 61)
    colors = plt.cm.viridis(np.linspace(0, 1, max(len(groups), 1)))
    plt.figure(figsize=figsize)
    for g, col in zip(groups, colors):
        lo, high = float(g.min()), float(g.max())
        nominal = float(np.median(g))
        sel = (m_true >= lo) & (m_true <= high)
        if int(sel.sum()) < 5:
            continue
        med = float(np.median(m_pred[sel]))
        plt.hist(m_pred[sel], bins=bins, histtype="step", lw=1.8, density=True, color=col,
                 label=f"true ~{nominal:.2g} GeV (n={int(sel.sum())}, med={med:.2f})")
        plt.axvline(nominal, color=col, ls=":", lw=1.0, alpha=0.6)
    plt.xlabel("predicted $m_A$ [GeV]"); plt.ylabel("a.u.")
    plt.xlim(*SIG_DIST_XRANGE)
    plt.ylim(SIG_DIST_YRANGE[0], SIG_DIST_YRANGE[1] * max(headroom, 1.0))   # headroom: extra legend space
    plt.grid(True, alpha=0.3); plt.legend(loc="upper right", fontsize=legend_fontsize)
    plt.tight_layout(); cms_label(); plt.savefig(os.path.join(out, "mass_pred_dist_signal" + PLOT_EXT)); plt.close()


def plot_score_dist(out, score, gun, haa, bkg):
    plt.figure(figsize=(8, 6))
    bins = np.linspace(0, 1, 51)
    for mask, lbl, col in [(bkg, "background (W/Z)", "tab:red"),
                           (haa, "signal (H→AA)", "tab:green"),
                           (gun, "particle gun (heavy)", "tab:blue")]:
        if mask.sum():
            plt.hist(score[mask], bins=bins, histtype="step", lw=1.8, density=True,
                     color=col, label=f"{lbl} (n={int(mask.sum())})")
    plt.yscale("log")
    plt.xlabel("classification score"); plt.ylabel("a.u.")
    plt.grid(True, alpha=0.3); plt.legend()
    plt.tight_layout(); cms_label(); plt.savefig(os.path.join(out, "score_distribution_3class" + PLOT_EXT)); plt.close()


def plot_roc(out, score, gun, haa, bkg, scales=("log", "linear"), figsize=(6.5, 6), legend_fontsize=None):
    curves = {}
    for name, sig in [("particle gun (heavy)", gun), ("signal (H→AA)", haa)]:
        y = np.concatenate([np.ones(int(sig.sum())), np.zeros(int(bkg.sum()))])
        s = np.concatenate([score[sig], score[bkg]])
        fpr, tpr, _ = roc_curve(y, s)
        curves[name] = (fpr, tpr, sk_auc(fpr, tpr))
    for scale, fname in [(sc, f"roc_{sc}") for sc in scales]:
        plt.figure(figsize=figsize)
        for name, (fpr, tpr, au) in curves.items():
            plt.plot(fpr, tpr, lw=1.8, label=f"{name}  AUC={au:.4f}")
        if scale == "log":
            plt.xscale("log"); plt.xlim(1e-4, 1.0)
        else:
            plt.xlim(0, 1)
        plt.ylim(0, 1.02)
        plt.xlabel("background fake rate (FPR)"); plt.ylabel("signal efficiency (TPR)")
        plt.grid(True, alpha=0.3, which="both"); plt.legend(loc="lower right", fontsize=legend_fontsize)
        plt.tight_layout(); cms_label(); plt.savefig(os.path.join(out, fname + PLOT_EXT)); plt.close()
    return {k: float(v[2]) for k, v in curves.items()}


def plot_history(out, hist, tag):
    """Training history from the run's history.json: loss (train+val), val AUC,
    val mass MAE vs epoch."""
    if not hist:
        return
    ep = [h.get("epoch") for h in hist]
    tl = [h.get("train_loss") for h in hist]
    vl = [h.get("val_loss") for h in hist]
    au = [h.get("val_auc") for h in hist]
    mm = [h.get("val_mass_mae") for h in hist]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    ax[0].plot(ep, tl, "o-", ms=3, label="train")
    ax[0].plot(ep, vl, "s-", ms=3, label="val")
    ax[0].set_ylabel("loss"); ax[0].set_xlabel("epoch"); ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, au, "o-", ms=3, color="tab:green")
    ax[1].set_ylabel("val AUC"); ax[1].set_xlabel("epoch"); ax[1].grid(alpha=0.3)
    ax[2].plot(ep, mm, "o-", ms=3, color="tab:red")
    ax[2].set_ylabel("val mass MAE [GeV]"); ax[2].set_xlabel("epoch"); ax[2].grid(alpha=0.3)
    cms_label(ax[0])
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_history" + PLOT_EXT)); plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--detector", choices=("eb", "ee"), required=True)
    p.add_argument("--compact", required=True, help="3-class eval compact")
    p.add_argument("--run-dir", required=True, help="dir with best_model.pt")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--no-es", action="store_true")
    p.add_argument("--track-types", default="Lost,PF,GSF")
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--track-depth", type=int, default=2)
    p.add_argument("--max-points", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-workers", type=int, default=8)
    return p.parse_args()


def main():
    a = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tt = parse_track_types(a.track_types)
    include_es = not a.no_es
    os.makedirs(a.output_dir, exist_ok=True)

    fe, sm, c2s = load_compact_manifest(a.compact)
    man = {k: np.concatenate([sm[s][k] for s in ("train", "val", "test")]) for k in sm["train"]}
    ck = torch.load(os.path.join(a.run_dir, "best_model.pt"), map_location=device, weights_only=False)
    cargs = ck.get("args") or {}
    energy_norm = cargs.get("energy_norm", "none")   # older checkpoints: none
    if energy_norm != "none":
        from energy_norm import EnergyNormDataset
        img = EnergyNormDataset(a.detector, fe, man, track_types=tt, include_es=include_es,
                                include_track=False, energy_norm=energy_norm,
                                stats=cargs.get("energy_norm_stats"))
        extra_ch = 0
    else:
        img = DetectorObjectDataset(a.detector, fe, man, track_types=tt,
                                    include_es=include_es, include_track=False)
        extra_ch = 0
    print(f"[eval] energy_norm={energy_norm}", flush=True)
    trk = TrackPointCloudDataset(detector=a.detector, file_entries=fe, manifest=man,
                                 max_points=a.max_points, track_types=tt)
    ds = CombinedDataset(img, trk)
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                        num_workers=resolve_num_workers(a.num_workers),
                        pin_memory=(device.type == "cuda"), collate_fn=collate_combined)

    model = build_model(a.detector, tt, include_es, a, extra_ch).to(device)
    model.load_state_dict(ck["model_state_dict"])
    score, reg, oidx = infer(model, loader, device)
    if cargs.get("target", "log") == "asinh":   # domain-continuation trainer: y = asinh(m / m0)
        m_pred = float(cargs.get("asinh_m0", 1.0)) * np.sinh(reg)
    else:                                         # original: y = log m
        m_pred = mc.inv_transform(reg)
    print(f"[eval] regression target={cargs.get('target', 'log')}", flush=True)

    # per-object truth from the compact, indexed by compact row (object_idx)
    with h5py.File(a.compact, "r") as f:
        pt_all = f["pt"][:]; am_all = f["a_mass"][:]
        sid_all = np.array([s.decode() if isinstance(s, bytes) else s for s in f["sample_id"][:]])
    pt = pt_all[oidx]; a_mass = am_all[oidx]; sid = sid_all[oidx]
    gun = sid == "gun"; haa = sid == "haa"; bkg = sid == "background"
    tag = os.path.basename(a.run_dir.rstrip("/"))
    print(f"[eval] {tag}: gun={gun.sum()} haa={haa.sum()} bkg={bkg.sum()}", flush=True)

    # per-object scored arrays for cheap re-draws (any mass range) without re-scoring
    np.savez(os.path.join(a.output_dir, "eval_predictions.npz"),
             score=score, pt=pt, a_mass=a_mass, m_pred=m_pred, sample_id=sid)

    plot_9curve(a.output_dir, pt, score, gun, haa, bkg, tag)
    # gun: continuous -> 2D pred-vs-true (0-60, 0-10, 0-5). signal: discrete -> 1D pred dist per mass.
    mae_gun = plot_mass_linear(a.output_dir, a_mass[gun], m_pred[gun], f"{tag} gun",
                               "mass_pred_vs_true_linear_gun")
    plot_signal_pred_1d(a.output_dir, a_mass[haa], m_pred[haa], f"{tag} signal")
    fin_h = np.isfinite(a_mass[haa]) & np.isfinite(m_pred[haa]) & (a_mass[haa] > 0)
    mae_haa = float(np.abs(m_pred[haa][fin_h] - a_mass[haa][fin_h]).mean()) if fin_h.any() else float("nan")
    plot_score_dist(a.output_dir, score, gun, haa, bkg)
    aucs = plot_roc(a.output_dir, score, gun, haa, bkg)
    import json
    hist_path = os.path.join(a.run_dir, "history.json")
    if os.path.exists(hist_path):
        with open(hist_path) as fh:
            plot_history(a.output_dir, json.load(fh), tag)
    else:
        print(f"[warn] no history.json in {a.run_dir}; skipping training-history plot", flush=True)
    with open(os.path.join(a.output_dir, "eval_summary.json"), "w") as fh:
        json.dump({"tag": tag, "n_gun": int(gun.sum()), "n_haa": int(haa.sum()),
                   "n_bkg": int(bkg.sum()), "mae_gun": mae_gun, "mae_haa": mae_haa,
                   "auc_gun_vs_bkg": aucs.get("particle gun (heavy)"),
                   "auc_haa_vs_bkg": aucs.get("signal (H→AA)")}, fh, indent=2)
    print(f"[done] {tag} -> {a.output_dir}  auc={aucs}", flush=True)


if __name__ == "__main__":
    main()
