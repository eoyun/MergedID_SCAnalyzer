#!/usr/bin/env python3
"""Cross-attention MASS-REGRESSION-ONLY trainer for gun campaigns (e.g. dr0p2_v1).

Same backbone / inputs / compact / resume as train_multitask_cross_gun.py, but:
  - no classification head, no BCE: model = CrossAttentionFusion (head -> Identity) +
    regression head (same MLP as multitask_common.make_heads), output = log m_A
  - only gun objects are used (label 1 and a_mass > 0 in the compact); background rows
    of the compact are dropped from train/val/test
  - loss = pT-balanced weighted MAE on log m_A:  sum(w |log m_pred - log m_true|) / sum(w)
    with w = the compact's per-object weight (pT-bin balanced), renormalised to sum 1 per split
  - model selection / LR scheduler on the validation loss (lower is better)

Outputs in --output-dir (PNG + EPS, CMS Private Work label, no titles):
  best_model.pt, last.pt, history.json, test_metrics.json, {val,test}_predictions.csv
  mass_pred_vs_true_linear_test_0to55, _0to10    true vs predicted m_A (test)
  mass_residual_vs_mass_test                     bias / resolution of (pred-true)/true vs true m_A
  training_history                               loss (train/val) and val MAE vs epoch

Options (defaults reproduce the plain log-m_A trainer):
  --target asinh [--asinh-m0 1.0]   regress y = asinh(m / m0) (linear near 0, log-like at high m,
                                    allows negative masses) instead of log m
  --dc-min-mass -2                  DOMAIN CONTINUATION (CMS EGM-20-001): add background single
                                    electrons to TRAINING with random negative mass labels, uniform
                                    in [dc_min, 0], weighted per pT bin to the gun's mass density near
                                    0 (0.1-2 GeV), so the regressor has no edge at m = 0. Needs
                                    --target asinh. --dc-count-factor sets how many electrons
                                    (x the equal-density count). Validation/selection = gun only.
  with --target asinh also: mass_response_lowmass_test (median / 16-84% of predicted vs true m_A,
  gun) and the predicted-mass distribution of test background single electrons.
"""
import argparse
import csv
import json
import os
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import multitask_common as mc
import eval_gunheavy as E
from train_fusion_cross_attention import CrossAttentionFusion, CombinedDataset, collate_combined
from train_resnet_image_classifier import (
    DetectorObjectDataset, image_in_channels, set_seed, resolve_num_workers,
    DEFAULT_PREFETCH_FACTOR, cms_label,
)
from track_point_transformer import TrackPointCloudDataset, point_feature_dim, parse_track_types
from pipeline.compact_manifest import load_compact_manifest

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

MASS_RANGES = [("_0to55", [0.0, 55.0]), ("_0to10", [0.0, 10.0])]
# true-mass bins for the residual plot / per-bin metrics (gun m_A spans 0.1-50 GeV)
MASS_BIN_EDGES = np.array([0.1, 0.2, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0])


TARGET = {"kind": "log", "m0": 1.0}   # set in main()


def to_target(m):
    m = np.asarray(m, dtype=np.float64)
    if TARGET["kind"] == "asinh":
        return np.arcsinh(m / TARGET["m0"]).astype(np.float32)
    return np.log(m).astype(np.float32)


def from_target(y):
    y = np.asarray(y, dtype=np.float64)
    if TARGET["kind"] == "asinh":
        return TARGET["m0"] * np.sinh(y)
    return np.exp(y)


class MassRegModel(nn.Module):
    """Backbone (head = Identity -> pooled feature) + regression head -> log m_A [B]."""
    def __init__(self, backbone, feat_dim, dropout=0.1):
        super().__init__()
        self.backbone = backbone
        _, self.reg_head = mc.make_heads(feat_dim, dropout)

    def forward(self, *inputs):
        return self.reg_head(self.backbone(*inputs)).squeeze(1)


def gun_only(manifest, a_mass_all, max_objects=None, seed=0):
    """Keep signal (gun) rows with a_mass > 0; renormalise weights to sum 1."""
    keep = (manifest["label"] == 1) & (a_mass_all[manifest["object_idx"]] > 0)
    idx = np.nonzero(keep)[0]
    if max_objects is not None and len(idx) > max_objects:   # debug / smoke test only
        idx = np.sort(np.random.default_rng(seed).choice(idx, max_objects, replace=False))
    out = {k: v[idx] for k, v in manifest.items()}
    w = out["weight"].astype(np.float64)
    if w.sum() <= 0:
        raise RuntimeError("gun objects have non-positive total weight")
    out["weight"] = (w / w.sum()).astype(np.float32)
    return out


def add_domain_continuation(man_full, man_gun, a_mass_all, m_label_all, dc_min, count_factor,
                            pt_edges, seed=0):
    """Append background (label 0) rows of `man_full` to the gun manifest with negative mass
    labels ~ U[dc_min, 0] (written into m_label_all). Weight per pT bin = gun weight density
    per GeV at 0.1-2 GeV in that bin x |dc_min|, shared equally by the chosen electrons."""
    rng = np.random.default_rng(seed + 7)
    npt = len(pt_edges) - 1
    gb = np.clip(np.digitize(man_gun["pt"], pt_edges) - 1, 0, npt - 1)
    near0 = a_mass_all[man_gun["object_idx"]] < 2.0
    dens = np.bincount(gb[near0], weights=man_gun["weight"][near0].astype(np.float64), minlength=npt) / 1.9
    bkg = np.nonzero(man_full["label"] == 0)[0]
    bb = np.clip(np.digitize(man_full["pt"][bkg], pt_edges) - 1, 0, npt - 1)
    bkg, bb = bkg[dens[bb] > 0], bb[dens[bb] > 0]
    n_target = int(round(count_factor * len(man_gun["label"]) * abs(dc_min) / 49.9))
    # stratified by pT bin: quota proportional to the gun near-0 density, >= 50 per bin
    quota = np.maximum(np.round(n_target * dens / dens.sum()), 50 * (dens > 0)).astype(int)
    pick = []
    for i in np.nonzero(dens > 0)[0]:
        cand = np.nonzero(bb == i)[0]
        if len(cand) >= 20:             # too few electrons -> no continuation in this pT bin
            pick.append(rng.choice(cand, size=min(quota[i], len(cand)), replace=False))
    pick = np.sort(np.concatenate(pick))
    rows, rb = bkg[pick], bb[pick]
    n_in = np.bincount(rb, minlength=npt)
    w = (dens[rb] * abs(dc_min) / n_in[rb]).astype(np.float32)
    lab = rng.uniform(dc_min, 0.0, size=len(rows)).astype(np.float32)
    m_label_all[man_full["object_idx"][rows]] = lab
    dc = {k: v[rows] for k, v in man_full.items()}
    dc["weight"] = w
    covered = dens[n_in > 0].sum() / max(dens.sum(), 1e-300)
    out = {k: np.concatenate([man_gun[k], dc[k]]) for k in man_gun}
    print(f"[dc] {len(rows)} electrons, labels U[{dc_min:g},0]; dc/gun weight = {w.sum():.4f}; "
          f"gun near-0 density covered by electron pT bins: {covered:.3f}", flush=True)
    return out


def weighted_mae(pred, target, weight):
    return (weight * (pred - target).abs()).sum() / weight.sum().clamp_min(1e-12)


def run_epoch(model, loader, device, m_label_all, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    num = den = 0.0
    P, T, W, PT = [], [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        points = batch["points"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        weight = batch["weight"].to(device, non_blocking=True).float()
        am = m_label_all[batch["object_idx"].numpy()].astype(np.float32)  # gun > 0, dc < 0
        target = torch.from_numpy(to_target(am)).to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_train):
            reg = model(image, points, mask)
            loss = weighted_mae(reg, target, weight)
            if is_train:
                loss.backward()
                optimizer.step()
        wsum = float(weight.sum().detach().cpu())
        num += float(loss.detach().cpu()) * wsum      # accumulate the epoch-level weighted mean
        den += wsum
        P.append(from_target(reg.detach().cpu().numpy()))
        T.append(am)
        W.append(batch["weight"].numpy())
        PT.append(batch["pt"].numpy())
    return {"loss": num / max(den, 1e-12), "m_pred": np.concatenate(P), "m_true": np.concatenate(T),
            "weight": np.concatenate(W), "pt": np.concatenate(PT)}


@torch.no_grad()
def predict(model, loader, device):
    model.eval()
    P, PT = [], []
    for batch in loader:
        reg = model(batch["image"].to(device, non_blocking=True),
                    batch["points"].to(device, non_blocking=True),
                    batch["mask"].to(device, non_blocking=True))
        P.append(from_target(reg.cpu().numpy())); PT.append(batch["pt"].numpy())
    return np.concatenate(P), np.concatenate(PT)


RESP_EDGES = np.array([0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0])


def response_rows(m_true, m_pred):
    rows = []
    for lo, hi in zip(RESP_EDGES[:-1], RESP_EDGES[1:]):
        s = (m_true >= lo) & (m_true < hi)
        if s.sum() < 20:
            continue
        q = np.quantile(m_pred[s], [0.16, 0.5, 0.84])
        rows.append({"lo": float(lo), "hi": float(hi), "n": int(s.sum()), "q16": float(q[0]),
                     "median": float(q[1]), "q84": float(q[2]), "frac_neg": float((m_pred[s] < 0).mean())})
    return rows


def plot_response(out, rows, m_true, m_pred, bkg_pred, dc_min):
    fig, ax = plt.subplots(1, 2, figsize=(16, 6.5))
    x = [0.5 * (r["lo"] + r["hi"]) for r in rows]
    a = ax[0]
    a.fill_between(x, [r["q16"] for r in rows], [r["q84"] for r in rows], color="tab:blue", alpha=0.25,
                   label="particle gun 16-84%")
    a.plot(x, [r["median"] for r in rows], "o-", color="tab:blue", label="particle gun median")
    a.plot([dc_min if dc_min < 0 else 0.0, 12], [dc_min if dc_min < 0 else 0.0, 12], "r--", lw=1, label="pred = true")
    a.axhline(0, color="gray", lw=0.8)
    if dc_min < 0:
        a.axvspan(dc_min, 0, color="gray", alpha=0.15, label="domain continuation (training)")
    a.set_xlim(min(dc_min, 0.0), 12); a.set_ylim(min(dc_min, 0.0) - 1, 13)
    a.set_xlabel("true $m_A$ [GeV]"); a.set_ylabel("predicted $m_A$ [GeV]")
    a.grid(True, alpha=0.3); a.legend(loc="upper left")
    a = ax[1]
    lo = min(dc_min, 0.0) - 2
    bins = np.linspace(lo, 15, 69)
    for sel, lab, col in ((m_true < 1.0, "particle gun, true $m_A$ < 1 GeV", "tab:blue"),
                          ((m_true >= 1.0) & (m_true < 3.0), "particle gun, 1-3 GeV", "tab:green")):
        a.hist(np.clip(m_pred[sel], lo, 15), bins=bins, density=True, histtype="step", lw=2, color=col,
               label=f"{lab} (pred<0: {(m_pred[sel] < 0).mean():.2f})")
    if len(bkg_pred):
        a.hist(np.clip(bkg_pred, lo, 15), bins=bins, density=True, histtype="step", lw=2, color="tab:red",
               label=f"background single e (pred<0: {(bkg_pred < 0).mean():.2f})")
    a.axvline(0, color="gray", lw=0.8)
    a.set_xlabel("predicted $m_A$ [GeV]"); a.set_ylabel("a.u."); a.grid(True, alpha=0.3)
    a.legend(loc="upper right", fontsize=11)
    cms_label(ax[0])
    fig.tight_layout(); fig.savefig(os.path.join(out, "mass_response_lowmass_test" + E.PLOT_EXT)); plt.close(fig)


def binned_residuals(m_true, m_pred, edges=MASS_BIN_EDGES):
    rel = (m_pred - m_true) / m_true
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        s = (m_true >= lo) & (m_true < hi)
        n = int(s.sum())
        if n == 0:
            continue
        rows.append({"lo": float(lo), "hi": float(hi), "n": n,
                     "bias": float(rel[s].mean()), "resolution": float(rel[s].std()),
                     "mae": float(np.abs(m_pred[s] - m_true[s]).mean())})
    return rows


def plot_residual(out, rows):
    x = [np.sqrt(r["lo"] * r["hi"]) for r in rows]
    xl = [xi - r["lo"] for xi, r in zip(x, rows)]
    xh = [r["hi"] - xi for xi, r in zip(x, rows)]
    plt.figure(figsize=(9, 6.5))
    plt.errorbar(x, [r["resolution"] for r in rows], xerr=[xl, xh], fmt="o-", ms=5, lw=1.6,
                 capsize=2, label="resolution  std[(pred-true)/true]")
    plt.errorbar(x, [r["bias"] for r in rows], xerr=[xl, xh], fmt="s--", ms=5, lw=1.6,
                 capsize=2, label="bias  mean[(pred-true)/true]")
    plt.axhline(0, color="gray", lw=0.8)
    plt.xscale("log"); plt.xlabel("true $m_A$ [GeV]"); plt.ylabel("relative residual")
    plt.grid(True, alpha=0.3); plt.legend(loc="upper right")
    cms_label()
    plt.savefig(os.path.join(out, "mass_residual_vs_mass_test" + E.PLOT_EXT)); plt.close()


def plot_history(out, hist):
    if not hist:
        return
    ep = [h["epoch"] for h in hist]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    ax[0].plot(ep, [h["train_loss"] for h in hist], "o-", ms=3, label="train")
    ax[0].plot(ep, [h["val_loss"] for h in hist], "s-", ms=3, label="val")
    ax[0].set_ylabel(r"weighted MAE on $\log m_A$"); ax[0].set_xlabel("epoch")
    ax[0].legend(); ax[0].grid(alpha=0.3)
    ax[1].plot(ep, [h["val_mass_mae"] for h in hist], "o-", ms=3, color="tab:red")
    ax[1].set_ylabel("val mass MAE [GeV]"); ax[1].set_xlabel("epoch"); ax[1].grid(alpha=0.3)
    cms_label(ax[0])
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_history" + E.PLOT_EXT)); plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--detector", choices=("eb", "ee"), required=True)
    p.add_argument("--compact", required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--track-types", default="Lost,PF,GSF")
    p.add_argument("--no-es", action="store_true")
    p.add_argument("--backbone", default="resnet18")
    p.add_argument("--d-model", type=int, default=256)
    p.add_argument("--num-heads", type=int, default=4)
    p.add_argument("--depth", type=int, default=2)
    p.add_argument("--track-depth", type=int, default=2)
    p.add_argument("--max-points", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--num-workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max-objects", type=int, default=None, help="debug: cap objects per split")
    p.add_argument("--target", choices=("log", "asinh"), default="log")
    p.add_argument("--asinh-m0", type=float, default=1.0, help="GeV, for --target asinh")
    p.add_argument("--dc-min-mass", type=float, default=0.0,
                   help="domain continuation lower mass (< 0 enables, e.g. -2); needs --target asinh")
    p.add_argument("--dc-count-factor", type=float, default=2.0,
                   help="number of DC electrons = factor x (gun count x |dc_min| / 49.9)")
    p.add_argument("--test-bkg-cap", type=int, default=100000,
                   help="test background electrons scored for the predicted-mass plot (asinh only)")
    p.add_argument("--resume-eos-dir", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    set_seed(args.seed)
    detector = args.detector
    track_types = parse_track_types(args.track_types)
    include_es = not args.no_es
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    nworkers = resolve_num_workers(args.num_workers)

    TARGET["kind"], TARGET["m0"] = args.target, args.asinh_m0
    if args.dc_min_mass < 0 and args.target != "asinh":
        raise SystemExit("--dc-min-mass needs --target asinh (negative masses)")
    file_entries, split_manifests, _ = load_compact_manifest(args.compact)
    with h5py.File(args.compact, "r") as cf:
        a_mass_all = cf["a_mass"][:].astype(np.float32)
        pt_edges_c = np.asarray(cf.attrs["effective_pt_bin_edges"], dtype=np.float64)
    m_label_all = a_mass_all.copy()            # regression label per compact row (dc rows < 0)
    full = {s: dict(split_manifests[s]) for s in ("train", "val", "test")}
    for s in ("train", "val", "test"):
        split_manifests[s] = gun_only(split_manifests[s], a_mass_all, args.max_objects, args.seed)
        print(f"[{s}] gun objects: {len(split_manifests[s]['label'])}", flush=True)
    if args.dc_min_mass < 0:
        split_manifests["train"] = add_domain_continuation(
            full["train"], split_manifests["train"], a_mass_all, m_label_all, args.dc_min_mass,
            args.dc_count_factor, pt_edges_c, args.seed)
    test_bkg = None
    if args.target == "asinh" and args.test_bkg_cap > 0:
        ft = full["test"]
        idx = np.nonzero(ft["label"] == 0)[0]
        if len(idx) > args.test_bkg_cap:
            idx = np.sort(np.random.default_rng(args.seed + 11).choice(idx, args.test_bkg_cap, replace=False))
        test_bkg = {k: v[idx] for k, v in ft.items()}
        test_bkg["weight"] = np.ones(len(idx), dtype=np.float32)

    def ds(split):
        man = split if isinstance(split, dict) else split_manifests[split]
        img = DetectorObjectDataset(detector, file_entries, man,
                                    track_types=track_types, include_es=include_es,
                                    include_track=False)
        trk = TrackPointCloudDataset(detector=detector, file_entries=file_entries,
                                     manifest=man,
                                     max_points=args.max_points, track_types=track_types)
        return CombinedDataset(img, trk)
    kw = dict(batch_size=args.batch_size, num_workers=nworkers,
              pin_memory=(device.type == "cuda"), collate_fn=collate_combined)
    if nworkers > 0:
        kw["persistent_workers"] = True
        kw["prefetch_factor"] = DEFAULT_PREFETCH_FACTOR
    train_loader = DataLoader(ds("train"), shuffle=True, **kw)
    val_loader = DataLoader(ds("val"), shuffle=False, **kw)
    test_loader = DataLoader(ds("test"), shuffle=False, **kw)

    in_ch = image_in_channels(detector, track_types, include_es, include_track=False)
    backbone = CrossAttentionFusion(
        in_channels=in_ch, point_feat_dim=point_feature_dim(track_types),
        backbone=args.backbone, d_model=args.d_model, num_heads=args.num_heads,
        depth=args.depth, track_depth=args.track_depth, dropout=args.dropout)
    backbone.head = nn.Identity()
    model = MassRegModel(backbone, 2 * args.d_model, args.dropout).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)

    best = np.inf
    best_path = output_dir / "best_model.pt"
    last_path = output_dir / "last.pt"
    hist = []
    start_epoch = 1
    if args.resume_eos_dir:
        from pipeline import resume as _r
        _r.stage_in(args.resume_eos_dir, output_dir, ["best_model.pt", "last.pt"])
        if last_path.exists():
            rck = torch.load(last_path, map_location=device)
            model.load_state_dict(rck["model_state_dict"])
            if "optimizer_state_dict" in rck:
                opt.load_state_dict(rck["optimizer_state_dict"])
            if rck.get("scheduler_state_dict") is not None:
                sched.load_state_dict(rck["scheduler_state_dict"])
            start_epoch = int(rck.get("epoch", 0)) + 1
            best = float(rck.get("best_metric", best))
            hist = rck.get("history", hist)
            print(f"[resume] from epoch {rck.get('epoch')} -> start {start_epoch}", flush=True)

    for epoch in range(start_epoch, args.epochs + 1):
        tr = run_epoch(model, train_loader, device, m_label_all, opt)
        va = run_epoch(model, val_loader, device, m_label_all, None)
        vm = mc.regression_metrics(va["m_true"], va["m_pred"])
        sched.step(va["loss"])
        hist.append({"epoch": epoch, "train_loss": tr["loss"], "val_loss": va["loss"],
                     "val_mass_mae": vm["mae"], "val_mass_mre": vm["mre"],
                     "lr": opt.param_groups[0]["lr"]})
        print(f"[epoch {epoch}] train_loss={tr['loss']:.4f} val_loss={va['loss']:.4f} "
              f"val_mass_mae={vm['mae']:.3f} GeV", flush=True)
        ck = {"epoch": epoch, "model_state_dict": model.state_dict(),
              "optimizer_state_dict": opt.state_dict(),
              "scheduler_state_dict": sched.state_dict(),
              "best_metric": best, "history": hist, "args": vars(args) | {"output_dir": str(output_dir)}}
        if va["loss"] < best:
            best = va["loss"]
            ck["best_metric"] = best
            torch.save(ck, best_path)
        torch.save(ck, last_path)
        if args.resume_eos_dir:
            from pipeline import resume as _r
            _r.push(args.resume_eos_dir, last_path)
            if best_path.exists():
                _r.push(args.resume_eos_dir, best_path)

    model.load_state_dict(torch.load(best_path, map_location=device)["model_state_dict"])
    val = run_epoch(model, val_loader, device, m_label_all, None)
    test = run_epoch(model, test_loader, device, m_label_all, None)

    rows = binned_residuals(test["m_true"], test["m_pred"])
    resp, bkg_pred = None, np.array([])
    if args.target == "asinh":
        if test_bkg is not None:
            bkg_pred, bkg_pt = predict(model, DataLoader(ds(test_bkg), shuffle=False, **kw), device)
        resp = response_rows(test["m_true"], test["m_pred"])
    for ext in (".png", ".eps"):
        E.PLOT_EXT = ext
        E.plot_mass_linear(str(output_dir), test["m_true"], test["m_pred"], "",
                           "mass_pred_vs_true_linear_test", ranges=MASS_RANGES)
        plot_residual(str(output_dir), rows)
        plot_history(str(output_dir), hist)
        if resp is not None:
            plot_response(str(output_dir), resp, test["m_true"], test["m_pred"], bkg_pred, args.dc_min_mass)

    metrics = {"test_loss_weighted_mae_logm": test["loss"],
               **{f"mass_{k}": v for k, v in mc.regression_metrics(test["m_true"], test["m_pred"]).items()},
               "mass_per_bin": rows, "best_val_loss": best,
               "target": args.target, "asinh_m0": args.asinh_m0, "dc_min_mass": args.dc_min_mass}
    if resp is not None:
        metrics["response_lowmass"] = resp
    if len(bkg_pred):
        metrics["bkg_single_e"] = {"n": int(len(bkg_pred)), "frac_pred_neg": float((bkg_pred < 0).mean()),
                                   "pred_quantiles_2_16_50_84_98": np.quantile(bkg_pred, [.02, .16, .5, .84, .98]).tolist()}
    with (output_dir / "test_metrics.json").open("w") as fh:
        json.dump(metrics, fh, indent=2)
    with (output_dir / "history.json").open("w") as fh:
        json.dump(hist, fh, indent=2)
    for name, pk in (("val", val), ("test", test)):
        with (output_dir / f"{name}_predictions.csv").open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["pt", "weight", "m_true", "m_pred"])
            w.writerows(zip(pk["pt"], pk["weight"], pk["m_true"], pk["m_pred"]))
    print("[done] wrote plots + metrics to", output_dir, flush=True)


if __name__ == "__main__":
    main()
