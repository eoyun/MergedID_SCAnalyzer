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


def weighted_mae(pred, target, weight):
    return (weight * (pred - target).abs()).sum() / weight.sum().clamp_min(1e-12)


def run_epoch(model, loader, device, a_mass_all, optimizer=None):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    num = den = 0.0
    P, T, W, PT = [], [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        points = batch["points"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        weight = batch["weight"].to(device, non_blocking=True).float()
        am = a_mass_all[batch["object_idx"].numpy()].astype(np.float32)   # all > 0 (gun only)
        target = torch.from_numpy(mc.transform_mass(am).astype(np.float32)).to(device)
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
        P.append(mc.inv_transform(reg.detach().cpu().numpy()))
        T.append(am)
        W.append(batch["weight"].numpy())
        PT.append(batch["pt"].numpy())
    return {"loss": num / max(den, 1e-12), "m_pred": np.concatenate(P), "m_true": np.concatenate(T),
            "weight": np.concatenate(W), "pt": np.concatenate(PT)}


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

    file_entries, split_manifests, _ = load_compact_manifest(args.compact)
    with h5py.File(args.compact, "r") as cf:
        a_mass_all = cf["a_mass"][:].astype(np.float32)
    for s in ("train", "val", "test"):
        split_manifests[s] = gun_only(split_manifests[s], a_mass_all, args.max_objects, args.seed)
        print(f"[{s}] gun objects: {len(split_manifests[s]['label'])}", flush=True)

    def ds(split):
        img = DetectorObjectDataset(detector, file_entries, split_manifests[split],
                                    track_types=track_types, include_es=include_es,
                                    include_track=False)
        trk = TrackPointCloudDataset(detector=detector, file_entries=file_entries,
                                     manifest=split_manifests[split],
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
        tr = run_epoch(model, train_loader, device, a_mass_all, opt)
        va = run_epoch(model, val_loader, device, a_mass_all, None)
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
    val = run_epoch(model, val_loader, device, a_mass_all, None)
    test = run_epoch(model, test_loader, device, a_mass_all, None)

    rows = binned_residuals(test["m_true"], test["m_pred"])
    for ext in (".png", ".eps"):
        E.PLOT_EXT = ext
        E.plot_mass_linear(str(output_dir), test["m_true"], test["m_pred"], "",
                           "mass_pred_vs_true_linear_test", ranges=MASS_RANGES)
        plot_residual(str(output_dir), rows)
        plot_history(str(output_dir), hist)

    metrics = {"test_loss_weighted_mae_logm": test["loss"],
               **{f"mass_{k}": v for k, v in mc.regression_metrics(test["m_true"], test["m_pred"]).items()},
               "mass_per_bin": rows, "best_val_loss": best}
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
