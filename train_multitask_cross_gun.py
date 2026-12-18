#!/usr/bin/env python3
"""Cross-attention multi-task trainer for the GUN-HEAVY campaign (NEW; the discrete-mass
train_multitask_cross.py is left untouched).

Identical model/loss/plots/resume as train_multitask_cross.py:
  CrossAttentionFusion backbone (head -> Identity) + classification head (BCE) +
  regression head (MAE on log m_A, signal-only).

ONLY difference: the regression target is the CONTINUOUS per-object `a_mass` stored in
the gun compact (build_compact_dataset_gun.py), read via the object's compact row
(`object_idx`), instead of the discrete sample_id->mass mapping. Background objects have
a_mass=0 and are masked out of the regression loss (signal mask = a_mass > 0).
"""
import argparse
import csv
import json
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import DataLoader

import multitask_common as mc
from train_fusion_cross_attention import (
    CrossAttentionFusion, CombinedDataset, collate_combined, _RESNET_FEAT_CHANNELS,
)
from train_resnet_image_classifier import (
    DetectorObjectDataset, image_in_channels, set_seed, resolve_num_workers,
    save_roc_plot, safe_roc_auc, rebalance_manifest_class_weights,
    save_unweighted_test_plots, DEFAULT_PREFETCH_FACTOR,
)
from track_point_transformer import TrackPointCloudDataset, point_feature_dim, parse_track_types

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def mass_flat_log_factors(manifest, a_mass_all, m_edges, pt_edges, min_count=20):
    """Per-row multiplier that makes the gun weight flat in log m_A INSIDE each pT bin,
    on top of the existing pT-balanced weight (so the signal pT shares are unchanged and
    pT stays non-discriminating). In each pT bin the weight of every (pT, log m) cell with
    >= min_count gun objects is set to the same value (cell sums equalised); cells with
    fewer objects keep their original weight (no huge weight on 1-2 objects).
    Background rows -> 1. Returns (factor[rows], cell_factor[n_pt, n_m], cell_count)."""
    am = a_mass_all[manifest["object_idx"]]
    sig = (manifest["label"] == 1) & (am > 0)
    npt, nm = len(pt_edges) - 1, len(m_edges) - 1
    ib = np.clip(np.digitize(manifest["pt"], pt_edges) - 1, 0, npt - 1)
    jb = np.clip(np.digitize(am, m_edges) - 1, 0, nm - 1)
    cell = ib * nm + jb
    w = manifest["weight"].astype(np.float64)
    ws = np.bincount(cell[sig], weights=w[sig], minlength=npt * nm).reshape(npt, nm)
    cnt = np.bincount(cell[sig], minlength=npt * nm).reshape(npt, nm)
    ok = (cnt >= min_count) & (ws > 0)
    n_ok = ok.sum(1, keepdims=True)
    target = np.where(ok, ws, 0.0).sum(1, keepdims=True) / np.maximum(n_ok, 1)
    cf = np.where(ok, target / np.where(ws > 0, ws, 1.0), 1.0)   # row sums preserved
    fac = np.ones(len(w))
    fac[sig] = cf.ravel()[cell[sig]]
    return fac, cf, cnt


def flat_pt_mpt_factors(manifest, a_mass_all, x_edges, pt_edges, min_count=20, iters=200):
    """Per-row multiplier so the gun weight is flat in BOTH reco pT (original pT-balanced
    shares kept) and log(m_A / pT) (equal sum per x_edges bin), via iterative proportional
    fitting on the (pT, m/pT) cell sums. Cells with < min_count gun objects keep their original
    weight. m/pT outside x_edges goes to the edge bins. Background rows -> 1.
    Returns (factor[rows], cell_factor[n_pt, n_x], cell_count)."""
    am = a_mass_all[manifest["object_idx"]]
    sig = (manifest["label"] == 1) & (am > 0)
    pt = manifest["pt"].astype(np.float64)
    npt, nx = len(pt_edges) - 1, len(x_edges) - 1
    ib = np.clip(np.digitize(pt, pt_edges) - 1, 0, npt - 1)
    x = np.where(sig, am / np.maximum(pt, 1e-6), 1.0)
    jb = np.clip(np.digitize(x, x_edges) - 1, 0, nx - 1)
    cell = ib * nx + jb
    w = manifest["weight"].astype(np.float64)
    ws = np.bincount(cell[sig], weights=w[sig], minlength=npt * nx).reshape(npt, nx)
    cnt = np.bincount(cell[sig], minlength=npt * nx).reshape(npt, nx)
    ok = (cnt >= min_count) & (ws > 0)
    z = np.where(ok, ws, 0.0)
    fixed = ws - z
    row_t = ws.sum(1)
    cols = z.sum(0) > 0
    col_t = np.where(cols, row_t.sum() / max(cols.sum(), 1), 0.0)
    for _ in range(iters):
        c = z.sum(0)
        z *= np.where(c > 0, np.clip(col_t - fixed.sum(0), 0, None) / np.where(c > 0, c, 1.0), 1.0)[None, :]
        r = z.sum(1)
        z *= np.where(r > 0, np.clip(row_t - fixed.sum(1), 0, None) / np.where(r > 0, r, 1.0), 1.0)[:, None]
    cf = np.where(ok, z / np.where(ws > 0, ws, 1.0), 1.0)
    fac = np.ones(len(w))
    fac[sig] = cf.ravel()[cell[sig]]
    return fac, cf, cnt


def run_epoch(model, loader, device, a_mass_all, lam, optimizer=None, bce_norm="mean", disco_lambda=0.0):
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    tot = 0.0
    tot_bce = tot_mae = 0.0
    tot_dc, n_dc = 0.0, 0
    n = 0
    sum_wl = sum_w = sum_abs = 0.0   # epoch-level (whole split) sums for the selection loss
    n_sig = 0
    S_score, S_label, S_mpred, S_mtrue, S_sig, S_pt = [], [], [], [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        points = batch["points"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        weight = batch["weight"].to(device, non_blocking=True)
        # continuous regression target from the gun compact, indexed by compact row
        am = a_mass_all[batch["object_idx"].numpy()].astype(np.float32)   # 0 for bkg
        sig_np = am > 0
        logm_np = np.zeros_like(am, dtype=np.float32)
        logm_np[sig_np] = mc.transform_mass(am[sig_np]).astype(np.float32)  # log m_A
        mass = torch.from_numpy(logm_np).to(device)
        sig = torch.from_numpy(sig_np).to(device)
        if is_train:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(is_train):
            cls, reg = model(image, points, mask)
            loss_fn = mc.multitask_loss_wsum if bce_norm == "wsum" else mc.multitask_loss
            loss, bce, mae = loss_fn(cls, reg, label, mass, sig, weight, lam)
            if disco_lambda > 0:   # decorrelate the background score from log(ET) (DisCo)
                bk = label < 0.5
                if int(bk.sum()) >= 4:
                    wb = weight[bk].float(); wb = wb / wb.mean().clamp_min(1e-30)
                    ptb = batch["pt"].to(device, non_blocking=True)[bk].float().clamp_min(1.0)
                    dc = mc.distance_corr(torch.sigmoid(cls[bk]), torch.log(ptb), wb)
                    loss = loss + disco_lambda * dc
                    tot_dc += float(dc.detach().cpu()); n_dc += 1
            if is_train:
                loss.backward()
                optimizer.step()
        tot += float(loss.detach().cpu())
        tot_bce += float(bce.cpu()); tot_mae += float(mae.cpu())
        with torch.no_grad():
            lo = F.binary_cross_entropy_with_logits(cls.detach().float(), label.float(), reduction="none")
            sum_wl += float((weight * lo).sum()); sum_w += float(weight.sum())
            sum_abs += float(((reg.detach() - mass).abs() * sig).sum()); n_sig += int(sig.sum())
        n += 1
        S_score.append(torch.sigmoid(cls).detach().cpu().numpy())
        S_label.append(batch["label"].numpy())
        S_mpred.append(mc.inv_transform(reg.detach().cpu().numpy()))
        S_mtrue.append(am)                      # true continuous mass (bkg=0, unused)
        S_sig.append(sig_np)
        S_pt.append(batch["pt"].numpy())
    label_all = np.concatenate(S_label)
    pack = {"loss": tot / max(n, 1), "bce": tot_bce / max(n, 1), "mae_logm": tot_mae / max(n, 1),
            "disco": tot_dc / max(n_dc, 1),
            # selection loss over the whole split: weighted BCE sum(w l)/sum(w) + lam * unweighted
            # MAE(log m) over signal (+ DisCo, batch-averaged); independent of --bce-norm
            "loss_sel": sum_wl / max(sum_w, 1e-30) + lam * sum_abs / max(n_sig, 1)
                        + disco_lambda * (tot_dc / max(n_dc, 1)),
            "score": np.concatenate(S_score), "label": label_all,
            "weight": np.ones(len(label_all)), "pt": np.concatenate(S_pt),
            "m_pred": np.concatenate(S_mpred), "m_true": np.concatenate(S_mtrue),
            "is_sig": np.concatenate(S_sig).astype(bool)}
    pack["auc"] = safe_roc_auc(pack["label"], pack["score"], pack["weight"])
    return pack


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--detector", choices=("eb", "ee"), required=True)
    p.add_argument("--compact", required=True)
    p.add_argument("--weight-h5", default=None, help="unused (kept for arg-compat)")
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
    p.add_argument("--lam", type=float, default=1.0)
    p.add_argument("--energy-norm", choices=("none", "total", "standardize", "es_scale", "max"), default="none",
                   help="cell-energy normalisation of the image, see energy_norm.py; none = original log1p(E)")
    p.add_argument("--disco-lambda", type=float, default=0.0,
                   help="weight of the DisCo penalty dCorr^2(score, log ET) on background (0 = off)")
    p.add_argument("--bce-norm", choices=("mean", "wsum"), default="mean",
                   help="mean = original multitask_loss (BCE = mean(w*l), ~1e-6 with sum-to-1 class weights); "
                        "wsum = weighted mean sum(w*l)/sum(w)")
    p.add_argument("--lam-match-old-bce", action="store_true",
                   help="set lam = 1/mean(train weight) so that with --bce-norm wsum the BCE:MAE balance equals "
                        "the original --bce-norm mean loss (overrides --lam; value logged and stored in args)")
    p.add_argument("--select-metric", choices=("auc", "val_loss"), default="auc",
                   help="best_model.pt = epoch with max val AUC (default, original) or min val selection "
                        "loss (weighted BCE + lam * unweighted MAE(log m) [+ DisCo] over the whole val set)")
    p.add_argument("--save-val-epochs", action="store_true",
                   help="write val score / m_pred of every epoch to <output>/val_epochs.npz (re-selection offline)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-early-stopping", action="store_true")
    p.add_argument("--resume-eos-dir", default=None)
    p.add_argument("--mass-flat-log", action="store_true",
                   help="multiply the gun weights so they are flat in log m_A (classification BCE); "
                        "default off = original pT-balanced weights")
    p.add_argument("--mass-flat-bins", type=int, default=9, help="log-m_A bins over [0.1, 50] GeV")
    p.add_argument("--flat-pt-mpt", action="store_true",
                   help="gun weights flat in both reco pT and log(m_A/pT) (IPF); default off")
    p.add_argument("--mpt-edges", default="1e-4,0.3,10",
                   help="log(m/pT) binning lo,hi,nbins for --flat-pt-mpt")
    p.add_argument("--mass-flat-min-count", type=int, default=20,
                   help="(pT, log m) cells with fewer gun objects are not re-weighted")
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

    from pipeline.compact_manifest import load_compact_manifest
    file_entries, split_manifests, code_to_sample = load_compact_manifest(args.compact)
    # continuous regression truth: full a_mass array, indexed later by compact row
    with h5py.File(args.compact, "r") as cf:
        a_mass_all = cf["a_mass"][:].astype(np.float32)
    if args.mass_flat_log:
        m_edges = np.geomspace(0.1, 50.0, args.mass_flat_bins + 1)
        with h5py.File(args.compact, "r") as cf:
            pt_edges_w = np.asarray(cf.attrs["effective_pt_bin_edges"], dtype=np.float64)
        for s in ("train", "val", "test"):
            man = split_manifests[s]
            fac, _, cnt = mass_flat_log_factors(man, a_mass_all, m_edges, pt_edges_w,
                                                args.mass_flat_min_count)
            man["weight"] = (man["weight"] * fac).astype(np.float32)
            am_s = a_mass_all[man["object_idx"]]
            sig_s = (man["label"] == 1) & (am_s > 0)
            sh = np.histogram(am_s[sig_s], m_edges, weights=man["weight"][sig_s])[0]
            print(f"[mass-flat-log] {s}: log-m weight share {np.round(sh / sh.sum(), 3).tolist()} "
                  f"(cells kept as-is: {int(((cnt > 0) & (cnt < args.mass_flat_min_count)).sum())})",
                  flush=True)
    if args.flat_pt_mpt:
        if args.mass_flat_log:
            raise SystemExit("--flat-pt-mpt and --mass-flat-log are mutually exclusive")
        lo, hi, nb = args.mpt_edges.split(",")
        x_edges = np.geomspace(float(lo), float(hi), int(nb) + 1)
        with h5py.File(args.compact, "r") as cf:
            pt_edges_w = np.asarray(cf.attrs["effective_pt_bin_edges"], dtype=np.float64)
        for s in ("train", "val", "test"):
            man = split_manifests[s]
            fac, cfac, cnt = flat_pt_mpt_factors(man, a_mass_all, x_edges, pt_edges_w,
                                                 args.mass_flat_min_count)
            man["weight"] = (man["weight"] * fac).astype(np.float32)
            am_s = a_mass_all[man["object_idx"]]
            sig_s = (man["label"] == 1) & (am_s > 0)
            xs = am_s[sig_s] / np.maximum(man["pt"][sig_s], 1e-6)
            sh = np.bincount(np.clip(np.digitize(xs, x_edges) - 1, 0, len(x_edges) - 2),
                             weights=man["weight"][sig_s], minlength=len(x_edges) - 1)
            print(f"[flat-pt-mpt] {s}: m/pT weight share {np.round(sh / sh.sum(), 3).tolist()} "
                  f"factor range {cfac[cnt >= args.mass_flat_min_count].min():.3g}-"
                  f"{cfac[cnt >= args.mass_flat_min_count].max():.3g}", flush=True)
    for s in ("train", "val", "test"):
        split_manifests[s], _ = rebalance_manifest_class_weights(split_manifests[s])
    if args.lam_match_old_bce:
        # old loss (multitask_loss, BCE = mean(w l)) = mean(w) * BCE_wsum + MAE, i.e. (Adam being
        # invariant to an overall loss scale) the same as BCE_wsum + MAE / mean(w): lam = 1 / mean(w_train)
        w_tr = np.asarray(split_manifests["train"]["weight"], dtype=np.float64)
        args.lam = float(len(w_tr) / w_tr.sum())
        print(f"[lam-match-old-bce] mean train weight {w_tr.mean():.4g} -> lam = {args.lam:.6g}", flush=True)

    args.energy_norm_stats = None
    if args.energy_norm == "standardize":   # per-channel mu/sd of log1p(E) from the training split
        from energy_norm import EnergyNormDataset
        probe = EnergyNormDataset(detector, file_entries, split_manifests["train"], track_types=track_types,
                                  include_es=include_es, include_track=False, energy_norm="none")
        args.energy_norm_stats = probe.compute_stats(max_rows=3000, seed=args.seed)
        print(f"[energy_norm] standardize stats mu={args.energy_norm_stats[0]} sd={args.energy_norm_stats[1]}", flush=True)

    def ds(split):
        if args.energy_norm != "none":
            from energy_norm import EnergyNormDataset
            img = EnergyNormDataset(detector, file_entries, split_manifests[split],
                                    track_types=track_types, include_es=include_es,
                                    include_track=False, energy_norm=args.energy_norm,
                                    stats=args.energy_norm_stats)
        else:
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
    model = mc.MultiTaskModel(backbone, 2 * args.d_model).to(device)
    opt = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    sched = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="max", factor=0.5, patience=3)

    best = -np.inf
    best_path = output_dir / "best_model.pt"
    last_path = output_dir / "last.pt"
    hist = []
    start_epoch = 1
    if args.resume_eos_dir:
        from pipeline import resume as _r
        _r.stage_in(args.resume_eos_dir, output_dir, ["best_model.pt", "last.pt", "val_epochs.npz"])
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
        tr = run_epoch(model, train_loader, device, a_mass_all, args.lam, opt, args.bce_norm, args.disco_lambda)
        va = run_epoch(model, val_loader, device, a_mass_all, args.lam, None, args.bce_norm, args.disco_lambda)
        vm = mc.regression_metrics(va["m_true"][va["is_sig"]], va["m_pred"][va["is_sig"]])
        sched.step(va["auc"] if np.isfinite(va["auc"]) else -1.0)
        hist.append({"epoch": epoch, "train_loss": tr["loss"], "val_loss": va["loss"],
                     "train_bce": tr["bce"], "train_mae_logm": tr["mae_logm"],
                     "val_bce": va["bce"], "val_mae_logm": va["mae_logm"],
                     "train_disco": tr["disco"], "val_disco": va["disco"],
                     "val_auc": va["auc"], "val_mass_mae": vm["mae"], "val_loss_sel": va["loss_sel"]})
        print(f"[epoch {epoch}] val_auc={va['auc']:.4f} val_mass_mae={vm['mae']:.4f}", flush=True)
        ck = {"epoch": epoch, "model_state_dict": model.state_dict(),
              "optimizer_state_dict": opt.state_dict(),
              "scheduler_state_dict": sched.state_dict(),
              "best_metric": best, "history": hist,
              "args": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}}
        torch.save(ck, last_path)
        if args.save_val_epochs:   # one top-level file (run_job.sh stages out top-level files only)
            vp = output_dir / "val_epochs.npz"
            prev = dict(np.load(vp)) if vp.exists() else {}
            keep = prev.get("epoch", np.zeros(0, int)) < epoch            # drop epochs redone after resume
            stack = lambda k, v: np.concatenate([prev[k][keep], v[None]]) if k in prev else v[None]
            np.savez_compressed(vp, label=va["label"], m_true=va["m_true"], pt=va["pt"],
                                epoch=np.append(prev.get("epoch", np.zeros(0, int))[keep], epoch),
                                score=stack("score", va["score"].astype(np.float16)),
                                m_pred=stack("m_pred", va["m_pred"].astype(np.float16)))
        metric = va["auc"] if args.select_metric == "auc" else -va["loss_sel"]   # higher = better
        if np.isfinite(metric) and metric > best:
            best = metric
            ck["best_metric"] = best
            torch.save(ck, best_path)
        if args.resume_eos_dir:
            from pipeline import resume as _r
            _r.push(args.resume_eos_dir, last_path)
            if best_path.exists():
                _r.push(args.resume_eos_dir, best_path)
            if args.save_val_epochs:
                _r.push(args.resume_eos_dir, output_dir / "val_epochs.npz")

    ckpt = torch.load(best_path, map_location=device)
    model.load_state_dict(ckpt["model_state_dict"])
    val = run_epoch(model, val_loader, device, a_mass_all, args.lam, None, args.bce_norm, args.disco_lambda)
    test = run_epoch(model, test_loader, device, a_mass_all, args.lam, None, args.bce_norm, args.disco_lambda)
    sig = test["is_sig"]

    save_roc_plot(test["label"], test["score"], test["weight"], output_dir / "roc_test.png")
    with h5py.File(args.compact, "r") as cf:
        pt_edges = np.asarray(cf.attrs["effective_pt_bin_edges"], dtype=np.float64)
    save_unweighted_test_plots(output_dir, val["label"], val["score"],
                               test["label"], test["score"], test["pt"], pt_edges)
    mc.save_mass_regression_plots(str(output_dir), test["m_true"][sig], test["m_pred"][sig], suffix="_test")

    metrics = {"test_auc": test["auc"],
               **{f"mass_{k}": v for k, v in
                  mc.regression_metrics(test["m_true"][sig], test["m_pred"][sig]).items()}}
    metrics["mass_per_point"] = mc.regression_metrics_per_point(test["m_true"][sig], test["m_pred"][sig])
    with (output_dir / "test_metrics.json").open("w") as fh:
        json.dump(metrics, fh, indent=2)
    with (output_dir / "history.json").open("w") as fh:
        json.dump(hist, fh, indent=2)

    def _save_csv(path, pk):
        with path.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["score", "label", "pt", "m_true", "m_pred", "is_sig"])
            for i in range(len(pk["score"])):
                w.writerow([pk["score"][i], int(pk["label"][i]), pk["pt"][i],
                            pk["m_true"][i], pk["m_pred"][i], int(pk["is_sig"][i])])
    _save_csv(output_dir / "val_predictions.csv", val)
    _save_csv(output_dir / "test_predictions.csv", test)
    print("[done] wrote plots + metrics to", output_dir, flush=True)


if __name__ == "__main__":
    main()
