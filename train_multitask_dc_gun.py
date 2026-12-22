#!/usr/bin/env python3
"""Cross-attention multi-task trainer WITH DOMAIN CONTINUATION (CMS EGM-20-001) for gun campaigns.
NEW file; train_multitask_cross_gun.py is left untouched (its results stay reproducible).

Same model / inputs / weights / options as train_multitask_cross_gun.py (imports its weight helpers),
with these differences:
  - regression target y = asinh(m / m0) (m0 = --asinh-m0, default 1 GeV) instead of log m, so that
    negative masses are allowed; predictions are m_pred = m0 * sinh(y)
  - domain continuation: in the TRAINING split, a subset of background single electrons gets a
    regression label m ~ U[--dc-min-mass, 0] (BCE label stays 0). They are chosen per reco-pT bin so
    that, BY COUNT, their density per GeV equals the gun's density near 0 (m_A < 2 GeV) in that bin,
    times --dc-count-factor (the MAE is unweighted, so the density is set by the number of objects).
    All other background objects keep no regression loss. Validation / test / model selection use
    the gun (signal) regression only, as before; the DC MAE on train is logged separately.
  - the checkpoint args carry target="asinh" and asinh_m0 (read by eval_gunheavy.py)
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


from train_multitask_cross_gun import mass_flat_log_factors, flat_pt_mpt_factors  # noqa: E402


def run_epoch(model, loader, device, a_mass_all, lam, optimizer=None, bce_norm="mean", disco_lambda=0.0,
              m_label_all=None, m0=1.0):
    """m_label_all: regression label in GeV per compact row (NaN = no regression loss); signal rows
    carry a_mass, DC background rows a negative label. Defaults to the signal-only labels."""
    if m_label_all is None:
        m_label_all = np.where(a_mass_all > 0, a_mass_all, np.nan).astype(np.float32)
    is_train = optimizer is not None
    model.train() if is_train else model.eval()
    tot = 0.0
    tot_bce = tot_mae = 0.0
    tot_dc, n_dc = 0.0, 0
    n = 0
    sum_wl = sum_w = sum_abs = 0.0   # epoch-level (whole split) sums for the selection loss
    n_sig = 0
    sum_dc, n_dcobj = 0.0, 0
    S_score, S_label, S_mpred, S_mtrue, S_sig, S_pt = [], [], [], [], [], []
    for batch in loader:
        image = batch["image"].to(device, non_blocking=True)
        points = batch["points"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        label = batch["label"].to(device, non_blocking=True)
        weight = batch["weight"].to(device, non_blocking=True)
        # continuous regression target from the gun compact, indexed by compact row
        oi = batch["object_idx"].numpy()
        am = a_mass_all[oi].astype(np.float32)          # true mass, 0 for bkg
        sig_np = am > 0                                 # signal (for metrics)
        ml = m_label_all[oi].astype(np.float32)         # regression label (GeV), NaN = none
        reg_np = np.isfinite(ml)                        # regression mask: signal + DC background
        y_np = np.zeros_like(ml); y_np[reg_np] = np.arcsinh(ml[reg_np] / m0)
        mass = torch.from_numpy(y_np).to(device)
        sig = torch.from_numpy(reg_np).to(device)
        dcm = torch.from_numpy(reg_np & ~sig_np).to(device)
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
            sg = sig & ~dcm                              # selection MAE: signal only
            sum_abs += float(((reg.detach() - mass).abs() * sg).sum()); n_sig += int(sg.sum())
            sum_dc += float(((reg.detach() - mass).abs() * dcm).sum()); n_dcobj += int(dcm.sum())
        n += 1
        S_score.append(torch.sigmoid(cls).detach().cpu().numpy())
        S_label.append(batch["label"].numpy())
        S_mpred.append(m0 * np.sinh(reg.detach().cpu().numpy()))
        S_mtrue.append(am)                      # true continuous mass (bkg=0, unused)
        S_sig.append(sig_np)
        S_pt.append(batch["pt"].numpy())
    label_all = np.concatenate(S_label)
    pack = {"loss": tot / max(n, 1), "bce": tot_bce / max(n, 1), "mae_logm": tot_mae / max(n, 1),
            "disco": tot_dc / max(n_dc, 1),
            "mae_dc": sum_dc / max(n_dcobj, 1), "n_dc": n_dcobj,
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
    p.add_argument("--dc-min-mass", type=float, default=-3.0,
                   help="domain continuation: background labels ~ U[dc_min, 0] GeV (training split)")
    p.add_argument("--dc-count-factor", type=float, default=1.0,
                   help="number of DC electrons x the equal-density (per GeV, per pT bin) count")
    p.add_argument("--asinh-m0", type=float, default=1.0, help="regression target asinh(m / m0)")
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

    # ---- domain continuation labels (training split only) ----
    args.target = "asinh"
    m_label_eval = np.where(a_mass_all > 0, a_mass_all, np.nan).astype(np.float32)
    m_label_train = m_label_eval.copy()
    with h5py.File(args.compact, "r") as cf:
        pt_edges_dc = np.asarray(cf.attrs["effective_pt_bin_edges"], dtype=np.float64)
    pt_edges_dc = np.where(np.isinf(pt_edges_dc), 1e9, pt_edges_dc)
    man = split_manifests["train"]
    npt = len(pt_edges_dc) - 1
    am_tr = a_mass_all[man["object_idx"]]
    pb = np.clip(np.digitize(man["pt"], pt_edges_dc) - 1, 0, npt - 1)
    is_sig_tr = (man["label"] == 1) & (am_tr > 0)
    near0 = is_sig_tr & (am_tr < 2.0)
    dens = np.bincount(pb[near0], minlength=npt) / 1.9            # gun objects per GeV near 0, per pT bin
    quota = np.round(args.dc_count_factor * dens * abs(args.dc_min_mass)).astype(int)
    rng = np.random.default_rng(args.seed + 7)
    bkg_rows = np.nonzero(man["label"] == 0)[0]
    picked, short = [], 0
    for i in np.nonzero(quota > 0)[0]:
        cand = bkg_rows[pb[bkg_rows] == i]
        k = min(quota[i], len(cand)); short += quota[i] - k
        if k > 0:
            picked.append(rng.choice(cand, size=k, replace=False))
    picked = np.concatenate(picked) if picked else np.zeros(0, int)
    m_label_train[man["object_idx"][picked]] = rng.uniform(args.dc_min_mass, 0.0, size=len(picked)).astype(np.float32)
    args.dc_n = int(len(picked))
    print(f"[dc] {len(picked)} training background electrons with labels U[{args.dc_min_mass:g},0] GeV "
          f"(target per pT bin = {args.dc_count_factor:g} x gun near-0 density; missing for lack of "
          f"electrons: {int(short)}); gun objects in train: {int(is_sig_tr.sum())}", flush=True)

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
        tr = run_epoch(model, train_loader, device, a_mass_all, args.lam, opt, args.bce_norm, args.disco_lambda,
                       m_label_train, args.asinh_m0)
        va = run_epoch(model, val_loader, device, a_mass_all, args.lam, None, args.bce_norm, args.disco_lambda,
                       m_label_eval, args.asinh_m0)
        vm = mc.regression_metrics(va["m_true"][va["is_sig"]], va["m_pred"][va["is_sig"]])
        sched.step(va["auc"] if np.isfinite(va["auc"]) else -1.0)
        hist.append({"epoch": epoch, "train_loss": tr["loss"], "val_loss": va["loss"],
                     "train_bce": tr["bce"], "train_mae_logm": tr["mae_logm"],
                     "val_bce": va["bce"], "val_mae_logm": va["mae_logm"],
                     "train_disco": tr["disco"], "val_disco": va["disco"],
                     "val_auc": va["auc"], "val_mass_mae": vm["mae"], "val_loss_sel": va["loss_sel"],
                     "train_mae_dc": tr["mae_dc"]})
        print(f"[epoch {epoch}] val_auc={va['auc']:.4f} val_mass_mae={vm['mae']:.4f} "
              f"train_mae_dc={tr['mae_dc']:.4f} (n_dc={tr['n_dc']})", flush=True)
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
    val = run_epoch(model, val_loader, device, a_mass_all, args.lam, None, args.bce_norm, args.disco_lambda,
                    m_label_eval, args.asinh_m0)
    test = run_epoch(model, test_loader, device, a_mass_all, args.lam, None, args.bce_norm, args.disco_lambda,
                     m_label_eval, args.asinh_m0)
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
