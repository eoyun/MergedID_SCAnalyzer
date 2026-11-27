#!/usr/bin/env python3
"""Evaluate a MASS-REGRESSION-ONLY run (train_massreg_cross_gun.py) on the 3-class 20 GeV eval
compact (gun / haa = H->AA signal / background), the same sample eval_gunheavy.py uses for the
multitask runs. The target transform (log or asinh, m0) is read from the checkpoint args.

Outputs in --output-dir (PNG + EPS, CMS Private Work label, no titles):
  Only the mass part of the standard multitask eval set (same file names / ranges), since there
  is no classifier score:
  eval_predictions.npz                    pt, a_mass, m_pred, sample_id (no score)
  mass_pred_vs_true_linear_gun{,_0to55,_0to10,_0to5}   gun true vs predicted m_A
  mass_pred_dist_signal                   H->AA predicted-mass distribution per mass point
  training_history                        from the run's history.json
  eval_summary.json                       MAE (gun, haa) + H->AA per-point median / bias / resolution
"""
import argparse
import json
import os

import h5py
import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

import eval_gunheavy as E
import train_massreg_cross_gun as T
from pipeline.compact_manifest import load_compact_manifest
from train_fusion_cross_attention import CrossAttentionFusion, CombinedDataset, collate_combined
from train_resnet_image_classifier import (
    DetectorObjectDataset, image_in_channels, resolve_num_workers, cms_label)
from track_point_transformer import TrackPointCloudDataset, point_feature_dim, parse_track_types

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
MASS_RANGES = [("", [0.0, 60.0]), ("_0to55", [0.0, 55.0]), ("_0to10", [0.0, 10.0]), ("_0to5", [0.0, 5.0])]
SIG_POINTS = (0.4, 1.0, 2.0, 5.0, 10.0)


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    R, O = [], []
    for b in loader:
        R.append(model(b["image"].to(device), b["points"].to(device), b["mask"].to(device)).cpu().numpy())
        O.append(b["object_idx"].numpy())
    return np.concatenate(R), np.concatenate(O)


def per_point(m_true, m_pred):
    pts = np.asarray(SIG_POINTS)
    nom = pts[np.argmin(np.abs(np.log(np.clip(m_true, 1e-3, None)[:, None] / pts[None, :])), axis=1)]
    out = {}
    for m0 in SIG_POINTS:
        s = nom == m0
        if s.sum() < 5:
            continue
        rel = (m_pred[s] - m_true[s]) / m_true[s]
        q = np.quantile(m_pred[s], [0.16, 0.5, 0.84])
        out[f"{m0:g}"] = {"n": int(s.sum()), "median": float(q[1]), "q16": float(q[0]), "q84": float(q[2]),
                          "bias_mean_rel": float(rel.mean()), "resolution_std_rel": float(rel.std()),
                          "mae": float(np.abs(m_pred[s] - m_true[s]).mean()), "frac_pred_neg": float((m_pred[s] < 0).mean())}
    return out, nom


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--detector", choices=("eb", "ee"), required=True)
    p.add_argument("--compact", required=True, help="3-class eval compact")
    p.add_argument("--run-dir", required=True, help="dir with best_model.pt (+ history.json)")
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
    p.add_argument("--max-objects", type=int, default=None, help="debug: first N rows of each class")
    return p.parse_args()


def main():
    a = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tt = parse_track_types(a.track_types)
    include_es = not a.no_es
    os.makedirs(a.output_dir, exist_ok=True)

    ck = torch.load(os.path.join(a.run_dir, "best_model.pt"), map_location=device, weights_only=False)
    targs = ck.get("args", {})
    T.TARGET["kind"] = targs.get("target", "log")
    T.TARGET["m0"] = float(targs.get("asinh_m0", 1.0))
    dc_min = float(targs.get("dc_min_mass", 0.0))
    print(f"[eval_massreg] target={T.TARGET} dc_min={dc_min}", flush=True)

    fe, sm, _ = load_compact_manifest(a.compact)
    man = {k: np.concatenate([sm[s][k] for s in ("train", "val", "test")]) for k in sm["train"]}
    if a.max_objects:   # smoke test: first N rows of each sample class (contiguous reads)
        with h5py.File(a.compact, "r") as f:
            sid_c = f["sample_id"][:][man["object_idx"]]
        idx = np.sort(np.concatenate([np.nonzero(sid_c == c)[0][:a.max_objects] for c in np.unique(sid_c)]))
        man = {k: v[idx] for k, v in man.items()}
    ds = CombinedDataset(
        DetectorObjectDataset(a.detector, fe, man, track_types=tt, include_es=include_es, include_track=False),
        TrackPointCloudDataset(detector=a.detector, file_entries=fe, manifest=man,
                               max_points=a.max_points, track_types=tt))
    loader = DataLoader(ds, batch_size=a.batch_size, shuffle=False, num_workers=resolve_num_workers(a.num_workers),
                        pin_memory=(device.type == "cuda"), collate_fn=collate_combined)

    in_ch = image_in_channels(a.detector, tt, include_es, include_track=False)
    bb = CrossAttentionFusion(in_channels=in_ch, point_feat_dim=point_feature_dim(tt), backbone=a.backbone,
                              d_model=a.d_model, num_heads=a.num_heads, depth=a.depth,
                              track_depth=a.track_depth, dropout=a.dropout)
    bb.head = nn.Identity()
    model = T.MassRegModel(bb, 2 * a.d_model, a.dropout).to(device)
    model.load_state_dict(ck["model_state_dict"])
    reg, oidx = infer(model, loader, device)
    m_pred = T.from_target(reg)

    with h5py.File(a.compact, "r") as f:
        pt = f["pt"][:][oidx]; a_mass = f["a_mass"][:][oidx]
        sid = np.array([s.decode() if isinstance(s, bytes) else s for s in f["sample_id"][:]])[oidx]
    gun, haa, bkg = sid == "gun", sid == "haa", sid == "background"
    tag = os.path.basename(a.run_dir.rstrip("/"))
    print(f"[eval_massreg] gun={gun.sum()} haa={haa.sum()} bkg={bkg.sum()}", flush=True)
    np.savez(os.path.join(a.output_dir, "eval_predictions.npz"), pt=pt, a_mass=a_mass, m_pred=m_pred, sample_id=sid)

    pp, _ = per_point(a_mass[haa], m_pred[haa])
    hist = json.load(open(os.path.join(a.run_dir, "history.json"))) if os.path.exists(
        os.path.join(a.run_dir, "history.json")) else ck.get("history", [])
    out = a.output_dir
    for ext in (".png", ".eps"):
        E.PLOT_EXT = ext
        mae_gun = E.plot_mass_linear(out, a_mass[gun], m_pred[gun], tag, "mass_pred_vs_true_linear_gun",
                                     ranges=MASS_RANGES)
        E.plot_signal_pred_1d(out, a_mass[haa], m_pred[haa], tag)
        T.plot_history(out, hist)
    summ = {"tag": tag, "target": T.TARGET, "dc_min_mass": dc_min,
            "n_gun": int(gun.sum()), "n_haa": int(haa.sum()), "n_bkg": int(bkg.sum()),
            "mae_gun": mae_gun, "mae_haa": float(np.abs(m_pred[haa] - a_mass[haa]).mean()),
            "haa_per_point": pp}
    json.dump(summ, open(os.path.join(out, "eval_summary.json"), "w"), indent=2)
    print(f"[done] {tag} -> {out}  mae_gun={mae_gun:.3f}", flush=True)


if __name__ == "__main__":
    main()
