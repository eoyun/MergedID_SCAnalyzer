#!/usr/bin/env python3
"""Redraw gunheavy eval plots keeping only H->AA signal objects with one H mass
(e.g. 2000 GeV), from each run's eval_predictions.npz (no GPU re-scoring).

Per-object H mass: the npz rows follow the eval loader order, i.e. the compact rows
in train+val+test manifest order from load_compact_manifest. That order is rebuilt
here and checked against the npz (a_mass and sample_id must match). Each row's raw
file gives the H mass through the file attribute `sample_H_mass`.

Gun and background are unchanged (the working-point threshold comes from background,
so it is the same as in the full eval). Plots go to <eval_dir>/H<mass>/.

Usage: regen_gunheavy_eval_hmass.py [--hmass 2000] [--eps] [--compact-dir DIR] [eval_dir ...]
       default dirs: runs/gunheavy_v1_eval/*/
       --compact-dir compact_dr0p2_eval  -> eval compact <DIR>/eval_{eb,ee}.h5 (default: gunheavy eval compact)
Mass-regression-only evals (npz without `score`) get only mass_pred_dist_signal.
With --compact-dir (dr0p2-style eval compact with a gen-dR cache) multitask runs also get
eff_vs_dr_bkg{2p5,05,10} (thr from all bkg) and eff_vs_dr_bkg*_thrET50 (thr from bkg ET>=50),
gun + H->AA of that H mass, drawn with make_dr_report.plot_eff.
"""
import glob
import json
import os
import sys

import h5py
import numpy as np

import eval_gunheavy as E
from pipeline.compact_manifest import load_compact_manifest

RUNS = "/eos/user/y/yeo/4l/runs/gunheavy_v1_eval"
WITH_DR = False   # set by --compact-dir
COMPACT = "/eos/user/y/yeo/4l/compact_gunheavy_eval/gunheavy_eval_{det}.h5"
CACHE = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".hmass_cache.json")


def _detector(run_name):
    return "eb" if "_eb" in run_name else "ee"


_rows_cache = {}


def compact_rows(det):
    """(oidx in loader order, raw_file per compact row, a_mass, sample_id) for a detector."""
    if det in _rows_cache:
        return _rows_cache[det]
    path = COMPACT.format(det=det)
    fe, sm, _ = load_compact_manifest(path)
    oidx = np.concatenate([sm[s]["object_idx"] for s in ("train", "val", "test")]).astype(np.int64)
    with h5py.File(path, "r") as f:
        raw = np.array([r.decode() if isinstance(r, bytes) else r for r in f["raw_file"][:]])
        am = f["a_mass"][:]
        sid = np.array([s.decode() if isinstance(s, bytes) else s for s in f["sample_id"][:]])
    _rows_cache[det] = (oidx, raw, am, sid)
    return _rows_cache[det]


def h_mass_of_files(paths):
    cache = {}
    if os.path.exists(CACHE):
        with open(CACHE) as fh:
            cache = json.load(fh)
    todo = [p for p in paths if p not in cache]
    for i, p in enumerate(todo):
        with h5py.File(p, "r") as f:
            cache[p] = float(f.attrs["sample_H_mass"])
        if (i + 1) % 200 == 0:
            print(f"  [attrs] {i + 1}/{len(todo)}", flush=True)
    if todo:
        with open(CACHE, "w") as fh:
            json.dump(cache, fh)
    return cache


def redo(d, hmass):
    npz = os.path.join(d, "eval_predictions.npz")
    if not os.path.exists(npz):
        return False
    name = os.path.basename(d.rstrip("/"))
    z = np.load(npz, allow_pickle=True)
    pt, a_mass, m_pred = z["pt"], z["a_mass"], z["m_pred"]
    score = z["score"] if "score" in z.files else None
    sid = np.array([s.decode() if isinstance(s, (bytes, bytearray)) else str(s) for s in z["sample_id"]])

    oidx, raw, c_am, c_sid = compact_rows(_detector(name))
    if len(oidx) != len(a_mass) or not np.array_equal(c_sid[oidx], sid) \
            or not np.allclose(c_am[oidx], a_mass):
        raise RuntimeError(f"{name}: npz rows do not match the rebuilt compact order")

    haa = sid == "haa"
    files = raw[oidx]
    hm = h_mass_of_files(sorted(set(files[haa].tolist())))
    h_of_row = np.full(len(a_mass), np.nan)
    h_of_row[haa] = [hm[p] for p in files[haa]]

    gun, bkg = sid == "gun", sid == "background"
    haa_sel = haa & np.isclose(h_of_row, hmass)
    out = os.path.join(d, f"H{int(hmass)}")
    os.makedirs(out, exist_ok=True)
    tag = f"{name} (H{int(hmass)})"
    E.plot_signal_pred_1d(out, a_mass[haa_sel], m_pred[haa_sel], f"{tag} signal")
    auc_txt = "mass-regression only"
    if score is not None:
        E.plot_9curve(out, pt, score, gun, haa_sel, bkg, tag)
        E.plot_score_dist(out, score, gun, haa_sel, bkg)
        aucs = E.plot_roc(out, score, gun, haa_sel, bkg)
        auc_txt = f"AUC haa(H{int(hmass)})={aucs.get('signal (H→AA)'):.4f}"
        if WITH_DR:
            import make_dr_report as M
            compact = COMPACT.format(det=_detector(name))
            cache = compact.replace(".h5", "_adr.npy")
            adr = M.build_adr(compact, _detector(name), cache)[M.loader_order(compact)]
            for wp, wtag in M.WPS:
                for thr_sel, suf, note in ((bkg, "", ""),
                                           (bkg & (pt >= 50), "_thrET50", " (thr: bkg $E_T$≥50)")):
                    M.plot_eff(out, f"eff_vs_dr_bkg{wtag}{suf}", adr, score,
                               [("gun", gun), ("signal", haa_sel)], thr_sel, wp,
                               M.DR_EDGES, r"gen $\Delta R$(e, e)", True, note)
    hs, cnt = np.unique(h_of_row[haa], return_counts=True)
    print(f"[ok] {name}: haa by H mass {dict(zip(hs.astype(int).tolist(), cnt.tolist()))} -> kept "
          f"{int(haa_sel.sum())} | {auc_txt}", flush=True)
    return True


def main():
    args = sys.argv[1:]
    hmass = 2000.0
    if "--hmass" in args:
        i = args.index("--hmass"); hmass = float(args[i + 1]); del args[i:i + 2]
    global COMPACT, WITH_DR
    if "--compact-dir" in args:
        WITH_DR = True
        i = args.index("--compact-dir")
        COMPACT = os.environ.get("EVAL_BASE", "/eos/user/y/yeo/4l") + f"/{args[i + 1]}/eval_{{det}}.h5"; del args[i:i + 2]
    if "--eps" in args:
        args.remove("--eps"); E.PLOT_EXT = ".eps"
    dirs = args or sorted(glob.glob(RUNS + "/*/"))
    for d in dirs:
        if not redo(d, hmass):
            print(f"[skip: no npz] {d}")


if __name__ == "__main__":
    main()
