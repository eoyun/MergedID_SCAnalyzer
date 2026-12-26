#!/usr/bin/env python3
"""Mass regression vs track-pair invariant mass for objects with an additional track.

For every eval object of --sample (default H->AA) with hasAdditionalTrk_{EB,EE} == 1 and >= 2 GSF
tracks, the invariant mass of two GSF tracks is computed from (ptMode, etaMode, phiMode) with the
electron mass, and compared with the regression output m_pred of the run and with the true m_A.
Track pair (--pair-select):
  ptmode  (default) the two GSF tracks with the highest ptMode
  aaxis   the two GSF tracks closest in dR(etaMode, phiMode) to the gen A direction (A_eta, A_phi)
          of the A matched to the supercluster (same event, closest to the SC); output names get
          the suffix _aaxis
  pairaxis  the GSF pair whose summed momentum direction (eta, phi of the 4-vector sum) is closest
          in dR to the gen A direction (one pair chosen as a whole; suffix _pairaxis)

Outputs (PNG + EPS) in runs/<campaign>_eval/<run>/inspect_track_mass/:
  mass_dist_by_point      per H->AA mass point: m_pred and m_track distributions (true m_A line)
  mass_dist_by_point_log  same, log-x
  response_vs_mass        median and 16-84% band of m/m_true vs true m_A (m_pred, m_track)
  mpred_vs_mtrack_2d      m_pred vs m_track
  track_mass_summary.json numbers (all, nGSF == 2, nGSF >= 3)
"""
import argparse
import json
import os

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import make_dr_report as M
from train_resnet_image_classifier import cms_label

ME = 0.000511
POINTS = [(0.4, "tab:blue"), (1.0, "tab:orange"), (2.0, "tab:green"), (5.0, "tab:red"), (10.0, "tab:purple")]


def pair_mass(pt, eta, phi, order=None):
    """Invariant mass of two entries (electron mass): the two highest-pt ones, or the first two of
    `order` if given."""
    o = (np.argsort(pt)[::-1] if order is None else np.asarray(order))[:2]
    p1, p2 = pt[o], eta[o]
    px = p1 * np.cos(phi[o]); py = p1 * np.sin(phi[o]); pz = p1 * np.sinh(p2)
    e = np.sqrt(px ** 2 + py ** 2 + pz ** 2 + ME ** 2)
    m2 = e.sum() ** 2 - px.sum() ** 2 - py.sum() ** 2 - pz.sum() ** 2
    return float(np.sqrt(max(m2, 0.0)))


def _dr(e1, p1, e2, p2):
    dp = np.abs(p1 - p2)
    dp = np.where(dp > np.pi, 2 * np.pi - dp, dp)
    return np.hypot(e1 - e2, dp)


def best_pair_axis(pt, eta, phi, a_eta, a_phi):
    """Indices of the GSF pair whose 4-vector sum points closest to (a_eta, a_phi)."""
    px = pt * np.cos(phi); py = pt * np.sin(phi); pz = pt * np.sinh(eta)
    best, bd = None, np.inf
    for i in range(len(pt)):
        for j in range(i + 1, len(pt)):
            sx, sy, sz = px[i] + px[j], py[i] + py[j], pz[i] + pz[j]
            st = np.hypot(sx, sy)
            d = _dr(np.arcsinh(sz / max(st, 1e-9)), np.arctan2(sy, sx), a_eta, a_phi)
            if d < bd:
                best, bd = (i, j), d
    return best


def track_info(compact, det, rows, select="ptmode"):
    """For compact rows: (hasAdd, nGSF, m_track); m_track NaN if < 2 GSF tracks."""
    D = det.upper()
    with h5py.File(compact, "r") as f:
        raw = M._str(f["raw_file"][:])[rows]
        oraw = f["object_idx"][:].astype(np.int64)[rows]
        ev = f["event_idx"][:].astype(np.int64)[rows]
    has = np.zeros(len(rows), np.int8); ng = np.zeros(len(rows), np.int16)
    mt = np.full(len(rows), np.nan)
    files, inv = np.unique(raw, return_inverse=True)
    for k, path in enumerate(files):
        sel = np.nonzero(inv == k)[0]
        with h5py.File(path, "r") as r:
            h = r[f"hasAdditionalTrk_{D}"][:]
            P, Ee, F = r[f"{D}_trkGSF_ptMode"], r[f"{D}_trkGSF_etaMode"], r[f"{D}_trkGSF_phiMode"]
            if select in ("aaxis", "pairaxis"):
                se, sp = r[f"SC_eta_{D}"][:], r[f"SC_phi_{D}"][:]
                ae, ap, aev = r["A_eta"][:], r["A_phi"][:], r["A_event_idx"][:].astype(np.int64)
            for i in sel:
                o = oraw[i]
                has[i] = h[o]
                pt = np.asarray(P[o], np.float64); ng[i] = len(pt)
                if len(pt) < 2:
                    continue
                et, ph = np.asarray(Ee[o], np.float64), np.asarray(F[o], np.float64)
                order = None
                if select in ("aaxis", "pairaxis"):
                    cand = np.nonzero(aev == ev[i])[0]     # A of this event; take the one closest to the SC
                    if cand.size == 0:
                        continue
                    a = cand[np.argmin(_dr(se[o], sp[o], ae[cand], ap[cand]))]
                    if select == "aaxis":
                        order = np.argsort(_dr(et, ph, ae[a], ap[a]))
                    else:
                        order = list(best_pair_axis(pt, et, ph, ae[a], ap[a]))
                mt[i] = pair_mass(pt, et, ph, order)
        if (k + 1) % 300 == 0:
            print(f"  [tracks] {k + 1}/{len(files)} files", flush=True)
    return has, ng, mt


def q(v):
    return [float(x) for x in np.percentile(v, [16, 50, 84])] if len(v) else [np.nan] * 3


def save(out, name):
    for ext in (".png", ".eps"):
        plt.savefig(os.path.join(out, name + ext), bbox_inches="tight")
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="dr0p2v2_bcefix_lamold_vloss_v1")
    ap.add_argument("--run", default="cross_pt50_ee_es")
    ap.add_argument("--eval-compact-dir", default="compact_dr0p2v2_eval")
    ap.add_argument("--sample", default="haa", choices=("haa", "gun"))
    ap.add_argument("--pair-select", default="ptmode", choices=("ptmode", "aaxis", "pairaxis"))
    a = ap.parse_args()
    sfx = "" if a.pair_select == "ptmode" else "_" + a.pair_select
    det = "eb" if "_eb" in a.run else "ee"
    comp = f"{M.BASE}/{a.eval_compact_dir}/eval_{det}.h5"
    d = f"{M.BASE}/runs/{a.campaign}_eval/{a.run}"
    out = os.path.join(d, "inspect_track_mass"); os.makedirs(out, exist_ok=True)
    z = np.load(f"{d}/eval_predictions.npz", allow_pickle=True)
    sid = M._str(z["sample_id"]); pt, am, mp = z["pt"], z["a_mass"], z["m_pred"]
    oidx = M.loader_order(comp)
    rows_eval = np.nonzero(sid == a.sample)[0]
    cache = os.path.join(out, f"track_mass_{a.sample}{sfx}.npz")
    if os.path.exists(cache):
        c = np.load(cache); has, ng, mt = c["has"], c["ng"], c["mt"]
    else:
        has, ng, mt = track_info(comp, det, oidx[rows_eval], a.pair_select)
        np.savez(cache, has=has, ng=ng, mt=mt)
    am_s, mp_s, pt_s = am[rows_eval], mp[rows_eval], pt[rows_eval]
    nom = M.nominal_point(am_s) if a.sample == "haa" else am_s
    use = (has == 1) & (ng >= 2)
    lab = "H→AA" if a.sample == "haa" else "particle gun"
    print(f"[{a.run}] {lab}: {len(rows_eval)} objects, hasAdd=1: {int((has == 1).sum())}, "
          f"hasAdd=1 & nGSF>=2: {int(use.sum())} (nGSF==2: {int((use & (ng == 2)).sum())}, "
          f">=3: {int((use & (ng >= 3)).sum())})", flush=True)

    # summary per mass point
    summ = {"n_all": int(len(rows_eval)), "n_hasadd": int((has == 1).sum()), "n_used": int(use.sum()), "points": []}
    for m, _ in POINTS:
        row = {"m_A": m}
        for tag, sel in (("all", use), ("ngsf2", use & (ng == 2)), ("ngsf3p", use & (ng >= 3))):
            s = sel & (nom == m) if a.sample == "haa" else sel & (np.abs(am_s - m) < 0.15 * m)
            row[tag] = {"n": int(s.sum()), "m_pred_q16_50_84": q(mp_s[s]), "m_track_q16_50_84": q(mt[s]),
                        "mae_pred": float(np.mean(np.abs(mp_s[s] - am_s[s]))) if s.any() else np.nan,
                        "mae_track": float(np.mean(np.abs(mt[s] - am_s[s]))) if s.any() else np.nan}
        summ["points"].append(row)
        r = row["all"]
        print(f"  m_A={m:g}: n={r['n']}  m_pred median {r['m_pred_q16_50_84'][1]:.2f} "
              f"[{r['m_pred_q16_50_84'][0]:.2f},{r['m_pred_q16_50_84'][2]:.2f}] MAE {r['mae_pred']:.2f} | "
              f"m_track median {r['m_track_q16_50_84'][1]:.2f} [{r['m_track_q16_50_84'][0]:.2f},"
              f"{r['m_track_q16_50_84'][2]:.2f}] MAE {r['mae_track']:.2f}", flush=True)
    with open(os.path.join(out, f"track_mass_summary_{a.sample}{sfx}.json"), "w") as fh:
        json.dump(summ, fh, indent=1)

    # 1. distributions per mass point
    for logx in (False, True):
        fig, axes = plt.subplots(1, len(POINTS), figsize=(5 * len(POINTS), 4.8))
        for ax, (m, col) in zip(axes, POINTS):
            s = use & ((nom == m) if a.sample == "haa" else (np.abs(am_s - m) < 0.15 * m))
            hi = max(4 * m, 3.0)
            bins = np.geomspace(0.01, 60, 60) if logx else np.linspace(0, hi, 50)
            ax.hist(np.clip(mp_s[s], bins[0], bins[-1]), bins, histtype="step", lw=2, color="black",
                    density=True, label="regression $m_{pred}$")
            ax.hist(np.clip(mt[s], bins[0], bins[-1]), bins, histtype="step", lw=2, color=col,
                    density=True, label="GSF pair $m_{trk}$")
            ax.axvline(m, color="red", ls="--", lw=1)
            if logx:
                ax.set_xscale("log")
            ax.set_xlabel("mass [GeV]"); ax.set_title(f"{lab} $m_A$={m:g} GeV (n={int(s.sum())})", fontsize=12)
            ax.legend(fontsize=9)
        axes[0].set_ylabel("normalised")
        fig.suptitle(f"{a.campaign}/{a.run}: hasAdditionalTrk=1, nGSF≥2, "
                     + {"ptmode": "two highest-ptMode GSF", "aaxis": "two GSF closest to gen A axis",
                        "pairaxis": "GSF pair with sum closest to gen A axis"}[a.pair_select]
                     + " (Mode kinematics)",
                     fontsize=12)
        fig.tight_layout(rect=(0, 0, 1, 0.94))
        save(out, f"mass_dist_by_point{'_log' if logx else ''}_{a.sample}{sfx}")

    # 2. response vs mass point
    plt.figure(figsize=(8.5, 6))
    xs = [r["m_A"] for r in summ["points"]]
    for key, tag, col, mk, dx in (("m_pred_q16_50_84", "regression $m_{pred}$", "black", "o", 0.97),
                                  ("m_track_q16_50_84", "GSF pair $m_{trk}$", "tab:red", "s", 1.03)):
        qq = np.array([r["all"][key] for r in summ["points"]]) / np.array(xs)[:, None]
        plt.errorbar(np.array(xs) * dx, qq[:, 1], yerr=[qq[:, 1] - qq[:, 0], qq[:, 2] - qq[:, 1]],
                     marker=mk, ms=7, lw=1.5, capsize=3, color=col, label=tag + " (median, 16-84%)")
    plt.axhline(1, color="gray", ls="--"); plt.xscale("log"); plt.yscale("log")
    plt.xlabel("true $m_A$ [GeV]"); plt.ylabel("m / true $m_A$"); plt.grid(True, which="both", alpha=0.3)
    plt.legend(title=f"{a.run}, {lab}, hasAdd=1 & nGSF≥2"); cms_label()
    save(out, f"response_vs_mass_{a.sample}{sfx}")

    # 3. 2D
    plt.figure(figsize=(7, 6))
    b = np.geomspace(0.01, 60, 70)
    plt.hist2d(np.clip(mt[use], b[0], b[-1]), np.clip(mp_s[use], b[0], b[-1]), bins=[b, b], norm=LogNorm(), cmap="viridis")
    plt.plot([0.01, 60], [0.01, 60], "r--", lw=1)
    plt.xscale("log"); plt.yscale("log"); plt.colorbar(label="objects")
    plt.xlabel("GSF pair $m_{trk}$ [GeV]"); plt.ylabel("regression $m_{pred}$ [GeV]")
    plt.title(f"{a.run}, {lab}, hasAdd=1 & nGSF≥2", fontsize=11); cms_label()
    save(out, f"mpred_vs_mtrack_2d_{a.sample}{sfx}")
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
