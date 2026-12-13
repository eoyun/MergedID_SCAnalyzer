#!/usr/bin/env python3
"""Input images of particle gun and H->AA objects in the same (ET, gen dR) cell, side by side.

For every (ET slice) x (gen-dR slice) cell, up to --n objects per sample (random with fixed seed, PASS/FAIL
in the same ratio as in the cell),
sorted by classifier score (lowest first), 25 per page. Panel: calo 32x32 energy map (log colour)
+ track positions; title: m_A, dR, ET, eta, phi, score PASS/FAIL (bkg fake rate --wp %, threshold
from background ET >= 50), calo sum / ET and ES sum (EE with ES only).
SC eta from the cache <eval_compact_dir>/eval_{det}_sceta.npy (made by inspect_eta_{eb,ee}.py).

Output: runs/<campaign>_eval/<run>/inspect_cells/ET{lo}-{hi}_dR{lo}-{hi}/{gun,haa}_pXX.png
"""
import argparse
import os

import h5py
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LogNorm

import make_dr_report as M

TRACK_STYLE = {"GSF": ("o", "red"), "PF": ("x", "cyan"), "Lost": ("^", "magenta")}
ET_SLICES = [(50, 100), (100, 200), (200, 400), (400, 1000)]
DR_SLICES = [(0.0, 0.01), (0.01, 0.03), (0.03, 0.06), (0.06, 0.1), (0.1, 0.2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", default="dr0p2_mptflat_v1"); ap.add_argument("--run", default="cross_pt50_ee_es")
    ap.add_argument("--eval-compact-dir", default="compact_dr0p2_eval")
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--wp", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    det = "eb" if "_eb" in a.run else "ee"
    comp = f"{M.BASE}/{a.eval_compact_dir}/eval_{det}.h5"
    d = f"{M.BASE}/runs/{a.campaign}_eval/{a.run}"
    z = np.load(f"{d}/eval_predictions.npz", allow_pickle=True)
    sid = M._str(z["sample_id"]); score, pt, am = z["score"], z["pt"], z["a_mass"]
    oidx = M.loader_order(comp)
    adr = M.build_adr(comp, det, comp.replace(".h5", "_adr.npy"))[oidx]
    eta = np.load(comp.replace(".h5", "_sceta.npy"))[oidx]
    thr = np.quantile(score[(sid == "background") & (pt >= 50)], 1.0 - a.wp / 100.0)
    calo_key = "SC_energy" if det == "eb" else "EE_seed_energy"
    use_es = det == "ee" and "noes" not in a.run
    rng = np.random.default_rng(a.seed)

    with h5py.File(comp, "r") as f:
        for elo, ehi in ET_SLICES:
            for dlo, dhi in DR_SLICES:
                cell = (pt >= elo) & (pt < ehi) & (adr >= dlo) & (adr < dhi)
                tag = f"ET{elo:g}-{ehi:g}_dR{dlo:g}-{dhi:g}".replace(".", "p")
                out = f"{d}/inspect_cells/{tag}"
                os.makedirs(out, exist_ok=True)
                for samp in ("gun", "haa"):
                    sel = cell & (sid == samp)
                    rows = np.nonzero(sel)[0]
                    if len(rows) > a.n:   # stratified: drawn PASS/FAIL ratio = the cell's ratio
                        ok_r, bad_r = rows[score[rows] >= thr], rows[score[rows] < thr]
                        nb = int(round(a.n * len(bad_r) / len(rows)))
                        if len(bad_r) and nb == 0:
                            nb = 1
                        nb = min(nb, len(bad_r)); npass = min(a.n - nb, len(ok_r))
                        rows = np.concatenate([rng.choice(bad_r, nb, replace=False),
                                               rng.choice(ok_r, npass, replace=False)])
                    rows = rows[np.argsort(score[rows])]
                    eff = (score[sel] >= thr).mean() if sel.any() else float("nan")
                    print(f"[{tag}] {samp}: {int(sel.sum())} objects, eff {eff:.3f}, drawing {len(rows)}", flush=True)
                    for page, start in enumerate(range(0, len(rows), 25)):
                        chunk = rows[start:start + 25]
                        fig, axes = plt.subplots(5, 5, figsize=(20, 23))
                        for ax in axes.ravel():
                            ax.axis("off")
                        for ax, r in zip(axes.ravel(), chunk):
                            ci = int(oidx[r])
                            img = np.clip(f[calo_key][ci].astype(np.float32), 0, None)
                            ax.imshow(np.where(img > 0, img, np.nan), origin="lower", cmap="viridis",
                                      norm=LogNorm(vmin=max(img[img > 0].min(), 1e-2) if (img > 0).any() else 1e-2,
                                                   vmax=max(img.max(), 1e-1)))
                            for t, (mk, col) in TRACK_STYLE.items():
                                idx = np.asarray(f[f"{det.upper()}_track_pt_{t}_idx"][ci], dtype=np.int64)
                                val = np.asarray(f[f"{det.upper()}_track_pt_{t}_val"][ci], dtype=np.float32)
                                if idx.size:   # tracks on a 512 grid, calo map 32x32
                                    ax.scatter((idx % 512) / 16.0 - 0.5, (idx // 512) / 16.0 - 0.5,
                                               s=20 + 60 * np.log1p(val) / 5, marker=mk, c=col, linewidths=1.2, label=t)
                            extra = f"Σcalo/$E_T$={img.sum() / np.cosh(eta[r]) / pt[r]:.2f}"
                            if use_es:
                                es = sum(float(np.clip(f[k][ci], 0, None).sum())
                                         for k in ("ES_seed_plane1_energy", "ES_seed_plane2_energy"))
                                extra += f" ES={es * 1000:.1f} MeV"
                            ok = score[r] >= thr
                            ax.set_title(f"$m_A$={am[r]:.2f} ΔR={adr[r]:.3f} $E_T$={pt[r]:.0f}\n"
                                         f"η={eta[r]:+.3f} {extra}\n"
                                         f"score={score[r]:.3f} {'PASS' if ok else 'FAIL'}",
                                         fontsize=11, color=("green" if ok else "red"))
                            ax.set_xlim(-0.5, 31.5); ax.set_ylim(-0.5, 31.5); ax.axis("on")
                            ax.set_xticks([]); ax.set_yticks([])
                        h, l = axes.ravel()[0].get_legend_handles_labels()
                        if h:
                            fig.legend(h, l, loc="lower center", ncol=3, fontsize=14, title="tracks (size ~ log pT)")
                        lab = "particle gun" if samp == "gun" else "signal (H→AA)"
                        fig.suptitle(f"{a.campaign}/{a.run}  {lab}  {tag}  n={int(sel.sum())}  eff={eff:.3f}  "
                                     f"(WP {a.wp:g}%, thr {thr:.3f})", fontsize=15)
                        fig.tight_layout(rect=(0, 0.03, 1, 0.97), h_pad=3.0)
                        fig.savefig(f"{out}/{samp}_p{page + 1:02d}.png", dpi=80); plt.close(fig)
    print(f"[done] {d}/inspect_cells", flush=True)


if __name__ == "__main__":
    main()
