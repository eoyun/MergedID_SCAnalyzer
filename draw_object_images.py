#!/usr/bin/env python3
"""Draw input images of selected eval objects (calo 32x32 energy map + track positions).

Selection (particle gun by default): ET in [et_min, et_max) AND (gen dR in [dr_min, dr_max)
OR true m_A in [m_min, m_max)). Up to --n objects are drawn (random, fixed seed), sorted by
classifier score (lowest first), 25 per page. Panel text: m_A, dR, ET, score, PASS/FAIL at the
WP threshold (bkg fake rate --wp %, threshold from background with ET >= 50), and the
supercluster eta / phi read from the raw file (SC_eta_EB/EE, SC_phi_EB/EE).

Usage:
  draw_object_images.py --campaign dr0p2_mptflat_v1 --run cross_pt50_eb \
      --et-min 70 --et-max 100 --dr-min 0.08 --dr-max 0.12 --m-min 25 --m-max 50 --n 100
Output: runs/<campaign>_eval/<run>/inspect_<tag>/objects_pXX.png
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--campaign", required=True); ap.add_argument("--run", required=True)
    ap.add_argument("--eval-compact-dir", default="compact_dr0p2_eval")
    ap.add_argument("--sample", default="gun", choices=("gun", "haa", "background"))
    ap.add_argument("--et-min", type=float, default=70); ap.add_argument("--et-max", type=float, default=100)
    ap.add_argument("--dr-min", type=float, default=0.08); ap.add_argument("--dr-max", type=float, default=0.12)
    ap.add_argument("--m-min", type=float, default=25); ap.add_argument("--m-max", type=float, default=50)
    ap.add_argument("--n", type=int, default=100); ap.add_argument("--wp", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--single", action="store_true",
                    help="one canvas per object -> <out>/single/obj_NNN.png (same selection/order)")
    a = ap.parse_args()

    det = "eb" if "_eb" in a.run else "ee"
    comp = f"{M.BASE}/{a.eval_compact_dir}/eval_{det}.h5"
    d = f"{M.BASE}/runs/{a.campaign}_eval/{a.run}"
    z = np.load(f"{d}/eval_predictions.npz", allow_pickle=True)
    sid = M._str(z["sample_id"]); score, pt, am = z["score"], z["pt"], z["a_mass"]
    oidx = M.loader_order(comp)
    adr = M.build_adr(comp, det, comp.replace(".h5", "_adr.npy"))[oidx]
    thr = np.quantile(score[(sid == "background") & (pt >= 50)], 1.0 - a.wp / 100.0)
    sel = (sid == a.sample) & (pt >= a.et_min) & (pt < a.et_max) & (
        ((adr >= a.dr_min) & (adr < a.dr_max)) | ((am >= a.m_min) & (am < a.m_max)))
    rows = np.nonzero(sel)[0]
    if len(rows) > a.n:
        rows = np.random.default_rng(a.seed).choice(rows, a.n, replace=False)
    rows = rows[np.argsort(score[rows])]
    print(f"[select] {int(sel.sum())} objects, drawing {len(rows)}; WP{a.wp:g} thr={thr:.3f}; "
          f"eff in selection {(score[sel] >= thr).mean():.3f}", flush=True)

    tag = (f"ET{a.et_min:g}-{a.et_max:g}_dR{a.dr_min:g}-{a.dr_max:g}_or_mA{a.m_min:g}-{a.m_max:g}"
           .replace(".", "p"))
    out = f"{d}/inspect_{tag}"
    os.makedirs(out, exist_ok=True)
    calo_key = "SC_energy" if det == "eb" else "EE_seed_energy"
    eta_k, phi_k = ("SC_eta_EB", "SC_phi_EB") if det == "eb" else ("SC_eta_EE", "SC_phi_EE")
    with h5py.File(comp, "r") as f:
        raw_files = f["raw_file"][:]; raw_obj = f["object_idx"][:]
    sc_eta, sc_phi = {}, {}
    for r in rows:                                   # SC eta/phi from the raw file of each object
        ci = int(oidx[r])
        rf = raw_files[ci].decode() if isinstance(raw_files[ci], bytes) else str(raw_files[ci])
        with h5py.File(rf, "r") as rh:
            sc_eta[r] = float(rh[eta_k][int(raw_obj[ci])]); sc_phi[r] = float(rh[phi_k][int(raw_obj[ci])])
    def draw_panel(ax, f, r, title_fs=11):
        ci = int(oidx[r])                     # compact row
        img = np.clip(f[calo_key][ci].astype(np.float32), 0, None)
        im = ax.imshow(np.where(img > 0, img, np.nan), origin="lower", cmap="viridis",
                       norm=LogNorm(vmin=max(img[img > 0].min(), 1e-2) if (img > 0).any() else 1e-2,
                                    vmax=max(img.max(), 1e-1)))
        for t, (mk, col) in TRACK_STYLE.items():
            idx = np.asarray(f[f"{det.upper()}_track_pt_{t}_idx"][ci], dtype=np.int64)
            val = np.asarray(f[f"{det.upper()}_track_pt_{t}_val"][ci], dtype=np.float32)
            if idx.size:   # tracks live on a 512 grid, the calo map is 32x32
                ax.scatter((idx % 512) / 16.0 - 0.5, (idx // 512) / 16.0 - 0.5,
                           s=20 + 60 * np.log1p(val) / 5, marker=mk, c=col, linewidths=1.2, label=t)
        ok = score[r] >= thr
        ax.set_title(f"$m_A$={am[r]:.1f} ΔR={adr[r]:.3f} $E_T$={pt[r]:.0f}\n"
                     f"η={sc_eta[r]:+.3f} φ={sc_phi[r]:+.3f}\n"
                     f"score={score[r]:.3f} {'PASS' if ok else 'FAIL'}",
                     fontsize=title_fs, color=("green" if ok else "red"))
        ax.set_xlim(-0.5, 31.5); ax.set_ylim(-0.5, 31.5); ax.axis("on")
        ax.set_xticks([]); ax.set_yticks([])
        return im

    if a.single:
        sdir = f"{out}/single"
        os.makedirs(sdir, exist_ok=True)
        with h5py.File(comp, "r") as f:
            for k, r in enumerate(rows):
                fig, ax = plt.subplots(figsize=(7, 7.4))
                im = draw_panel(ax, f, r, title_fs=14)
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, label="cell energy [GeV]")
                h, l = ax.get_legend_handles_labels()
                if h:
                    ax.legend(h, l, loc="upper right", fontsize=10, title="tracks", title_fontsize=10)
                fig.suptitle(f"{a.campaign}/{a.run}  {a.sample}  #{k + 1:03d}  (WP {a.wp:g}%, thr {thr:.3f})",
                             fontsize=10)
                fig.tight_layout()
                fig.savefig(f"{sdir}/obj_{k + 1:03d}.png", dpi=100); plt.close(fig)
        print(f"[done] {sdir} ({len(rows)} files)", flush=True)
        return
    with h5py.File(comp, "r") as f:
        for page, start in enumerate(range(0, len(rows), 25)):
            chunk = rows[start:start + 25]
            fig, axes = plt.subplots(5, 5, figsize=(20, 23))
            for ax in axes.ravel():
                ax.axis("off")
            for ax, r in zip(axes.ravel(), chunk):
                ci = int(oidx[r])                     # compact row
                img = np.clip(f[calo_key][ci].astype(np.float32), 0, None)
                ax.imshow(np.where(img > 0, img, np.nan), origin="lower", cmap="viridis",
                          norm=LogNorm(vmin=max(img[img > 0].min(), 1e-2) if (img > 0).any() else 1e-2,
                                       vmax=max(img.max(), 1e-1)))
                for t, (mk, col) in TRACK_STYLE.items():
                    idx = np.asarray(f[f"{det.upper()}_track_pt_{t}_idx"][ci], dtype=np.int64)
                    val = np.asarray(f[f"{det.upper()}_track_pt_{t}_val"][ci], dtype=np.float32)
                    if idx.size:   # tracks live on a 512 grid, the calo map is 32x32
                        ax.scatter((idx % 512) / 16.0 - 0.5, (idx // 512) / 16.0 - 0.5,
                                   s=20 + 60 * np.log1p(val) / 5, marker=mk, c=col, linewidths=1.2,
                                   label=t)
                ok = score[r] >= thr
                ax.set_title(f"$m_A$={am[r]:.1f} ΔR={adr[r]:.3f} $E_T$={pt[r]:.0f}\n"
                             f"η={sc_eta[r]:+.3f} φ={sc_phi[r]:+.3f}\n"
                             f"score={score[r]:.3f} {'PASS' if ok else 'FAIL'}",
                             fontsize=11, color=("green" if ok else "red"))
                ax.set_xlim(-0.5, 31.5); ax.set_ylim(-0.5, 31.5); ax.axis("on")
                ax.set_xticks([]); ax.set_yticks([])
            h, l = axes.ravel()[0].get_legend_handles_labels()
            if h:
                fig.legend(h, l, loc="lower center", ncol=3, fontsize=14, title="tracks (size ~ log pT)")
            fig.suptitle(f"{a.campaign}/{a.run}  {a.sample}  {tag}  (WP {a.wp:g}%, thr {thr:.3f})", fontsize=15)
            fig.tight_layout(rect=(0, 0.03, 1, 0.97), h_pad=3.0)
            fig.savefig(f"{out}/objects_p{page + 1:02d}.png", dpi=80); plt.close(fig)
    print(f"[done] {out}", flush=True)


if __name__ == "__main__":
    main()
