# Eval workflow (gun campaigns: dr0p2_*, massreg_*)

One fixed set of eval plots per trained run. Every run of the same type gets exactly the same
files; check parity against the reference run before reporting (step 4).

Eval sample: 3-class 20 GeV inclusive compact `compact_dr0p2_eval/eval_{eb,ee}.h5`
(gun = particlegun, haa = H->AA signal with H = 250 / 750 / 2000 GeV, background = W/Z).
All H->AA objects in dr0p2 have gen dR <= 0.2.

Run types:
- **multitask**: classifier + mass regression (`train_multitask_cross_gun.py`): dr0p2_v1, dr0p2_mflat_v1, dr0p2_mptflat_v1
- **massreg**: mass regression only (`train_massreg_cross_gun.py`): massreg_dr0p2_v1, massreg_dc_dr0p2_v1
  (no classifier score, so only the mass plots of the set exist)

## Steps

| step | what | multitask | massreg | where it runs |
|---|---|---|---|---|
| 1 | score the eval compact | `condor/run_gun_eval.sh` -> `eval_gunheavy.py` | `condor/run_massreg_eval.sh` -> `eval_massreg.py` | Condor GPU |
| 2 | WP / dR / mass reports | `make_dr_report.py --mass-split 10 --vs-mass --collapse`, with `--thr-min-et 0` and `--thr-min-et 50` | – | Condor CPU (`condor/eval_post.sub`) |
| 3 | H-mass subsets | `regen_gunheavy_eval_hmass.py --compact-dir compact_dr0p2_eval --hmass {250,750,2000}`, png and `--eps` | same command | Condor CPU (same job) |
| 4 | parity check | `comm` of file lists vs the reference run of the same type, for every folder | same | login |

Condor txt line format (step 1): `<eval_compact_dir> <campaign> <det> <no_es 0|1> <run>`.
Steps 2-3 run as one CPU job per run: `condor/run_eval_post.sh`, txt line
`<eval_compact_dir> <campaign> <run> <multitask|massreg>`; inputs are copied to a local mirror
(`EVAL_BASE`) and the output folders are copied back to EOS with xrdcp.
Raise the job priority of eval jobs (`condor_prio -p 10`) so they take the slot of a finishing
training job first.

## Output set: `runs/<campaign>_eval/<run>/`

### multitask (reference: dr0p2_v1_eval/cross_pt50_ee_es)
| folder | files | code |
|---|---|---|
| `./` | `eff_fake_9curve_20GeV`, `mass_pred_vs_true_linear_gun` (0-60), `_0to10`, `_0to5`, `mass_pred_dist_signal`, `score_distribution_3class`, `roc_log`, `roc_linear`, `training_history`, `eval_summary.json`, `eval_predictions.npz` | eval_gunheavy.py |
| `report/`, `report_thrET50/` | `eff_vs_pt_bkg{2p5,05,10}` (+`_msplit10`), `eff_vs_pt_by_{mass,dr}_{gun,signal}_bkg*`, `eff_vs_dr_bkg*` (+`_msplit10`), `eff_vs_mass_allWP`, `eff_vs_mass_bkg*`, `eff_et_vs_mass_bkg*`, `et_vs_mass_counts`, `collapse_dr_by_{mass,et}_bkg*`, `eff_fake_9curve_20GeV`, `mass_pred_vs_true_linear_gun_{0to55,0to10}`, `mass_pred_dist_signal_dR0p2` (png + eps) | make_dr_report.py |
| `report_thrETbin/` | same files as `report/`, threshold per ET bin (background fake rate = WP in every ET bin; `--thr-mode etbin`) | make_dr_report.py |
| `diagnostics/` | `gun_eff_threshold_comparison_bkg*` (training test vs eval, two thresholds) | make_dr_report.py |
| `H250/`, `H750/`, `H2000/` | `eff_fake_9curve_20GeV`, `mass_pred_dist_signal`, `score_distribution_3class`, `roc_log`, `roc_linear`, `eff_vs_dr_bkg{2p5,05,10}` (thr from all bkg) and `eff_vs_dr_bkg*_thrET50` (thr from bkg ET>=50) (H->AA = that H mass only; gun / bkg unchanged) | regen_gunheavy_eval_hmass.py |

### massreg (reference: massreg_dr0p2_v1_eval/cross_pt50_ee_es)
| folder | files | code |
|---|---|---|
| `./` | `mass_pred_vs_true_linear_gun` (0-60), `_0to55`, `_0to10`, `_0to5`, `mass_pred_dist_signal`, `training_history`, `eval_summary.json` (MAE gun / haa, H->AA per-point median / bias / resolution), `eval_predictions.npz` (no score) (png + eps) | eval_massreg.py |
| `H250/`, `H750/`, `H2000/` | `mass_pred_dist_signal` | regen_gunheavy_eval_hmass.py |

## Run list (dr0p2, 3 configs each: eb, ee_es, ee_noes)
| campaign | type | notes |
|---|---|---|
| dr0p2_v1 | multitask | pT-balanced weights |
| dr0p2_mflat_v1 | multitask | flat in log m_A per pT bin; ee_noes best model has a broken mass head (val-AUC selection) |
| dr0p2_mptflat_v1 | multitask | flat in pT and log(m_A/pT) |
| massreg_dr0p2_v1 | massreg | log m_A target |
| massreg_dc_dr0p2_v1 | massreg | asinh target; runs `<cfg>_{asinh,dc1,dc2,dc3}` (domain continuation -1/-2/-3 GeV) |
