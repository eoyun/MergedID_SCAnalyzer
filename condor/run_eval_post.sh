#!/usr/bin/env bash
# Condor (CPU): eval workflow steps 2-3 for ONE evaluated run, from its eval_predictions.npz.
#   arguments = "<eval_compact_dir> <campaign> <run> <type: multitask|massreg>"
#   multitask: make_dr_report.py (--thr-min-et 0 and 50) -> report/, report_thrET50/, diagnostics/
#              + regen_gunheavy_eval_hmass.py H250/H750/H2000 (png + eps)
#   massreg:   regen_gunheavy_eval_hmass.py H250/H750/H2000 only
# Inputs are copied to a local mirror (EVAL_BASE) with xrdcp; outputs go back to
# runs/<campaign>_eval/<run>/ with xrdcp (no EOS FUSE writes from the worker).
set -eo pipefail
echo "[host] $(hostname)  [args] $*"
cdir="$1"; camp="$2"; run="$3"; kind="$4"
[[ -z "$kind" ]] && { echo "usage: <eval_compact_dir> <campaign> <run> <multitask|massreg>" >&2; exit 2; }
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh; set -u
scratch="${_CONDOR_SCRATCH_DIR:-$PWD}"; export TMPDIR="$scratch" HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR="$scratch/mpl"
X="root://eosuser.cern.ch/"; E=/eos/user/y/yeo/4l
L="$scratch/base"; export EVAL_BASE="$L"
det=ee; [[ "$run" == *_eb* ]] && det=eb
mkdir -p "$L/$cdir" "$L/runs/${camp}_eval/$run" "$L/runs/$camp/$run"
xrdcp -f "$X$E/$cdir/eval_${det}.h5" "$L/$cdir/"
xrdcp -f "$X$E/$cdir/eval_${det}_adr.npy" "$L/$cdir/"
xrdcp -f "$X$E/runs/${camp}_eval/$run/eval_predictions.npz" "$L/runs/${camp}_eval/$run/"
D="$L/runs/${camp}_eval/$run"
if [[ "$kind" == "multitask" ]]; then
  for w in 2p5 05 10; do xrdcp -f "$X$E/runs/$camp/$run/efficiency_vs_pt_test_bkg${w}_unw.json" "$L/runs/$camp/$run/" || echo "[warn] no test json $w"; done
  for t in 0 50; do
    python3 make_dr_report.py --campaign "$camp" --eval-compact-dir "$cdir" --thr-min-et $t \
        --mass-split 10 --vs-mass --collapse "$run"
  done
  python3 make_dr_report.py --campaign "$camp" --eval-compact-dir "$cdir" --thr-mode etbin \
      --mass-split 10 --vs-mass --collapse "$run"
fi
for h in 250 750 2000; do for e in "" "--eps"; do
  python3 regen_gunheavy_eval_hmass.py --compact-dir "$cdir" --hmass $h $e "$D"
done; done
# run-level H->AA predicted-mass distribution (fixed axes), png (+eps for massreg, as eval_massreg writes)
python3 - "$D" "$kind" <<'PY2'
import sys, numpy as np, eval_gunheavy as E
d, kind = sys.argv[1:]
z = np.load(d + "/eval_predictions.npz", allow_pickle=True)
sid = np.array([s.decode() if isinstance(s, bytes) else str(s) for s in z["sample_id"]])
h = sid == "haa"
for ext in ([".png"] if kind == "multitask" else [".png", ".eps"]):
    E.PLOT_EXT = ext
    E.plot_signal_pred_1d(d, z["a_mass"][h], z["m_pred"][h], "")
PY2
for f in "$D"/mass_pred_dist_signal.*; do xrdcp -f -p "$f" "$X$E/runs/${camp}_eval/$run/$(basename "$f")"; done
rm -f "$D/eval_predictions.npz"
for sub in report report_thrET50 report_thrETbin diagnostics H250 H750 H2000; do
  [[ -d "$D/$sub" ]] || continue
  for f in "$D/$sub"/*; do
    ok=0; for a in 1 2 3; do xrdcp -f -p "$f" "$X$E/runs/${camp}_eval/$run/$sub/$(basename "$f")" && { ok=1; break; }; sleep 15; done
    [[ $ok == 1 ]] || { echo "[xrdcp] FAILED $f" >&2; exit 65; }
  done
  echo "[stage-out] $sub: $(ls "$D/$sub" | wc -l) files"
done
echo "=========== [$(date)] DONE post-eval ${camp}/${run} ==========="
