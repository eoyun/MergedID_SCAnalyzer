#!/usr/bin/env bash
# Condor: shared 3-class 20 GeV eval compacts (eb + ee) for a gun-style campaign.
#   arguments = "<data_subdir> <signal_dir> <eval_compact_dir>"
#   e.g. "MiniAOD_dr0p2 particlegun compact_dr0p2_eval" -> <eval_compact_dir>/eval_{eb,ee}.h5
set -eo pipefail
echo "[host] $(hostname)  [args] $*"
data="$1"; sigdir="$2"; cdir="$3"
[[ -z "$cdir" ]] && { echo "usage: <data_subdir> <signal_dir> <eval_compact_dir>" >&2; exit 2; }
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh; set -u
command -v xrdcp >/dev/null 2>&1 || { echo "[fatal] no xrdcp" >&2; exit 66; }
scratch="${_CONDOR_SCRATCH_DIR:-$PWD}"; export TMPDIR="$scratch" HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR="$scratch/mpl"
sel="$scratch/eval_sel.h5"
python3 build_category_weights_gun_eval.py --input-dir "/eos/user/y/yeo/4l/data/${data}" \
    --signal-dir "$sigdir" --output-path "$sel" --pt-min 20 --workers 16
for det in eb ee; do
  c="$scratch/eval_${det}.h5"
  wk=8; [[ "$det" == "ee" ]] && wk=4
  python3 build_compact_dataset_gun.py --weight-h5 "$sel" --detector "$det" \
      --track-types "Lost,PF,GSF" --output-path "$c" --workers $wk
  xrdcp -f -p "$c" "root://eosuser.cern.ch//eos/user/y/yeo/4l/${cdir}/eval_${det}.h5"
  rm -f "$c"
done
echo "=========== [$(date)] DONE eval compacts -> ${cdir} ==========="
