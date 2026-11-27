#!/usr/bin/env bash
# Condor: evaluate one MASS-REGRESSION-ONLY run (eval_massreg.py) on a 3-class eval compact.
#   arguments = "<eval_compact_dir> <campaign> <det> <no_es:0|1> <run>"
#   e.g. "compact_dr0p2_eval dr0p2_v1 ee 1 cross_pt50_ee_noes"
#   reads runs/<campaign>/<run>/{best_model.pt,history.json}, writes runs/<campaign>_eval/<run>/
# IMAGE_TILE_SIZE is taken from the job environment (set it in the .sub for 48x48 data).
set -eo pipefail
echo "[host] $(hostname)  [args] $*"
cdir="$1"; camp="$2"; det="$3"; noes="$4"; run="$5"
[[ -z "$run" ]] && { echo "usage: <eval_compact_dir> <campaign> <det> <no_es> <run>" >&2; exit 2; }
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh; set -u
command -v xrdcp >/dev/null 2>&1 || { echo "[fatal] no xrdcp" >&2; exit 66; }
scratch="${_CONDOR_SCRATCH_DIR:-$PWD}"; export TMPDIR="$scratch" HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR="$scratch/mpl"
clocal="$scratch/eval_${det}.h5"
xrdcp -f "root://eosuser.cern.ch//eos/user/y/yeo/4l/${cdir}/eval_${det}.h5" "$clocal"
rundir="$scratch/rundir"; mkdir -p "$rundir"
R="/eos/user/y/yeo/4l/runs/${camp}/${run}"
xrdcp -f "root://eosuser.cern.ch/${R}/best_model.pt" "$rundir/best_model.pt"
xrdcp -f "root://eosuser.cern.ch/${R}/history.json" "$rundir/history.json" || echo "[warn] no history.json"
out="$scratch/evalout"; mkdir -p "$out"
esflag=""; [[ "$noes" == "1" ]] && esflag="--no-es"
python3 -c "import torch;print('[gpu]',torch.cuda.is_available())" || true
python3 eval_massreg.py --detector "$det" --compact "$clocal" --run-dir "$rundir" \
    --output-dir "$out" $esflag --track-types "Lost,PF,GSF" --batch-size 64 --num-workers 8
EOUT="/eos/user/y/yeo/4l/runs/${camp}_eval/${run}"
for f in "$out"/*; do [[ -f "$f" ]] && xrdcp -f -p "$f" "root://eosuser.cern.ch/${EOUT}/$(basename "$f")"; done
echo "=========== [$(date)] DONE eval ${run} -> ${EOUT} ==========="
