#!/usr/bin/env bash
# Condor: category weights for one gun-style campaign and one pt_min.
#   arguments = "<data_subdir> <signal_dir> <campaign> <pt_min>"
#   e.g. "MiniAOD_dr0p2 particlegun dr0p2 50"
#   signal=<signal_dir>, background=W,Z; pT = per-object reco SC ET.
set -eo pipefail
echo "[host] $(hostname)  [args] $*"
data="$1"; sigdir="$2"; camp="$3"; ptmin="$4"
[[ -z "$ptmin" ]] && { echo "usage: <data_subdir> <signal_dir> <campaign> <pt_min>" >&2; exit 2; }
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh; set -u
command -v xrdcp >/dev/null 2>&1 || { echo "[fatal] no xrdcp" >&2; exit 66; }
scratch="${_CONDOR_SCRATCH_DIR:-$PWD}"; export TMPDIR="$scratch" HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR="$scratch/mpl"
WEOS="/eos/user/y/yeo/4l/weights/categories_${camp}_pt${ptmin}/${camp}_all/category_weights.h5"
wlocal="$scratch/category_weights.h5"
echo "=========== [$(date)] ${camp} weights (${data}/${sigdir} vs W,Z) pt>=${ptmin} ==========="
python3 build_category_weights_gun.py --input-dir "/eos/user/y/yeo/4l/data/${data}" --output-path "$wlocal" \
    --pt-min "$ptmin" --signal-dir "$sigdir" --workers 16
xrdcp -f -p "$wlocal" "root://eosuser.cern.ch/${WEOS}"
echo "=========== [$(date)] DONE ${camp} weights pt>=${ptmin} -> ${WEOS} ==========="
