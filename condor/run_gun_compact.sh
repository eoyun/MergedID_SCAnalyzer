#!/usr/bin/env bash
# Condor: one compact for a gun-style campaign.
#   arguments = "<weights_tag> <compact_dir> <out_name> <det>"
#   training: "dr0p2_pt50 compact_dr0p2_pt50 dr0p2 eb"  (weights/categories_<weights_tag>/<camp>_all)
# The weight file is weights/categories_<weights_tag>/<camp>_all/category_weights.h5,
# where <camp> = <out_name>. Output: /eos/.../<compact_dir>/<out_name>_<det>.h5
set -eo pipefail
echo "[host] $(hostname)  [args] $*"
wtag="$1"; cdir="$2"; name="$3"; det="$4"
[[ -z "$det" ]] && { echo "usage: <weights_tag> <compact_dir> <out_name> <det>" >&2; exit 2; }
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh; set -u
command -v xrdcp >/dev/null 2>&1 || { echo "[fatal] no xrdcp" >&2; exit 66; }
scratch="${_CONDOR_SCRATCH_DIR:-$PWD}"; export TMPDIR="$scratch" HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR="$scratch/mpl"
WEOS="/eos/user/y/yeo/4l/weights/categories_${wtag}/${name}_all/category_weights.h5"
CEOS="/eos/user/y/yeo/4l/${cdir}/${name}_${det}.h5"
wlocal="$scratch/category_weights.h5"; clocal="$scratch/${name}_${det}.h5"
xrdcp -f "root://eosuser.cern.ch/${WEOS}" "$wlocal"
wk=8; [[ "$det" == "ee" ]] && wk=4      # fewer workers for ee (ES planes) to bound memory
echo "=========== [$(date)] compact ${name} ${det} (workers=$wk) ==========="
python3 build_compact_dataset_gun.py --weight-h5 "$wlocal" --detector "$det" \
    --track-types "Lost,PF,GSF" --output-path "$clocal" --workers $wk
xrdcp -f -p "$clocal" "root://eosuser.cern.ch/${CEOS}"
echo "=========== [$(date)] DONE -> ${CEOS} ==========="
