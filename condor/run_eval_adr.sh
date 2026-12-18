#!/usr/bin/env bash
# Condor CPU: gen-dR caches <eval_compact_dir>/eval_{eb,ee}_adr.npy for a new eval compact
# (read by make_dr_report / run_eval_post.sh). The compact is copied locally with xrdcp;
# raw files are read through the EOS mount (h5py); the cache goes back with xrdcp.
#   arguments = "<eval_compact_dir>"
set -eo pipefail
echo "[host] $(hostname)  [args] $*"
cdir="$1"; [[ -z "$cdir" ]] && { echo "usage: <eval_compact_dir>" >&2; exit 2; }
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh; set -u
scratch="${_CONDOR_SCRATCH_DIR:-$PWD}"; export TMPDIR="$scratch" HDF5_USE_FILE_LOCKING=FALSE MPLCONFIGDIR="$scratch/mpl"
X="root://eosuser.cern.ch/"; E="/eos/user/y/yeo/4l"
for det in eb ee; do
  xrdcp -f "$X$E/$cdir/eval_${det}.h5" "$scratch/eval_${det}.h5"
  python3 -c "import make_dr_report as M; M.build_adr('$scratch/eval_${det}.h5', '$det', '$scratch/eval_${det}_adr.npy')"
  xrdcp -f -p "$scratch/eval_${det}_adr.npy" "$X$E/$cdir/eval_${det}_adr.npy"
  rm -f "$scratch/eval_${det}.h5"
done
echo "=========== [$(date)] DONE adr caches -> $cdir ==========="
