#!/usr/bin/env bash
# Condor (CPU) gate: wait until an EOS file exists (checked every 10 min, up to ~6.5 days).
#   arguments = "<eos path>"
p="$1"; echo "[host] $(hostname) waiting for $p"
set +u; source /cvmfs/sft.cern.ch/lcg/views/LCG_109_cuda/x86_64-el9-gcc13-opt/setup.sh >/dev/null 2>&1; set -u
for i in $(seq 1 930); do
  if xrdfs eosuser.cern.ch stat "$p" >/dev/null 2>&1; then echo "[$(date)] found $p"; exit 0; fi
  sleep 600
done
echo "[$(date)] timeout waiting for $p" >&2; exit 1
