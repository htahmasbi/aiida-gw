#!/bin/bash
# -----------------------------------------------------------------------------
# Set up the AiiDA computer + CP2K code for a cluster, as used by config.toml.
#
# Usage (on the machine running AiiDA, aiida environment active):
#   bash utils/setup_cluster.sh otus [PROFILE]     # computer 'otusl', code cp2k-d002a77@otusl
#   bash utils/setup_cluster.sh rosi [PROFILE]     # computer 'rosi',  code cp2k-d002a77@rosi
#
# PROFILE defaults to gw2d_cp2k. Existing computers/codes with the same label are left alone
# (the script stops); delete them first if you really want to recreate them.
#
# The ssh host aliases ('otus-login3', 'rosi') must exist in ~/.ssh/config of this machine,
# with passwordless keys. Add keepalives there (ServerAliveInterval 30, ServerAliveCountMax 3,
# ConnectTimeout 30) so a dropped VPN makes AiiDA retry instead of hanging.
# -----------------------------------------------------------------------------
set -euo pipefail

CLUSTER="${1:?usage: setup_cluster.sh otus|rosi [PROFILE]}"
PROFILE="${2:-gw2d_cp2k}"
VERDI=(verdi -p "${PROFILE}")

case "${CLUSTER}" in
  otus)
    LABEL="otusl"
    HOSTNAME_="fe.otus.pc2.uni-paderborn.de"
    SSH_HOST="otus-login3"
    DESCRIPTION="Paderborn PC2 Otus (SLURM), normal/largemem partitions, 192 cores/node"
    WORKDIR="/scratch/hpc-prf-nniap/hpchota/aiida-gw2d-runs"
    MPIRUN="srun"
    COMPUTER_PREPEND=""
    USE_DOUBLE_QUOTES="--not-use-double-quotes"
    LOGIN_SHELL="--use-login-shell"
    CP2K_DIR="/scratch/hpc-prf-nniap/hpchota/cp2k_master_otus"
    CP2K_EXEC="${CP2K_DIR}/install_gcc/bin/cp2k.psmp"
    CODE_PREPEND="source ${CP2K_DIR}/env_cp2k_gcc.sh
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK"
    ;;
  rosi)
    LABEL="rosi"
    HOSTNAME_="rosi5.fz-rossendorf.de"
    SSH_HOST="rosi"
    DESCRIPTION="HZDR rosi, cpu-genoa-casus (2 sockets x 96 cores, 1.5 TB). SLURM."
    WORKDIR="/bigdata/casus/fwuk/tahmas41/work/aiida-gw2d-runs"
    # Explicit rank/core binding is essential on rosi (~12x faster). Node-level ppr: socket-level
    # ppr fails when a shared node gives all cores on one socket. Double quotes are needed so the
    # shell expands the SLURM variables.
    MPIRUN='mpirun -np {tot_num_mpiprocs} --map-by ppr:$SLURM_NTASKS_PER_NODE:node:PE=$SLURM_CPUS_PER_TASK --bind-to core'
    COMPUTER_PREPEND="# Pin each MPI rank to SLURM_CPUS_PER_TASK cores (~12x faster than unbound mpirun on rosi)."
    USE_DOUBLE_QUOTES="--use-double-quotes"
    LOGIN_SHELL="--no-use-login-shell"   # the rosi login banner would corrupt scheduler output
    CP2K_DIR="/bigdata/casus/fwuk/tahmas41/cp2k_master_20261126"
    CP2K_EXEC="${CP2K_DIR}/install/bin/cp2k.psmp"
    CODE_PREPEND="source /etc/profile.d/lmod.sh
source ${CP2K_DIR}/env_cp2k.sh
export OMP_NUM_THREADS=\$SLURM_CPUS_PER_TASK
export OMP_PLACES=cores
export OMP_PROC_BIND=true
export OMP_STACKSIZE=256M"
    ;;
  *)
    echo "unknown cluster '${CLUSTER}' (expected otus or rosi)"; exit 1 ;;
esac
CODE_LABEL="cp2k-d002a77"

if "${VERDI[@]}" computer show "${LABEL}" &>/dev/null; then
    echo "Computer '${LABEL}' already exists in profile ${PROFILE}; not touching it."
    exit 1
fi

echo "=== computer ${LABEL} (${SSH_HOST}) ==="
"${VERDI[@]}" computer setup --non-interactive \
    --label "${LABEL}" --hostname "${HOSTNAME_}" --description "${DESCRIPTION}" \
    --transport core.ssh_async --scheduler core.slurm --work-dir "${WORKDIR}" \
    --mpirun-command "${MPIRUN}" --mpiprocs-per-machine 8 \
    --prepend-text "${COMPUTER_PREPEND}" "${USE_DOUBLE_QUOTES}"
"${VERDI[@]}" computer configure core.ssh_async "${LABEL}" --non-interactive \
    --host "${SSH_HOST}" --backend openssh "${LOGIN_SHELL}" --safe-interval 10 --max-io-allowed 8
"${VERDI[@]}" computer test "${LABEL}"

echo "=== code ${CODE_LABEL}@${LABEL} ==="
"${VERDI[@]}" code create core.code.installed --non-interactive \
    --label "${CODE_LABEL}" --computer "${LABEL}" \
    --filepath-executable "${CP2K_EXEC}" --default-calc-job-plugin cp2k --with-mpi \
    --description "CP2K 2026.2-dev rev d002a77; periodic RI-RS GW" \
    --prepend-text "${CODE_PREPEND}"
"${VERDI[@]}" code show "${CODE_LABEL}@${LABEL}"
echo
echo "Done. config.toml [clusters.${CLUSTER}] should use code_label = \"${CODE_LABEL}@${LABEL}\"."
