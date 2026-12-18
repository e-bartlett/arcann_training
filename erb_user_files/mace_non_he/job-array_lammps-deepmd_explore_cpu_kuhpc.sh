#!/bin/bash
#----------------------------------------------------------------------------------------------------#
#   ArcaNN: Automatic training of Reactive Chemical Architecture with Neural Networks                #
#   Copyright 2022-2024 ArcaNN developers group <https://github.com/arcann-chem>                     #
#                                                                                                    #
#   SPDX-License-Identifier: AGPL-3.0-only                                                           #
#----------------------------------------------------------------------------------------------------#
# MACE exploration job ARRAY on CPU nodes, one task per trajectory, for
# mlip_engine "mace" WITHOUT hydrated_electron_mode (KU HPC). CPU version of
# job-array_lammps-deepmd_explore_gpu_kuhpc.sh, used when the exploration machine
# keyword has "arch_type": "cpu". LAMMPS runs MACE with pair_symmetrix
# (https://github.com/wcwitt/symmetrix) on OpenMP threads instead of ML-IAP
# on a GPU:
#   1. mace_symmetrix_prep.py (copied here by `exploration prepare`) converts
#      the committee .model files to .symmetrix.json, once per iteration in
#      <iter>-exploration/symmetrix_models/ (shared by all trajectories), and
#      writes <system>_<nnp>_<iter>.symmetrix.in: the same input with
#      pair_style symmetrix/mace and model 0's JSON on the pair_coeff line;
#   2. LAMMPS (the symmetrix build's Python module) runs that input;
#   3. mace_model_devi.py --backend symmetrix re-evaluates every printed frame
#      with the whole committee and writes model_devi_<system>_<nnp>_<iter>.out.
# Needs the CPU symmetrix build (README, CPU exploration build).
# Keep the file name job_lammps-deepmd_explore_ARCHTYPE_myHPCkeyword.sh:
# ArcaNN keys on it even though there is no DeePMD here.
#----------------------------------------------
# You must keep the _R_VARIABLES_ in the file.
#----------------------------------------------
# QoS/Partition/SubPartition
#SBATCH --partition=_R_PARTITION_
# The sub-partition (constraint) must match the CPU build's instruction set:
# the build script targets AVX-512 (x86-64-v4), so use avx512.
#SBATCH --constraint="_R_SUBPARTITION_"
# Number of Nodes/MPIperNodes/OpenMPperMPI/GPU
# One process; pair_symmetrix and the deviation step use all its threads.
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 8
# Walltime
#SBATCH -t _R_WALLTIME_
# Merge Output/Error
#SBATCH -o LAMMPS_MACE_CPU.%A_%a
#SBATCH -e LAMMPS_MACE_CPU.%A_%a
# Name of job
#SBATCH -J LAMMPS_MACE_CPU
#SBATCH --mem=16G
# Array
#SBATCH --array=_R_ARRAY_START_-_R_ARRAY_END_%300
#

#----------------------------------------------
# This task's line of the .lst (stock schema):
# PATH/version/model_files/in_file/data_file/rerun_file/plumed_files/
#----------------------------------------------

SLURM_ARRAY_TASK_ID_LINE=$((SLURM_ARRAY_TASK_ID + 2))
array_line=$(sed -n "${SLURM_ARRAY_TASK_ID_LINE}p" "job-array-params_lammps-deepmd_explore_cpu_kuhpc.lst")
IFS='/' read -ra array_param <<< "${array_line}"

JOB_PATH=${array_param[0]}
JOB_PATH="${JOB_PATH%_*}/${JOB_PATH##*_}"
JOB_PATH="${JOB_PATH%_*}/${JOB_PATH##*_}"

# Committee: model 0 as mace_<nnp>_<iter>.model-mliap_lammps.pt, the others as
# plain .model files (the CPU path uses the plain .model of every member).
IFS='" "' read -r -a MACE_MODEL_FILES <<< "${array_param[2]}"
LAMMPS_IN_FILE=${array_param[3]}
LAMMPS_LOG_FILE=${LAMMPS_IN_FILE/.in/.log}
LAMMPS_OUT_FILE=${LAMMPS_IN_FILE/.in/.out}

# The CPU symmetrix build: venv/ (symmetrix + LAMMPS Python module, on top of
# the MACE env) and install-cpu/ (its libraries).
SYMMETRIX_BUILD="${SYMMETRIX_BUILD:-/kuhpc/work/thompson/e497b540/symmetrix_build}"
# Smallest interatomic distance (A) the splines cover: LAMMPS stops with
# "Out of bounds in MACE" on a closer pair. Lower it for short contacts.
SYMMETRIX_R_MIN="${SYMMETRIX_R_MIN:-0.5}"

# Shared by all trajectories of the iteration (submit dir = <iter>-exploration)
SYMMETRIX_MODELS_DIR="$(realpath "${SLURM_SUBMIT_DIR}")/symmetrix_models"

#----------------------------------------------
# Adapt the following lines to your HPC system
#----------------------------------------------

# Run in the trajectory folder (models, data file, plumed files,
# mace_model_devi.py and mace_symmetrix_prep.py are already there)
cd "${SLURM_SUBMIT_DIR}/${JOB_PATH}" || { echo "Could not go to ${SLURM_SUBMIT_DIR}/${JOB_PATH}. Aborting..."; exit 1; }
[ -f "${LAMMPS_IN_FILE}" ] || { echo "${LAMMPS_IN_FILE} does not exist. Aborting..."; exit 1; }
for f in mace_model_devi.py mace_symmetrix_prep.py; do
    [ -f "${f}" ] || { echo "${f} does not exist (prepared with a GPU machine keyword?). Aborting..."; exit 1; }
done

module purge
module load compiler/gcc/11.5
# shellcheck disable=SC1091
source "${SYMMETRIX_BUILD}/venv/bin/activate" || { echo "Could not activate ${SYMMETRIX_BUILD}/venv. Aborting..."; exit 1; }
export LD_LIBRARY_PATH="${SYMMETRIX_BUILD}/install-cpu/lib64:${SYMMETRIX_BUILD}/install-cpu/lib:${LD_LIBRARY_PATH:-}"
export PYTHONNOUSERSITE=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export OMP_PROC_BIND=close OMP_PLACES=cores

echo "Node: $(hostname)  $(lscpu | grep 'Model name' | sed 's/ \+/ /g')  ${OMP_NUM_THREADS} threads"

# Names prepare.py uses (<system>_<nnp>_<iter>.in)
BASE_NAME="${LAMMPS_IN_FILE%.in}"
CPU_IN_FILE="${BASE_NAME}.symmetrix.in"
DEVI_DUMP="${BASE_NAME}_devi.lammpstrj"
DEVI_OUT="model_devi_${BASE_NAME}.out"
COMMITTEE=()
# Every committee member as its plain .model, model 0 first (empty entries
# come from the '" "' split of the model list)
for f in "${MACE_MODEL_FILES[@]}"; do [ -n "${f}" ] && COMMITTEE+=("${f%-mliap_lammps.pt}"); done
COMMITTEE_JSON=()
for f in "${COMMITTEE[@]}"; do COMMITTEE_JSON+=("${SYMMETRIX_MODELS_DIR}/${f%.model}.symmetrix.json"); done

echo "# [$(date)] Committee -> symmetrix JSON (${COMMITTEE[*]})..."
python mace_symmetrix_prep.py --lammps-in "${LAMMPS_IN_FILE}" --write-in "${CPU_IN_FILE}" \
    --out-dir "${SYMMETRIX_MODELS_DIR}" --r-min "${SYMMETRIX_R_MIN}" --models "${COMMITTEE[@]}" \
    || { echo "mace_symmetrix_prep.py failed. Aborting..."; exit 1; }

# LAMMPS through its Python module (the build's tested entry point)
echo "# [$(date)] Running LAMMPS (pair_symmetrix)..."
python - "${CPU_IN_FILE}" "${LAMMPS_LOG_FILE}" > "${LAMMPS_OUT_FILE}" 2>&1 <<'PYEOF'
import sys
from lammps import lammps
lmp = lammps(cmdargs=["-log", sys.argv[2], "-screen", "none"])
try:
    lmp.file(sys.argv[1])
finally:
    lmp.close()
PYEOF
LAMMPS_STATUS=$?
echo "# [$(date)] LAMMPS finished (exit status ${LAMMPS_STATUS}, see ${LAMMPS_LOG_FILE})."

# Also after a crash: the frames up to it are still usable
echo "# [$(date)] Committee deviation (symmetrix)..."
if python mace_model_devi.py --backend symmetrix --lammps-in "${LAMMPS_IN_FILE}" --dump "${DEVI_DUMP}" \
    --out "${DEVI_OUT}" --models "${COMMITTEE_JSON[@]}" > "${BASE_NAME}_devi.log" 2>&1; then
    rm -f "${DEVI_DUMP}"
else
    echo "mace_model_devi.py failed, see ${BASE_NAME}_devi.log (keeping ${DEVI_DUMP})."
fi
echo "# [$(date)] Deviation finished."

if [ -f log.cite ]; then rm log.cite; fi

sleep 2
exit
