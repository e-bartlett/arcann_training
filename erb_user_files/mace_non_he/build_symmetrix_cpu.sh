#!/bin/bash
#----------------------------------------------------------------------------------------------------#
# CPU build for MACE explorations on CPU nodes (job*_lammps-deepmd_explore_cpu_kuhpc.sh):
#  1. a venv on top of the MACE env (torch + mace-torch, for converting models) with the
#     symmetrix Python package (symmetrix_extract_mace + the ASE calculator the
#     deviation step uses);
#  2. LAMMPS (stable release) + pair_symmetrix + PYTHON + EXTRA-DUMP (dump dcd) +
#     EXTRA-FIX (fix temp/csvr), OpenMP, no MPI/Kokkos/CUDA; its Python module goes
#     into the venv and the libraries/`lmp` into install-cpu/.
# Both target AVX-512 (x86-64-v4), not the build node, so they run on any avx512 node
# (Ice Lake, Sapphire Rapids, Cascade Lake, AMD Zen 4). Explore with the machine.json
# sub-partition (constraint) "avx512". For other CPUs change ARCH_FLAGS (e.g.
# -march=x86-64-v3 for AVX2 only) and the constraint together.
#
# Usage (from a login node, after cloning the sources into BUILD_DIR, see README):
#   BUILD_DIR=/kuhpc/work/thompson/<user>/symmetrix_build \
#   MACE_ENV=/kuhpc/work/thompson/<user>/conda/mace_lammps \
#   sbatch --export=ALL build_symmetrix_cpu.sh
#----------------------------------------------------------------------------------------------------#
#SBATCH --partition=sixhour
#SBATCH --constraint=avx512
#SBATCH --nodes 1
#SBATCH --ntasks-per-node 1
#SBATCH --cpus-per-task 24
#SBATCH --mem=48G
#SBATCH -t 2:00:00
#SBATCH -J SYMMETRIX_BUILD
#SBATCH -o build_symmetrix_cpu.%j.out
#SBATCH -e build_symmetrix_cpu.%j.out
set -euo pipefail

: "${BUILD_DIR:?set BUILD_DIR to the folder holding lammps/ and symmetrix/}"
: "${MACE_ENV:?set MACE_ENV to the MACE conda env (full path)}"
ARCH_FLAGS="${ARCH_FLAGS:--march=x86-64-v4}"
FLAGS="${ARCH_FLAGS} -ffast-math -fno-finite-math-only"
NJ=${SLURM_CPUS_PER_TASK:-8}
[ -d "${BUILD_DIR}/lammps" ] && [ -d "${BUILD_DIR}/symmetrix" ] \
    || { echo "${BUILD_DIR} needs lammps/ and symmetrix/ (see README). Aborting..."; exit 1; }

# A conda env active in the submitting shell leaks its compiler/linker flags
# (LDFLAGS -rpath <env>/lib, CXXFLAGS, ...) into CMake: the build then links
# against that env's libraries and breaks when it changes. Start clean.
for v in $(env | grep -o '^CONDA[A-Z_]*\|^_CE_[A-Z_]*' || true); do unset "${v}"; done
unset LDFLAGS LDFLAGS_LD CFLAGS CXXFLAGS CPPFLAGS DEBUG_CFLAGS DEBUG_CXXFLAGS \
      CMAKE_ARGS CMAKE_PREFIX_PATH PYTHONPATH PYTHONHOME LD_LIBRARY_PATH VIRTUAL_ENV
export PATH=/usr/local/bin:/usr/bin:/bin

module purge
module load compiler/gcc/11.5 cmake/3.30.3
export PYTHONNOUSERSITE=1 CMAKE_BUILD_PARALLEL_LEVEL=${NJ}

if [ ! -x "${BUILD_DIR}/venv/bin/python" ]; then
    echo "### [$(date)] venv on top of ${MACE_ENV}"
    "${MACE_ENV}/bin/python" -m venv --system-site-packages "${BUILD_DIR}/venv"
fi
# shellcheck disable=SC1091
source "${BUILD_DIR}/venv/bin/activate"
echo "Node: $(hostname)  $(lscpu | grep 'Model name' | sed 's/ \+/ /g')  python $(which python)"

echo "### [$(date)] symmetrix Python package"
pip install --force-reinstall --no-deps "${BUILD_DIR}/symmetrix/symmetrix" \
  --config-settings=cmake.define.CMAKE_BUILD_TYPE=Release \
  --config-settings=cmake.define.CMAKE_CXX_FLAGS="${FLAGS}" \
  --config-settings=cmake.define.SYMMETRIX_ARCH_NATIVE=OFF \
  --config-settings=cmake.define.Kokkos_ENABLE_SERIAL=ON \
  --config-settings=cmake.define.Kokkos_ENABLE_OPENMP=ON

echo "### [$(date)] LAMMPS + pair_symmetrix"
cd "${BUILD_DIR}/symmetrix/pair_symmetrix" && ./install.sh "${BUILD_DIR}/lammps"
cd "${BUILD_DIR}/lammps"
rm -rf build-cpu
cmake -B build-cpu -S cmake \
  -D CMAKE_BUILD_TYPE=Release \
  -D CMAKE_CXX_STANDARD=20 -D CMAKE_CXX_STANDARD_REQUIRED=ON \
  -D CMAKE_CXX_FLAGS="${FLAGS}" \
  -D CMAKE_INSTALL_PREFIX="${BUILD_DIR}/install-cpu" \
  -D BUILD_SHARED_LIBS=ON -D BUILD_OMP=ON -D BUILD_MPI=OFF \
  -D LAMMPS_EXCEPTIONS=ON \
  -D PKG_PYTHON=ON -D PKG_EXTRA-DUMP=ON -D PKG_EXTRA-FIX=ON \
  -D Python_EXECUTABLE="$(which python)" \
  -D SYMMETRIX_KOKKOS=OFF -D SYMMETRIX_ARCH_NATIVE=OFF
cmake --build build-cpu -j "${NJ}"
cmake --install build-cpu
cmake --build build-cpu --target install-python

echo "### [$(date)] checks"
cd "${BUILD_DIR}"
export LD_LIBRARY_PATH="${BUILD_DIR}/install-cpu/lib64:${BUILD_DIR}/install-cpu/lib"
if readelf -d "${BUILD_DIR}/install-cpu/bin/lmp" | grep -q "conda"; then
    echo "WARNING: lmp has an RPATH into a conda env (see readelf -d): rebuild from a clean shell."
fi
if "${BUILD_DIR}/install-cpu/bin/lmp" -h | grep -q "symmetrix/mace"; then
    echo "lmp: symmetrix/mace yes"
else
    echo "WARNING: install-cpu/bin/lmp does not run or lacks symmetrix/mace (the explore jobs use the Python module)."
fi
python - <<'EOF'
import lammps, symmetrix, mace
lmp = lammps.lammps(cmdargs=["-screen", "none", "-log", "none"])
print("lammps", lmp.version(), lammps.__file__)
ok = all(lmp.has_package(p) for p in ("PYTHON", "EXTRA-DUMP", "EXTRA-FIX")) and lmp.has_style("pair", "symmetrix/mace")
print("PYTHON, EXTRA-DUMP, EXTRA-FIX, pair symmetrix/mace:", "yes" if ok else "MISSING")
print("symmetrix", symmetrix.__file__, " mace", mace.__version__)
print("BUILD OK" if ok else "BUILD INCOMPLETE")
EOF
