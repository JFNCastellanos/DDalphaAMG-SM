#!/bin/bash
#
# Exports the level-1 coarse links G1, G2, G3 of every configuration of an ensemble,
# for several aggregate (block) sizes. Two levels, same set-up as run_test.sh.
#
# The binary is built with -DEXPORT_LINKS_ONLY: it runs only the AMG set-up (the links do not depend
# on the solve) and writes the links of the first set-up of a run, i.e. the same files as
# G*_level1_Vcycle_*.bin from a normal run.
#
# Output: $OUT/b<bs>/G{1,2,3}_conf<id>.bin   (format described in include/amg.h)
# Already existing outputs are skipped, so the script can be re-run to resume.
#
# Usage: ./run_ensemble_links.sh   (from the repository root)            (variables below can be overridden from the environment)

set -euo pipefail

REPO=$(cd "$(dirname "$0")" && pwd)
ENSEMBLE=${ENSEMBLE:-$HOME/Documents/LowModesExperiments/confs/b4_64x64/m-01023}
OUT=${OUT:-$REPO/python_analysis/ensemble_links}
BLOCK_SIZES=${BLOCK_SIZES:-"4 8 16"}   # aggregate side length
N=64                 # lattice size (must match NS/NT in CMakeLists.txt)
NV=${NV:-5}          # test vectors
M0=${M0:--0.1023}    # bare mass
TM=0                 # twisted mass
CSW=0.0              # clover constant
RANKS_X=2
RANKS_T=2
SAP_BLOCK_NUMBER=8   # SAP blocks per rank and direction
JOBS=${JOBS:-4}      # concurrent mpirun jobs (each uses RANKS_X*RANKS_T cores)

command -v mpirun > /dev/null || export PATH=/usr/lib64/openmpi/bin:$PATH

#-------- Build the links-only binary in its own build directory --------
if ! grep -q "set(NS \"${N}\")" "$REPO/CMakeLists.txt"; then
    echo "CMakeLists.txt is not configured for N=${N}" >&2; exit 1
fi
BUILD=$OUT/build_export
mkdir -p "$BUILD"
cmake -S "$REPO" -B "$BUILD" -DCMAKE_CXX_FLAGS="-DEXPORT_LINKS_ONLY" > "$BUILD/cmake.log"
make -C "$BUILD" -j 10 > "$BUILD/make.log"
BIN=$BUILD/DDAlpha_${N}x${N}

#-------- One run: block size $1, configuration file $2 --------
run_one() {
    local bs=$1 conf=$2
    local id=${conf##*_}; id=${id%.ctxt}
    local dest=$OUT/b$bs
    [ -f "$dest/G3_conf${id}.bin" ] && return 0
    local work; work=$(mktemp -d "$OUT/tmp_b${bs}_XXXXXX")
    printf "%d %d %d %d %d %d\n" 0 $((N/bs)) $((N/bs)) $NV $SAP_BLOCK_NUMBER $SAP_BLOCK_NUMBER > "$work/parameters"
    printf "%s\n" $RANKS_X $RANKS_T 2 $M0 $TM $CSW "$conf" none "$work/parameters" > "$work/inputs"
    if (cd "$work" && mpirun --bind-to none -n $((RANKS_X*RANKS_T)) "$BIN" < inputs > log.txt 2>&1); then
        for g in 1 2 3; do mv "$work/G${g}_level1_setup_${N}x${N}.bin" "$dest/G${g}_conf${id}.bin"; done
        rm -rf "$work"
    else
        echo "FAILED: bs=$bs conf=$conf (log kept in $work/log.txt)" >&2
    fi
}
export -f run_one
export OUT N NV M0 TM CSW RANKS_X RANKS_T SAP_BLOCK_NUMBER BIN

for bs in $BLOCK_SIZES; do
    if (( N % bs != 0 || (N/RANKS_X) % bs != 0 || (N/RANKS_T) % bs != 0 )); then
        echo "Block size $bs does not divide the local lattice" >&2; exit 1
    fi
    mkdir -p "$OUT/b$bs"
    echo "Block size ${bs}x${bs}: $(ls "$ENSEMBLE"/*.ctxt | wc -l) configurations"
    ls "$ENSEMBLE"/*.ctxt | xargs -P "$JOBS" -I{} bash -c "run_one $bs {}"
    echo "  done: $(ls "$OUT/b$bs"/G3_conf*.bin 2>/dev/null | wc -l) configurations exported"
done
