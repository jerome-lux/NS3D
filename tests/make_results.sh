#!/usr/bin/env bash
# =====================================================================
#  make_results.sh
#
#  Runs the NS3D solver on every benchmark image in examples/data/ and
#  writes the converged pressure / velocity fields into examples/results/,
#  ready to open in ParaView (or any VTK viewer) for visualisation.
#
#  For each image <img> in examples/data/ the following files are produced
#  in examples/results/:
#      P-1-<img>.vti     pressure field
#      Vx/Vy/Vz-1-<img>.vti   velocity components (staggered grid)
#      V-1-<img>.vti     averaged velocity vector field
#      INFO/RES-1-<img>.*  run log + per-iteration convergence csv
#
#  The fields are written to the CURRENT WORKING DIRECTORY by NS3D, so this
#  script runs every case from examples/results/. The input image path is given
#  relative to that directory (../data/<img>.vti).
#
#  Usage:
#      make_results.sh <path-to-NS3D> <source-dir> [image ...]
#
#  If no images are named, all of examples/data/spheres_*.vti are processed.
#
#  Environment:
#      OMP_NUM_THREADS   number of OpenMP threads (default 32).
# =====================================================================
set -euo pipefail

NS3D="${1:?usage: make_results.sh <NS3D> <source-dir> [image ...]}"
SRC="${2:?missing source directory}"
shift 2 || true

THREADS="${OMP_NUM_THREADS:-32}"
RESULTS_DIR="$SRC/examples/results"
mkdir -p "$RESULTS_DIR"

# Images to process (explicit arguments, or every examples/data/spheres_*.vti).
if [[ $# -gt 0 ]]; then
    IMAGES=("$@")
else
    IMAGES=()
    for f in "$SRC"/examples/data/spheres_*.vti; do
        IMAGES+=("$(basename "$f" .vti)")
    done
fi

# A converged, visualisation-quality setup. save_step is set far above the
# iteration budget so that no intermediate *-SAVE-*.vti snapshot is written;
# only the final fields are produced.
make_ini() {   # $1 = image base name -> prints an ini on stdout
    cat <<EOF
input = ../data/$1.vti

dx    = 2e-6
dy    = -1
dz    = -1
mu    = 1e-3
rho   = 1e3
p0    = 1e5
gradp = 1e2

alpha       = 0.8
beta        = 1.0
vsolvertol  = 1e-5
psolvertol  = 1e-6
pcsolvertol = 1e-3
simpletol   = 1e-4
deltaRMR    = 1e-4
maxitsolver = 500
maxitSIMPLE = 300
N1          = 2
N2          = 2
save_step   = 1000

porevalue = 0
direction = 1
border    = 0
method    = SIMPLEC
EOF
}

now() { date +%s.%N; }
sub() { awk -v a="$1" -v b="$2" 'BEGIN{printf "%.3f", a-b}'; }

cd "$RESULTS_DIR"

printf '\nGenerating converged fields in %s  (threads: %s)\n' "$RESULTS_DIR" "$THREADS"
for img in "${IMAGES[@]}"; do
    ini="$(mktemp "${TMPDIR:-/tmp}/ns3d_res.XXXXXX.ini")"
    make_ini "$img" > "$ini"

    printf '\n=== %s ===\n' "$img"
    start="$(now)"
    if OMP_NUM_THREADS="$THREADS" "$NS3D" "$ini"; then
        t="$(sub "$(now)" "$start")"
        printf '  -> done in %s s\n' "$t"
    else
        printf '  !! run failed for %s\n' "$img"
        rm -f "$ini"
        exit 1
    fi
    rm -f "$ini"
done

printf '\nFields written to:\n'
ls -lh "$RESULTS_DIR" | sed 's/^/  /'
