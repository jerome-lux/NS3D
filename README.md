# NS3D

Steady, incompressible, low-Reynolds Navier-Stokes flow solver for a
porous medium described by a binary 3D image (0 = fluid, 1 = solid).

The program computes the Darcy permeability of the microstructure by
solving the momentum and continuity equations on a staggered grid with
a SIMPLE-family pressure-velocity coupling.

Four outer-loop algorithms are provided:

| algorithm | description                                             |
|-----------|---------------------------------------------------------|
| `SIMPLEC` | SIMPLEC: pressure correction with the SIMPLEC matrix    |
| `SIMPLER` | pseudo-velocity based, N1 inner pressure iterations     |
| `SIMPLERR`| SIMPLER plus a final pressure update per outer iteration|
| `IDEAL`   | double pressure-update loop (N1 + N2 inner iterations)  |

This code was used to compute the Darcy permeability and Forchheimer correction in the paper [Gas permeability of Ti6Al4V foams prepared via gelcasting, experiments and modelling](https://doi.org/10.1016/j.commatsci.2018.06.017)  
An earlier version of this code was used to predict the Darcy permeability (solving Stokes equations only) in the paper [3D_Morphology_and_Permeability_of_Highly_Porous_Cellulosic_Fibrous_Material](https://www.researchgate.net/profile/Jerome-Lux-2/publication/225161822_3D_Morphology_and_Permeability_of_Highly_Porous_Cellulosic_Fibrous_Material/links/5b34f78d0f7e9b0df5d40afb/3D-Morphology-and-Permeability-of-Highly-Porous-Cellulosic-Fibrous-Material.pdf)

<div align="center">
  <img src="examples/figs/Random_packing_vizu_64.png" width="45%" alt="Random sphere packing, 64³ grid"/>
  <img src="examples/figs/Random_packing_vizu_128_2.png" width="45%" alt="Random sphere packing, 128³ grid"/>
</div>
<div align="center">
*Visualization of streamlines. Left: random sphere packing on a 64³ grid. Right: random sphere packing on a 128³ grid.*
</div>
## Repository layout

```
NS3D/
├── CMakeLists.txt      # top-level build (solver, generator, tests)
├── README.md
├── sample.ini          # commented example input file
├── src/                # core solver sources only
│   ├── navierstokes3D.cxx   # main: input parsing + solver dispatch
│   ├── NSBase.{h,cxx}       # base class: geometry, assembly, kernels
│   ├── SIMPLEC.{h,cxx}      # SIMPLEC driver
│   ├── SIMPLER.{h,cxx}      # SIMPLER driver
│   ├── SIMPLERR.{h,cxx}     # SIMPLERR driver
│   ├── IDEAL.{h,cxx}        # IDEAL driver
│   └── vtkio.{h,cxx}        # VTK .vti read/write (scalar, vector, binary)
├── examples/           # image generators + example data / results / figures
│   ├── gen_spheres.cxx      # generator: symmetric sphere lattice
│   ├── gen_random_spheres.cxx  # generator: dense random spheres (~62.5% porosity)
│   ├── gen_few_spheres.cxx     # generator: a few large boundary-straddling spheres
│   ├── data/               # example images (generated, committed)
│   │   ├── spheres_128.vti     # 128^3 binary image, symmetric non-overlapping lattice
│   │   ├── spheres_64.vti      #  64^3 binary image, symmetric non-overlapping lattice
│   │   ├── spheres_random_128.vti  # 128^3 dense random spheres, ~62.5% porosity (visualisation)
│   │   └── spheres_few_64.vti    #  64^3 a few large boundary-straddling spheres, ~63% porosity (visualisation)
│   ├── results/            # converged P/Vx/Vy/Vz fields for the images above (git-ignored)
│   └── figs/               # visualisation screenshots (ParaView exports)
├── tests/              # test configuration + CTest definitions
│   ├── CMakeLists.txt
│   ├── test_spheres.ini    # config for the 128^3 single-algorithm test
│   ├── compare_algorithms.ini  # base config for the 64^3 comparison
│   ├── compare_algorithms.sh   # runs all 4 algorithms, prints the table
│   └── make_results.sh     # writes converged fields into examples/results/
├── doc/                # methods documentation (LaTeX source + PDF)
└── build/              # build tree (git-ignored)
```

## Dependencies

- C++11 compiler (GCC / Clang)
- CMake (>= 3.16)
- Eigen3 (header-only, >= 3.3)
- Blitz++ (3D arrays)
- VTK (reading/writing `.vti` images)
- OpenMP (optional, for the parallel loops)

### Debian / Ubuntu

```sh
sudo apt install build-essential cmake g++ \
    libeigen3-dev libblitz-dev libvtk9-dev
```

> The build requests only the VTK components it uses
> (`CommonCore CommonDataModel CommonMath ImagingCore IOCore IOLegacy
> IOXML`), so the Qt-dependent GUI modules are **not** pulled in and
> `qt6-base-dev` is **not** required — even though the Ubuntu VTK 9
> packages are built with Qt enabled. If your distribution provides
> VTK 6 or VTK 8 instead of VTK 9, install the matching
> `libvtk*-dev` package. The code supports VTK >= 6.

### Other systems

- **Eigen3** and **Blitz++** are header / template libraries, so any
  current release works.
- **VTK** must be installed with CMake support (the CMake config files
  shipped by the package are used).
- The code uses the `#include <eigen3/...>` form, so the Eigen include
  directory must be the *parent* of the `eigen3/` folder (this is the
  default layout of the Debian/Ubuntu `libeigen3-dev` package).

## Build

```sh
mkdir -p build
cd build
cmake ..
make -j$(nproc)
```

The executable is `build/NS3D`.

To install it (optional):

```sh
sudo make install     # from the build directory
```

## Run

```sh
./NS3D sample.ini
```

A complete, commented example is provided in [`sample.ini`](sample.ini).
To list every accepted key and its meaning, run:

```sh
./NS3D -h
```

### Input file

The input file is a simple `key = value` text file:

- keys are case-insensitive;
- blank lines and lines starting with `#` are ignored;
- an inline `# ...` comment is allowed after a value;
- unknown keys are reported as a warning;
- a malformed value (or a missing required key) is a fatal error;
- after parsing, the effective parameter set is printed so you can
  confirm what will be used.

### Outputs

For an input image `<image>` and flow direction `<dir>`, the program
writes:

- `INFO-<dir>-<image>.log` - human-readable run log;
- `RES-<dir>-<image>.csv`  - per-iteration convergence log
  (flow rate, permeability, residuals, solver iterations);
- `P-<dir>-...`, `Vx-<dir>-...`, `Vy-<dir>-...`, `Vz-<dir>-...`,
  `V-<dir>-...` `.vti` files - the pressure and velocity fields
  (open with ParaView or any VTK-capable viewer);
- `...-SAVE-<n>.vti` - snapshots saved every `save_step` iterations.

## Testing

A small CTest suite exercises the full pipeline (image → index arrays →
solvers → Darcy permeability) on reproducible benchmark geometries: binary
images of non-overlapping spheres (0 = fluid, 1 = solid).

Three image generators are provided (`examples/`):

- `gen_spheres.cxx` — a regular lattice of equal spheres. The lattice is
  **centered and mirror-symmetric** about the mid-plane so that the fluid gap
  at the inlet face equals the one at the outlet face. This matters because the
  solver drives the flow with a fixed-pressure inlet/outlet pair (it is not
  periodic): a left-aligned lattice would leave a wide "privileged" channel on
  one side through which most of the flow escapes, giving locally much higher
  velocities. The generator prints its inlet/outlet gaps so the symmetry can be
  checked at generation time.
- `gen_random_spheres.cxx` — a random packing of non-overlapping spheres of
  varying radius that targets a solid fraction (default ~37.5% solid, i.e.
  ~62.5% porosity) via rejection sampling with a radius bias and a fixed seed
  (fully reproducible). The inter-sphere `gap` and the boundary `face_gap` are
   decoupled so the packing can be made dense without forcing spheres to touch
   the walls. Used for visualisation: individual flow channels through a
   realistic porous medium are clearly visible.
 - `gen_few_spheres.cxx` — only a few LARGE non-overlapping spheres (default ~7)
   at a target porosity band (default [0.60, 0.65]), placed by rejection sampling
   with a fixed seed (fully reproducible). Unlike the dense generator, sphere
   centers are drawn from the whole box so they may **straddle the boundary** and
   get clipped; radii stay large throughout so only a handful of spheres is needed.
   A two-bound acceptance rule guarantees the final porosity lands inside the band.
   Used for low-cost visualisation: a few big obstacles with wide flow channels.

From the build directory:

```sh
cmake --build . --target make_test_images   # (re)generate examples/data/*.vti
ctest --output-on-failure                   # run the whole suite
```

The solver outputs written during a run (`INFO-*.log`, `RES-*.csv`,
`P-*`, `V*`, `*-SAVE-*.vti`) and the per-algorithm logs
(`cmp_*.log`) are git-ignored. The committed images in `examples/data/` are
small; the converged fields under `examples/results/` (see below) are large
and also ignored.

| test                     | what it does |
|--------------------------|--------------|
| `gen_spheres_image`      | regenerates `examples/data/spheres_128.vti` (keeps `ctest` self-contained) |
| `gen_spheres_image_64`   | regenerates `examples/data/spheres_64.vti` |
| `gen_random_spheres_image` | regenerates `examples/data/spheres_random_128.vti` (~62.5% porosity) |
| `gen_few_spheres_image`    | regenerates `examples/data/spheres_few_64.vti` (a few large boundary-straddling spheres, ~63% porosity) |
| `test_spheres`           | 128³, SIMPLEC: runs the full pipeline and requires a positive, finite Darcy permeability |
| `compare_algorithms`     | 64³: runs all four algorithms and compares K, iterations, time and convergence |

### Reference fields (`examples/results/`)

To obtain converged pressure / velocity fields for visualisation (ParaView or
any VTK viewer), run the helper script over every image in `examples/data/`:

```sh
./tests/make_results.sh build/NS3D .            # all examples/data/spheres_*.vti
./tests/make_results.sh build/NS3D . spheres_128   # a single image
```

It runs each case with SIMPLEC to convergence (RMR < `simpletol`) from the
`examples/results/` directory and writes, per image `<img>`:
`P-1-<img>.vti`, `Vx/Vy/Vz-1-<img>.vti`, `V-1-<img>.vti` plus the run log
(`INFO`) and convergence csv (`RES`). These field files are large (tens of MB
for a 128³ image) and are git-ignored; regenerate them on demand.

### Single-geometry test (`test_spheres`)

Runs the solver on the 128³ image. The iteration budget in
`tests/test_spheres.ini` is intentionally modest (30 outer iterations,
≈ 1–2 min on a few cores); raise `maxitSIMPLE` for a converged
reference value.

### Algorithm comparison (`compare_algorithms`)

`tests/compare_algorithms.sh` runs the SAME 64³ setup with each of the
four outer-loop algorithms (only the `method` line differs) and prints a
side-by-side comparison. The 64³ image is used so that a full
convergence check (up to 200 outer iterations) is affordable. Timing is
pinned to 4 OpenMP threads so the comparison is fair. A representative
run:

```
method              K (m^2)      iters     time (s)    converged
--------           --------      -----     --------    ---------
SIMPLEC         3.28386e-12         48        5.435          yes
SIMPLER         3.28382e-12         42        8.033          yes
SIMPLERR        3.28175e-12         23        5.690          yes
IDEAL           3.28212e-12         19        2.788          yes
Converged (RMR < simpletol): 4 / 4
```

All four algorithms agree on the permeability to < 0.1 %, which
cross-validates the implementations; the differences are in the
number of outer iterations and the wall-clock time.

## Documentation

A self-contained reference of the numerical methods is provided in
`doc/`:

| file | content |
|------|---------|
| `doc/NS3D_methods.tex` | LaTeX source |
| `doc/NS3D_methods.pdf` | compiled document |

It describes the governing equations, the finite-volume discretization
on the staggered grid, under-relaxation, boundary conditions, the
pressure–velocity coupling (SIMPLE / SIMPLEC / SIMPLER / SIMPLER-R /
IDEAL), convergence control, the derived quantities (Darcy permeability,
RMR) and the full notation.

## Parallel execution

Set the number of OpenMP threads before launching:

```sh
OMP_NUM_THREADS=8 ./NS3D sample.ini
```

Use the number of physical cores (not hyper-threads) for best
performance.

## License

NS3D is licensed under the Mozilla Public License, version 2.0 (MPL-2.0);
see the [LICENSE](LICENSE) file for the full text.

Copyright (c) 2016-2026 Jerome Lux

## Disclaimer 
The methods documentation in `doc/`, the in-code docstrings and this README were written with the assistance of an AI language model (Qwen 3.8 27B).
