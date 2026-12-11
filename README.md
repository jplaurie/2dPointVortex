# 2dPointVortex

2dPointVortex is a dependency-light C++20 solver for two-dimensional point-vortex dynamics. It
supports the infinite plane, a plane periodic in one direction, a square periodic box, and a
circular disk; CPU/OpenMP, MPI, and NVIDIA CUDA executables use the same input format,
integrators, output files, and checkpoints.

Latest tagged release is `v0.7.0` (2026-10-04). This guide describes the current source tree.

The solver uses direct all-pairs velocity sums: `O(N^2)` except for the doubly periodic
`O(N^2 M)` image sum. It is a clear numerical reference and a practical tool for small-to-medium
simulations; it is not a tree-code or FMM implementation.

## Quick start

The CPU example needs only CMake 3.20+ and a C++20 compiler. From the repository root:

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release \
  -DPOINT_VORTEX_MPI=OFF -DPOINT_VORTEX_CUDA=OFF
cmake --build build/cpu --parallel
ctest --test-dir build/cpu --output-on-failure
./build/cpu/point_vortex_cpu examples/quickstart.params
```

This advances a two-vortex infinite-plane case to time `0.1`. It writes:

| File | Contents |
|---|---|
| `runs/quickstart/trajectory.csv` | Saved positions, circulations, and velocities |
| `runs/quickstart/diagnostics.csv` | Invariants and conservation drift |
| `runs/quickstart/checkpoints/` | Restart checkpoints |

Every simulation has one managed run directory. Missing directories are created automatically.
Existing solver output is protected; use a new `runDirectory` for another experiment, or set
`overwriteRun true` to replace the managed output in that directory.

[`params.txt`](params.txt) is a larger periodic example with 400 vortices, adaptive integration,
and dipole removal/reinjection.

## Features

- Four geometries: `infinite`, `periodic_x`, `periodic`, and `disk`
- Fixed-step classical RK4 and adaptive Dormand-Prince 5(4) integration
- CPU serial/OpenMP, MPI, FP64 CUDA, and mixed-precision CUDA backends
- Text initial conditions, geometry-aware generator, CSV output, and restart checkpoints
- Optional close dipole removal, with reinjection in bounded periodic and disk domains
- CMake and Make builds, numerical tests, and analysis/movie tools

## Repository layout

```text
.
├── src/                  Solver, kernels, integrators, I/O, and backend implementations
├── initial_conditions/   Initial-condition generator and its guide
├── examples/             Small parameter files, including the quick start
├── tests/                C++ unit/audit and Python integration/backend tests
├── benchmarks/           Reproducible backend timing harness, raw results, and plots
├── scripts/
│   ├── vortices.ipynb    Vortex-configuration plotting notebook
│   ├── diagnostics.ipynb Invariants, drift, and dipole-event notebook
│   ├── movie_vortices.py Vortex-configuration MP4/GIF renderer
│   └── point_vortex_plotting.py  Shared readers and plotting helpers
├── runs/                 Generated managed run output (ignored by Git)
├── CMakeLists.txt        Primary cross-platform build configuration
├── Makefile              Lightweight alternative build workflow
└── params.txt            Full periodic-run example
```

### `src/` at a glance

| Area | Files | Responsibility |
|---|---|---|
| Program driver | `main.cpp`, `simulation.cpp/.h` | Starts a run, coordinates backends, and advances simulation events |
| Run output | `run_output.cpp/.h`, `print.cpp/.h`, `temporary_output.h` | Managed paths, CSV diagnostics, and run provenance |
| Model and diagnostics | `vortex.h`, `compute.cpp/.h` | Vortex storage, velocity kernels, Hamiltonian, and invariants |
| Time integration | `timestep.cpp/.h`, `backend_cuda_common.cuh` | RK4 and adaptive DOPRI5 stepping on the host and GPU |
| Execution backends | `backend_cpu.cpp`, `backend_mpi.cpp`, `backend_cuda.cu`, `backend_cuda_mixed.cu`, `backend_common.cpp`, `backend.h` | CPU/OpenMP, MPI, CUDA, and shared backend interface |
| Configuration and input | `params.h`, `read.cpp/.h` | Parameter parsing, validation, and initial-condition loading |
| Events and restart | `dipole.cpp/.h`, `checkpoint.cpp/.h` | Dipole handling and versioned checkpoint I/O |
| Benchmarks | `benchmark.cpp`, `backend_benchmark.cpp`, `benchmarks/` | Kernel microbenchmark and warmed-up end-to-end backend comparisons |

The velocity kernel is deliberately separate from the timestepper, so a new geometry or faster
kernel can be added without rewriting the integrators.

Configuration text is converted at the input boundary into typed values such as `BoundaryKind`,
`IntegratorKind`, and `InitialConditionKind`; solver code does not compare parameter strings.
`read.cpp` keeps line parsing, value assignment, and cross-parameter validation as separate steps,
which makes new settings easier to add without changing the numerical code.

## Build

### CMake (recommended)

The basic build attempts optional MPI and CUDA targets when their toolchains are installed;
otherwise it still builds the CPU executable.

```bash
cmake -S . -B build/release -DCMAKE_BUILD_TYPE=Release
cmake --build build/release --parallel
ctest --test-dir build/release --output-on-failure
```

Use a CPU-only build when MPI or CUDA should not be detected:

```bash
cmake -S . -B build/cpu -DCMAKE_BUILD_TYPE=Release \
  -DPOINT_VORTEX_MPI=OFF -DPOINT_VORTEX_CUDA=OFF
```

Useful configuration options:

| Option | Default | Effect |
|---|---:|---|
| `POINT_VORTEX_OPENMP` | `ON` | Enable OpenMP when the compiler supports it |
| `POINT_VORTEX_MPI` | `ON` | Build `point_vortex_mpi` when MPI is found |
| `POINT_VORTEX_MPI_TESTS` | `OFF` | Add the two-rank MPI validation matrix to CTest |
| `POINT_VORTEX_CUDA` | `ON` | Build the FP64 and mixed-precision CUDA executables when CUDA is found |
| `POINT_VORTEX_CUDA_ARCHITECTURES` | `all` | Build for the architectures supported by the installed CUDA toolkit |
| `POINT_VORTEX_CUDA_TESTS` | `OFF` | Add the GPU-backed FP64 and mixed-precision validation matrices to CTest |

The default CUDA build embeds code for every GPU architecture supported by the installed
toolkit and PTX for forward compatibility. Compilation with this default works on a build
host without a GPU. Runtime execution requires a CUDA-capable GPU and a compatible NVIDIA driver.
For older GPUs, use a CUDA toolkit that supports both the GPU's compute capability and CUDA C++20.

For a faster local build, use `native` with CMake 3.24 or newer and make the target GPUs visible
during configuration and compilation. For a smaller build intended for specific machines, give
CMake a quoted list of compute capabilities supported by the toolkit.

```bash
cmake -S . -B build/cuda-native -DCMAKE_BUILD_TYPE=Release \
  -DPOINT_VORTEX_CUDA_ARCHITECTURES=native
cmake -S . -B build/cuda-targeted -DCMAKE_BUILD_TYPE=Release \
  '-DPOINT_VORTEX_CUDA_ARCHITECTURES=86;120'
```

`all-major` builds for the main architecture generations. An empty value follows
`CMAKE_CUDA_ARCHITECTURES`. The selection applies to both CUDA precisions and their benchmarks.

### Make

```bash
make                 # CPU/OpenMP executable and initial-condition generator
make test            # C++ numerical tests
make test-output     # Python output/restart integration tests
make mpi             # MPI executable
make cuda            # FP64 CUDA executable
make cuda-mixed      # Mixed FP32/FP64 CUDA executable
make test-cuda-mixed # All geometries/integrators plus restart/dipole GPU test
make benchmark        # Kernel benchmark
make benchmark-backends # CPU serial/OpenMP, MPI, and CUDA backend benchmarks
```

Make outputs are under `build/make/`; CMake outputs are under the selected build directory.
They are alternative ways to build the same source tree. Make defaults to `CUDA_ARCH=all`.
Use `make cuda cuda-mixed CUDA_ARCH=native` for the GPUs visible on the build host, or pass an
explicit target such as `CUDA_ARCH=sm_86`. Choose a fresh `BUILD_DIR` when changing Make flags.

## Performance benchmark

The following benchmark measures complete fixed-step RK4 updates of the infinite-plane model at
different vortex counts. Lower timestep time is better. Each point is the median of three to five
calibrated trials; error bars span the observed minimum and maximum. The speedup panel uses the
serial CPU result as its 1.0 baseline; the timing panel shows unnormalized timestep times.

![CPU, MPI, and CUDA backend scaling](benchmarks/backend_scaling.svg)

These results were measured on an AMD Ryzen 9 9900X and NVIDIA GeForce RTX 5070 using one serial
CPU core, 12 OpenMP threads, 12 single-threaded MPI ranks, or one GPU. FP64 CUDA narrows the CPU
gap as $N$ grows but does not cross over. The mixed backend crosses OpenMP between
$N=4,096$ and $N=8,192$, reaching about 25.2 billion pair interactions per second at the
largest size. The RTX 5070 reports a 64:1 FP32-to-FP64 throughput ratio, which makes interaction
precision decisive for this direct-sum kernel. These are machine- and implementation-specific
results, not a general ranking of the programming models.

At $N=65,536$, OpenMP, MPI, FP64 CUDA, and mixed CUDA are respectively about 7.8x, 7.7x, 5.2x,
and 21.8x faster than one CPU core. For the practical comparison with the best CPU configuration,
mixed CUDA is about 2.8x faster than CPU/OpenMP at that size.

The sustained checks use three 60-second timed trials after a calibrated warm-up:

| Vortices | CPU serial | CPU/OpenMP | MPI | CUDA FP64 | CUDA mixed |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 230.9 ms | 29.17 ms | 29.73 ms | 67.22 ms | 20.41 ms |
| 65,536 | 14.85 s | 1.844 s | 1.928 s | 2.881 s | 0.681 s |

The timed region contains only repeated RK4 steps. Process/MPI startup, CUDA context creation,
allocation, state upload, warm-up, final download, checksums, and file output are excluded. See
[`benchmarks/`](benchmarks/) for raw trial data, full system metadata, build/run instructions, and
the plotting script.

### CPU thread scaling

The CPU sweep uses 1, 2, 4, 6, 8, 12, and 24 OpenMP threads and a serial reference from
the same Release build. Up to 12 threads use distinct physical cores. The 24-thread runs
use both SMT hardware threads per core. Points are medians of three trials.

![CPU thread scaling](benchmarks/thread_scaling.svg)

| Vortices | Lowest-median OpenMP thread count | Time per step (ms) |
| ---: | ---: | ---: |
| 256 | 12 | 0.032 |
| 512 | 12 | 0.099 |
| 1,024 | 12 | 0.357 |
| 2,048 | 12 | 1.360 |
| 4,096 | 12 | 5.312 |
| 8,192 | 12 | 20.892 |
| 16,384 | 12 | 82.225 |
| 32,768 | 12 | 391.107 |
| 65,536 | 24 | 1665.711 |

## Run a simulation

All backends receive a parameter file as their optional first argument; with no argument, they
use `params.txt`.

```bash
./build/release/point_vortex_cpu run.params
mpirun -n 4 ./build/release/point_vortex_mpi run.params
./build/release/point_vortex_cuda run.params
./build/release/point_vortex_cuda_mixed run.params
```

Start with the CPU backend when checking a new input. The CPU executable uses OpenMP when it was
compiled with support and the population is sufficiently large. Set `numThreads` in the parameter
file, or use `OMP_NUM_THREADS`; a positive `numThreads` takes precedence.

MPI distributes target-vortex calculations across ranks while retaining the complete source state
on each rank. Only rank zero writes output. In a hybrid MPI/OpenMP run, choose ranks × threads to
fit the available CPU cores:

```bash
OMP_NUM_THREADS=8 mpirun -n 2 ./build/release/point_vortex_mpi run.params
```

The CUDA backend requires an NVIDIA GPU, driver, and CUDA toolkit. It keeps vortex state and
RK4/DOPRI5 stages on the GPU between output events, avoiding per-stage host/device transfers.
The host synchronizes state only for output, diagnostics, checkpoints, and enabled dipole
processing. This uses additional GPU memory for the integration-stage buffers.

`point_vortex_cuda_mixed` is a complete alternative CUDA backend. It supports all four geometries,
RK4 and DOPRI5, generated or file-based initial conditions, output, checkpoints/restarts, and
dipole processing. Positions, Runge--Kutta stages, timestep combinations, and DOPRI5 error control
remain FP64. Coordinate differences are formed in FP64, while the pair-interaction transcendental
functions, denominators, products, and four-way velocity accumulation use FP32. Geometry-specific
kernel specializations avoid a boundary-condition branch in the inner pair loop.

The mixed backend trades numerical precision for throughput and is therefore an explicit opt-in
executable, not a replacement for `point_vortex_cuda`. In the validation suite, a 1,024-vortex
alternating-sign ring after 100 RK4 steps differed from the FP64 CPU reference by
$3.9\times10^{-9}$ in maximum position and $1.15\times10^{-4}$ in relative velocity L2 norm. The
four-geometry RK4/DOPRI5 matrix had maximum position error below $3.2\times10^{-10}$ and relative
velocity L2 error below $1.9\times10^{-7}$ for its test problem. Validate the error on each
scientific workload, especially for close encounters or cancellation-sensitive configurations.

## Parameter files

Each non-empty line is `key value`; `#` starts a comment. Keys are case-sensitive. Paths cannot
contain whitespace. Invalid or unknown settings stop the run rather than being ignored.

```text
# Minimal two-vortex run
N 2
initialCondition dipole
boundaryCondition infinite
integrator rk4
timeStep 0.001
endTime 0.1
outputTime 0.02
runDirectory runs/my-two-vortex-case
```

Most-used settings:

| Setting | Values / default | Purpose |
|---|---|---|
| `initialCondition` | `ring` | `random`, `ring`, `single`, `dipole`, or `file` |
| `N` | `100` | Population for `random`/`ring`; ignored for fixed, file, and checkpoint input |
| `boundaryCondition` | `infinite` | `infinite`, `periodic_x`, `periodic`, or `disk` |
| `integrator` | `dopri5` | `rk4` or adaptive `dopri5` |
| `timeStep`, `endTime` | `0.001`, `1.0` | Initial/fixed step and final simulation time |
| `outputTime` | `0.1` | Trajectory interval; final state is always saved |
| `diagnosticsTime`, `checkpointTime` | `outputTime` | Optional independent output intervals |
| `coreRadius` | `0.0` | Infinite-plane regularization radius |
| `numThreads` | `0` | OpenMP thread count; zero defers to the runtime |
| `initialConditionFile` | unset | Required when `initialCondition file`; contains `x y circulation` rows |
| `dipoleRemoval` | `false` | Enable dipole-removal events |
| `dipoleRemovalDistance` | `0.01` | Lower separation cutoff |
| `dipoleRemovalInterval` | `0.0` | Zero checks every accepted step; positive values set an independent time interval |
| `dipoleRemovalUpper` | `false` | Also remove closest-first matched dipoles above the upper distance |
| `dipoleRemovalUpperDistance` | `1.0` | Upper separation cutoff; must exceed `dipoleRemovalDistance` |
| `dipoleReinjection` | `none` | `none`, `independent`, or `paired`; bounded domains only |
| `restartFile` | unset | Checkpoint to restore; overrides the initial condition |
| `runDirectory` | `runs/default` | Self-contained output root for this simulation |
| `overwriteRun` | `false` | Replace this directory's managed solver output |

For a plane periodic only in $x$, select `periodic_x` and set `boxLengthX`; $y$ remains unbounded
and total circulation need not vanish. For a periodic box, set `boxLengthX`, `boxLengthY`
(currently equal), and optionally `periodicImageLayers`; total circulation must be zero. For a
disk, set `diskRadius`; every vortex must remain strictly inside it. `absoluteTolerance`,
`relativeTolerance`, `minimumTimeStep`, and `maximumTimeStep` control adaptive DOPRI5. See the
commented [`params.txt`](params.txt) for every supported setting, including dipole removal and
reinjection.

## Equations of motion

Vortex $i$ has position $\boldsymbol r_i=(x_i,y_i)$ and constant
circulation $\Gamma_i$. For every geometry the solver advances

```math
\frac{d\boldsymbol r_i}{dt}
=\sum_j\Gamma_j\,\boldsymbol K_\Omega
  (\boldsymbol r_i,\boldsymbol r_j),
\qquad i=1,\ldots,N,
```

where the kernel $\boldsymbol K_\Omega$ is selected by
`boundaryCondition`.

### Infinite plane

For `boundaryCondition infinite`, the implemented regularized Biot–Savart
equations are

```math
\begin{aligned}
\frac{dx_i}{dt}
  &=-\frac{1}{2\pi}\sum_{j\ne i}\Gamma_j
    \frac{y_i-y_j}{r_{ij}^2+\varepsilon^2},\\
\frac{dy_i}{dt}
  &= \frac{1}{2\pi}\sum_{j\ne i}\Gamma_j
    \frac{x_i-x_j}{r_{ij}^2+\varepsilon^2},\\
r_{ij}^2&=(x_i-x_j)^2+(y_i-y_j)^2.
\end{aligned}
```

Here $\varepsilon=\texttt{coreRadius}$. Setting $\varepsilon=0$ gives
the singular point-vortex model. The Hamiltonian reported by the infinite
plane diagnostics is

```math
H=-\frac{1}{4\pi}\sum_{i<j}\Gamma_i\Gamma_j
  \log\!\left(r_{ij}^2+\varepsilon^2\right).
```

### Periodic in one direction

For `boundaryCondition periodic_x`, the $x$ direction has period
$L=\texttt{boxLengthX}$ and the $y$ direction is unbounded. This is the
singly periodic plane, topologically a cylinder. Define

```math
X_{ij}=\frac{2\pi}{L}\operatorname{remainder}(x_i-x_j,L),
\qquad
Y_{ij}=\frac{2\pi}{L}(y_i-y_j).
```

Summing the infinite row of periodic images with
$\sum_n(z+nL)^{-1}=(\pi/L)\cot(\pi z/L)$ gives the exact real-valued kernel

```math
\begin{aligned}
\frac{dx_i}{dt}
  &=-\frac{1}{2L}\sum_{j\ne i}\Gamma_j
    \frac{\sinh Y_{ij}}{\cosh Y_{ij}-\cos X_{ij}},\\
\frac{dy_i}{dt}
  &= \frac{1}{2L}\sum_{j\ne i}\Gamma_j
    \frac{\sin X_{ij}}{\cosh Y_{ij}-\cos X_{ij}}.
\end{aligned}
```

No image truncation or zero-total-circulation constraint is needed, so this
kernel costs $O(N^2)$. The implementation uses scaled expressions at large
$|Y_{ij}|$ to avoid hyperbolic-function overflow. Its reported Hamiltonian is

```math
H=-\frac{1}{4\pi}\sum_{i<j}\Gamma_i\Gamma_j
  \log\!\left(\cosh Y_{ij}-\cos X_{ij}\right),
```

which is defined up to the usual circulation-dependent additive constant.

### Square periodic box

For `boundaryCondition periodic`, the current implementation requires
$L_x=L_y=L$ and $\sum_i\Gamma_i=0$. Define

```math
\kappa=\frac{2\pi}{L},
\qquad
X_{ij}=\kappa\,\operatorname{remainder}(x_i-x_j,L),
\qquad
Y_{ij}=\kappa\,\operatorname{remainder}(y_i-y_j,L).
```

The truncated Weiss–McWilliams image sum used by the code is

```math
\begin{aligned}
\frac{dx_i}{dt}
  &=-\frac{1}{2L}\sum_j\Gamma_j\sin Y_{ij}
    \sum_{n=-M}^{M}
    \frac{1}{\cosh(X_{ij}-2\pi n)-\cos Y_{ij}},\\
\frac{dy_i}{dt}
  &= \frac{1}{2L}\sum_j\Gamma_j\sin X_{ij}
    \sum_{n=-M}^{M}
    \frac{1}{\cosh(Y_{ij}-2\pi n)-\cos X_{ij}}.
\end{aligned}
```

The singular $j=i,n=0$ contribution is omitted. Here
$L=\texttt{boxLengthX}=\texttt{boxLengthY}$ and
$M=\texttt{periodicImageLayers}$. Larger $M$ retains more periodic image
layers at greater $O(N^2M)$ cost. This is the
[Weiss–McWilliams square-torus construction](https://atoc.colorado.edu/~jweiss/website/publications/WeissMcWilliams1991.pdf).

The periodic geometry requires `periodicImageLayers` between 6 and 64 (default 8).
Six layers bring the omitted velocity terms below FP64 roundoff on the fundamental box;
smaller counts are rejected because the complementary sums and Hamiltonian can otherwise
report energy drift that cannot be reduced by decreasing the integration timestep.

### Circular disk

For `boundaryCondition disk`, let $R=\texttt{diskRadius}$, require
$|\boldsymbol r_i|<R$, and define the inverse image

```math
\boldsymbol r_j^*=\frac{R^2}{|\boldsymbol r_j|^2}\boldsymbol r_j.
```

With $\boldsymbol J(a,b)=(-b,a)$, the circle-theorem velocity is

```math
\frac{d\boldsymbol r_i}{dt}
=\frac{1}{2\pi}\boldsymbol J\!\left[
  \sum_{j\ne i}\Gamma_j
    \frac{\boldsymbol r_i-\boldsymbol r_j}
         {|\boldsymbol r_i-\boldsymbol r_j|^2}
  -\sum_j\Gamma_j
    \frac{\boldsymbol r_i-\boldsymbol r_j^*}
         {|\boldsymbol r_i-\boldsymbol r_j^*|^2}
  \right].
```

The second sum includes the vortex's own opposite-sign image and enforces an
impermeable circular wall. The implementation evaluates this term in an
algebraically equivalent form that stays finite when a source is at the disk
center.

### Parameters and non-Hamiltonian events

| Symbol | Parameter key | Meaning |
|---|---|---|
| $N$ | `N` | Built-in initial vortex count |
| $\Gamma_i$ | third initial-condition column | Circulation of vortex $i$ |
| $\varepsilon$ | `coreRadius` | Infinite-plane regularization radius |
| $L_x,L_y$ | `boxLengthX`, `boxLengthY` | Periodic lengths; `periodic_x` uses only $L_x$ |
| $M$ | `periodicImageLayers` | Doubly periodic image-sum truncation |
| $R$ | `diskRadius` | Circular-domain radius |
| $\Delta t,t_{\mathrm{end}}$ | `timeStep`, `endTime` | Initial/fixed step and final time |
| tolerances | `absoluteTolerance`, `relativeTolerance` | Adaptive DOPRI5 error controls |

There is no continuous forcing or viscous damping term in these ODEs.
`dipoleRemoval`, `dipoleRemovalDistance`, and `dipoleReinjection` instead
define discrete population events. `dipoleRemovalInterval` selects their
schedule: zero checks after every accepted timestep, while a positive value
uses an independent physical-time interval. The integrator lands exactly on
scheduled removal times. These events can change circulation moments and the
Hamiltonian; they are recorded in the diagnostics and should not be interpreted
as part of the conservative point-vortex equations.

When `dipoleRemovalUpper` is enabled, the closest-first matching also removes
opposite-sign pairs farther apart than `dipoleRemovalUpperDistance`. This models
large-scale dissipation when like-signed vortices have clustered into separated
regions. The same `dipoleReinjection` setting applies to lower- and upper-cutoff
events. Diagnostics report their combined count in `removed_pairs` and the
upper-cutoff subset in `removed_upper_pairs`.

For permanent removal (`dipoleReinjection none`) in a periodic box, only pairs with exactly
equal-and-opposite circulations are eligible, preserving the required zero total circulation.
With reinjection, unequal opposite-sign strengths remain eligible because their original
circulations are restored. Matching uses a spatial nearest-neighbor search and a heap with
`O(N)` storage, preserving global closest-first order and index-based ties without storing
every possible pair. Search time depends on the spatial distribution and can degrade for
degenerate configurations.

Without removal events, circulation and Hamiltonian are reported for every
geometry. The diagnostics additionally treat both linear impulses as relevant
for `infinite`, `periodic_x`, and `periodic`, and angular impulse as relevant
for `infinite` and `disk`. CSV files retain every invariant column so their
schema remains identical across geometries; console and notebook displays
select the geometry-appropriate subset.

## Initial conditions

Built-in initial conditions are geometry-aware. `random` samples inside the periodic box or disk
(and uses finite sampling extents in unbounded directions), while `ring`, `single`, and `dipole`
use geometry-appropriate scales. Every generated state is checked against the selected domain.

Provide a plain text file with one `x y circulation` row per vortex (whitespace or commas are
accepted), then select `file` and set `initialConditionFile`:

```text
# initial.dat
-1.0, 0.0,  1.0
 1.0, 0.0, -1.0
```

```text
initialCondition file
initialConditionFile initial.dat
```

File-loaded states are validated as well: periodic coordinates must lie in the fundamental box,
disk coordinates must lie strictly inside the circle, and fully periodic states must have zero
total circulation. Invalid input stops before the run begins.

Or build and use the generator:

```bash
cmake --build build/release --target point_vortex_initial --parallel
./build/release/point_vortex_initial \
  --geometry periodic --case random --count 400 --seed 20261376 \
  --box-length 2 --min-separation 0.01 --output runs/periodic_n400/initial_n400.dat
```

The generator supports all four geometries and the `single`, `pair`, `dipole`, `ring`, and
`random` cases, records geometry
metadata, and refuses incompatible solver settings. Full options and examples are in
[`initial_conditions/README.md`](initial_conditions/README.md).

## Output, run records, and restarting

Every simulation writes to a self-contained run directory. `runDirectory` defaults to
`runs/default`; give each experiment a descriptive directory:

```text
runDirectory runs/periodic_n400
```

The solver creates this fixed layout, which keeps each experiment's outputs together.

```text
runs/periodic_n400/
├── trajectory.csv
├── diagnostics.csv
├── checkpoints/
├── resolved_parameters.txt
└── segments/
    └── segment_00000001/
        ├── resolved_parameters.txt
        └── input_parameters.txt
```

`resolved_parameters.txt` records the validated settings, resolved output paths, selected
backend, and available runtime details (OpenMP threads, MPI ranks, or CUDA device). Every fresh
run, restart, or branch gets a new numbered segment record, retaining the provenance of the
invocation even when the top-level record is updated. A run directory that already contains solver
output is rejected by default. Set `overwriteRun true` only when intentionally replacing its
trajectory, diagnostics, checkpoints, and provenance records; unrelated files in that directory
are not removed.

Records include adaptive tolerances, timestep bounds, the actual starting population (`N`),
the requested population (`requestedN`), and the timestep restored or selected at startup.
Each segment also preserves a copy of the original parameter file. Inputs at managed output
destinations, or inside the `checkpoints/` and `segments/` trees, are rejected before cleanup.
Branch a restart into a new run directory to preserve its source checkpoint.

Hamiltonian pair sums use OpenMP when enabled. MPI computes each energy once on root and
broadcasts the result; CUDA diagnostics use the parallel CPU implementation. Set
`diagnosticsTime` independently when energy calculations are a significant part of runtime.

Every backend writes the same portable formats:

| Output | Location | Notes |
|---|---|---|
| Trajectory | `runDirectory/trajectory.csv` | `time,frame,index,x,y,circulation,u,v` rows |
| Diagnostics | `runDirectory/diagnostics.csv` | Invariants, drift, and dipole-event counts |
| Checkpoints | `runDirectory/checkpoints/checkpoint_*.dat` | Versioned restart state |

Trajectory, diagnostics, and checkpoint intervals are simulation time, not wall-clock time.
The solver always saves the initial and final states.

To branch from a checkpoint, create a new parameter file with a new run directory:

```text
restartFile runs/periodic_n400/checkpoints/checkpoint_00000005.dat
endTime 2.0
runDirectory runs/periodic_n400_branch
```

The geometry, integrator, core radius, and dipole settings must match the checkpoint. The
restart begins new CSV files; it does not append to the source trajectory. `frame` is a
monotonically increasing output-event identifier stored in trajectory, diagnostics, and
checkpoints. It lets analysis join streams reliably when their independent schedules coincide;
gaps in an individual CSV mean that stream was not scheduled at that event.

## Analysis and movies

The plotting notebooks read a complete run directory, infer its geometry and box from
`resolved_parameters.txt`, and write figures beneath that run by default. Open the notebooks and
edit their clearly marked **Configuration** cells:

```bash
jupyter lab scripts/vortices.ipynb scripts/diagnostics.ipynb
python3 scripts/movie_vortices.py --run-dir runs/periodic_n400 \
  --output runs/periodic_n400/figures/vortices.mp4
```

The configuration notebook can override the geometry, the singly periodic length, square or
rectangular periodic display box, disk radius, and explicit viewing limits. The movie exposes
equivalent command-line options.
Frame selection, GIF/MP4 output, diagnostics ranges, smoothing, dependencies, and more examples
are documented in [`scripts/README.md`](scripts/README.md).

## Test and validate changes

Run the CMake test suite after changes to solver code:

```bash
ctest --test-dir build/release --output-on-failure
```

Optional backend comparisons require the corresponding executable/toolchain:

```bash
python3 tests/backend_consistency.py \
  ./build/release/point_vortex_cpu ./build/release/point_vortex_cuda
python3 tests/backend_consistency.py \
  ./build/release/point_vortex_cpu mpirun -n 2 ./build/release/point_vortex_mpi
python3 tests/mixed_precision_consistency.py \
  ./build/release/point_vortex_cpu ./build/release/point_vortex_cuda_mixed
```

`tests/tests.cpp` covers core numerical behavior; `tests/audit_tests.cpp` targets numerical edge
cases; `tests/output_integration.py` covers output and restart workflows. The analysis and movie
smoke tests can be run with `python3 tests/tooling_tests.py build/release` when their Python
dependencies are installed. The CUDA tests cover every geometry with both integrators; the mixed
test additionally covers a checkpoint/restart plus dipole-removal/reinjection workflow. To
register them with CTest, configure with `-DPOINT_VORTEX_CUDA_TESTS=ON` on a machine with an
accessible NVIDIA GPU.

With `-DPOINT_VORTEX_MPI_TESTS=ON`, CTest registers the two-rank backend matrix under the `mpi` label.
Use `ctest --test-dir build/release -LE 'mpi|cuda'` for checks that need neither an MPI launch
nor a GPU. Regression coverage includes adaptive disk-domain recovery, input preservation,
periodic neutrality, converged image sums, parallel energies, and spatial dipole matching
against a small all-pairs reference.

## Limitations

- Velocity evaluation is direct `O(N^2)` (`O(N^2 M)` for the doubly periodic image sum); MPI
  still replicates the source arrays on each rank.
- CUDA keeps velocity evaluation and RK4/DOPRI5 integration on the device; diagnostics and file
  I/O remain host-side, and the stage buffers increase GPU-memory use.
- Mixed-precision CUDA has FP32 interaction range and accuracy; use the FP64 CUDA or CPU backend
  when the workload does not tolerate its measured, problem-dependent error.
- Doubly periodic dynamics currently requires a square, zero-net-circulation domain;
  `periodic_x` has neither restriction on the unbounded direction nor a neutrality requirement.
- Dipole reinjection is not defined for the unbounded `infinite` and `periodic_x` geometries.
- Core regularization is available only for the infinite plane.
- Singular encounters, disk-boundary violations, and non-finite states stop the run.

## Version history

These versions were assigned retrospectively to the main development milestones;
the dates below are the dates of the tagged commits.

| Version | Date | Changes |
| --- | --- | --- |
| `v0.7.0` | 2026-10-04 | Added a complete mixed-precision CUDA backend, reproducible multi-backend benchmarks and performance plots; introduced typed configuration values and separated simulation orchestration from the entry point. |
| `v0.6.0` | 2026-09-28 | Added large-scale dissipation through dipole removal and optional reinjection, including checkpoint/restart support and tests. |
| `v0.5.0` | 2026-09-24 | Added cylindrical geometry (a plane periodic in one direction) across the solver, initial-condition tools, plotting/movie tools and backend tests. |
| `v0.4.0` | 2026-09-16 | Added reusable plotting helpers, diagnostics notebooks and vortex movie generation. |
| `v0.3.0` | 2026-09-08 | Standardized recorded data and checkpoint structures, expanded output integration tests and refactored the solver internals. |
| `v0.2.0` | 2026-09-04 | Added the NVIDIA CUDA implementation and its build and test support. |
| `v0.1.0` | 2026-09-03 | Introduced the modern dependency-light C++20 point-vortex solver with common parameter, integration and output infrastructure. |

## License and citation

Copyright (c) 2022–2026 Jason Laurie. This project is distributed under the
[BSD 3-Clause License](LICENSE). Third-party dependencies remain subject to
their own license terms.

If this software contributes to research or a publication, please cite it
using the metadata in [`CITATION.cff`](CITATION.cff).
