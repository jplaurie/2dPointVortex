# Backend benchmarks

The backend benchmark measures complete fixed-step RK4 updates for the infinite-plane model. Each
step performs four direct all-pairs velocity evaluations. The timed interval starts only after
backend construction, memory allocation, CUDA context creation/state upload, and warm-up steps.
The final CUDA download and checksum are also outside the timed interval.

With MPI and CUDA toolchains available, configure and build the full benchmark suite:

```bash
cmake -S . -B build/benchmarks -DCMAKE_BUILD_TYPE=Release
cmake --build build/benchmarks --parallel --target \
  point_vortex_backend_benchmark_serial \
  point_vortex_backend_benchmark_cpu \
  point_vortex_backend_benchmark_mpi \
  point_vortex_backend_benchmark_cuda \
  point_vortex_backend_benchmark_cuda_mixed
```

Run five calibrated trials at each problem size and plot the results:

```bash
python3 benchmarks/run_benchmarks.py --output benchmarks/local_results.csv \
  --metadata benchmarks/local_system.json
python3 benchmarks/plot_benchmarks.py --input benchmarks/local_results.csv \
  --metadata benchmarks/local_system.json --output-prefix benchmarks/local_scaling
```

By default CPU/OpenMP uses one thread per detected physical core, MPI uses the same number of
single-threaded ranks, CPU serial uses a library compiled without OpenMP, and both CUDA modes use
one GPU. Override the parallel CPU choices with `--cpu-threads` and `--mpi-ranks`. Use
`--backends` to restrict the run to the executables you built. The harness writes raw trials to
the results CSV and machine details, build details, and timing exclusions to the metadata JSON.

The plot's timing panel reports absolute RK4 step time. Its speedup panel is normalized by the
single-core `CPU serial` backend, which is the conventional baseline for total parallel speedup.

The checked-in plot extends the default sweep to larger populations with three five-second scout
trials:

```bash
python3 benchmarks/run_benchmarks.py --resolutions 16384 32768 65536 --trials 3 \
  --target-seconds 5 --warmup-seconds 1 \
  --output benchmarks/results_large.csv \
  --metadata benchmarks/system_large.json --overwrite
python3 benchmarks/plot_benchmarks.py \
  --input benchmarks/results.csv benchmarks/results_large.csv \
          benchmarks/results_serial_mixed.csv benchmarks/results_serial_mixed_large.csv
```

For the sustained high-resolution check, use one-minute timed trials and a time-calibrated warm-up.
This makes clock settling and thermal effects visible at the most expensive resolution:

```bash
python3 benchmarks/run_benchmarks.py --resolutions 65536 --trials 3 \
  --target-seconds 60 --warmup-seconds 5 \
  --output benchmarks/results_sustained_65536.csv \
  --metadata benchmarks/system_sustained_65536.json --overwrite
```

The repository also retains the corresponding one-minute check at `N=8192` so the short and
sustained measurements can be compared at both ends of the extended range. The serial CPU and
mixed-CUDA trials at that size can be reproduced with:

```bash
python3 benchmarks/run_benchmarks.py --backends serial cuda_mixed \
  --resolutions 8192 --trials 3 --target-seconds 60 --warmup-seconds 5 \
  --output benchmarks/results_serial_mixed_sustained_8192.csv \
  --metadata benchmarks/system_serial_mixed_sustained_8192.json --overwrite
```

Serial CPU and mixed-CUDA sustained results are stored in the matching
`results_serial_mixed_sustained_8192.csv` and `results_serial_mixed_sustained_65536.csv` files.

## CPU thread sweep

The checked-in [thread results](thread_results.csv) and [system metadata](thread_system.json)
cover 1, 2, 4, 6, 8, 12, and 24 OpenMP threads and a serial reference from the same Release
build. On Linux the runner assigns one logical CPU per physical core before using SMT
siblings. The plot uses medians of three trials and shows the observed timing range.

After building the serial and OpenMP benchmark targets, run the two sets of vortex counts
and plot them together. The larger cases allow a single timed and warm-up
step because one step at 65,536 vortices can already exceed the timing target.

```bash
python3 benchmarks/run_benchmarks.py --backends serial cpu --cpu-thread-counts 1 2 4 6 8 12 24 \
  --trials 3 --output /tmp/pv-thread-small.csv --metadata /tmp/pv-thread-small.json
python3 benchmarks/run_benchmarks.py --backends serial cpu --cpu-thread-counts 1 2 4 6 8 12 24 \
  --resolutions 16384 32768 65536 --trials 3 --warmup-steps 1 --minimum-timed-steps 1 \
  --output /tmp/pv-thread-large.csv --metadata /tmp/pv-thread-large.json
python3 benchmarks/plot_benchmarks.py --input /tmp/pv-thread-small.csv /tmp/pv-thread-large.csv \
  --metadata /tmp/pv-thread-small.json --output-prefix benchmarks/thread_scaling
```
