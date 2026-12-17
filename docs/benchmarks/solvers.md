# Benchmark: ucmf vs. PyLops

[`examples/benchmark_solvers.py`](../../examples/benchmark_solvers.py) compares the
solver time (including step-size computation and data transfer, excluding CSM
and dictionary assembly) of ucmf and PyLops FISTA on the same problem, both run
via Acoular's `FISTALassoSolver` (backends `'ucmf'` and PyLops): 1000 iterations per
frequency bin without early stopping, 5 frequency bins, dictionary of 4032 × 1681.
PyLops has no non-negativity constraint, so both use `nonnegative=False`. PyLops gets
ucmf's default step size (its `alpha = gamma / m`), so both run identical iterations.
Thread counts are set with `torch.set_num_threads` and threadpoolctl (Acoular sets
`OPENBLAS_NUM_THREADS=1` on import). Results on 2× Intel Xeon Silver 4214R (24 cores) and an RTX 3090:

| Implementation | Threads | Time [s] | Speed-up vs. PyLops (1 thread) | Rel. diff. to PyLops |
|---|---|---|---|---|
| PyLops | 1 | 55.78 | 1.0x | 0 |
| ucmf CPU float64 | 1 | 37.32 | 1.5x | 7.3e-14 |
| PyLops | 24 | 12.64 | 4.4x | 7.8e-14 |
| ucmf CPU float64 | 24 | 5.36 | 10.4x | 6.9e-14 |
| ucmf CUDA float64 | - | 1.00 | 55.7x | 6.6e-14 |
| ucmf CUDA float32 | - | 0.80 | 69.7x | 8.3e-04 |

Both implementations produce the same iterates up to rounding. ucmf is 1.5× faster
single-threaded and 2.4× faster multi-threaded than PyLops, and on the GPU another
5–7× faster than its own multi-threaded CPU run.
