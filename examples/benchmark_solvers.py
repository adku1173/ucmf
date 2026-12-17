"""Runtime of ucmf's torch FISTA versus PyLops FISTA for CMF.

Solves the three-source CMF problem of ``sparse_recovery.py`` (third-octave
band at 8 kHz) with Acoular's ``FISTALassoSolver`` and a fixed number of iterations
without early stopping, once with the ``'ucmf'`` backend and once with PyLops.
PyLops has no non-negativity constraint, so both solve the same unconstrained
problem (``nonnegative=False``). Only the time spent inside the solvers is measured
(including step-size computation and data transfer); CSM computation and dictionary
assembly are excluded. CPU solvers run single- and multi-threaded, ucmf additionally
on CUDA if available.

Run from the repository root: uv run python examples/benchmark_solvers.py
"""

import time
from pathlib import Path

import acoular as ac
from acoular.solvers import (
    FISTALassoSolver,
    L1RegularizedLeastSquaresProblem,
    LeastSquaresSolver,
    SolverBase,
    register_solver_backend,
)
from acoular.solvers.backends.pylops_backends import pylops_fista_lasso_backend

import ucmf.acoular  # noqa: F401  # registers backend='ucmf' for FISTALassoSolver
from ucmf.optim.operator import MatrixMult
from ucmf.optim.utils import default_gamma_from_operator

import numpy as np
import torch
from threadpoolctl import threadpool_limits
from traits.api import Float, Instance

N_ITER = 1000
ac.config.global_caching = 'none'


def pylops_ucmf_step_backend(dictionary, data, alpha, nonnegative, n_iter, backend_kwargs):
    """PyLops FISTA with ucmf's default step size and without early stopping.

    PyLops' step ``x + a A.T (y - A x)`` with threshold ``eps a / 2`` equals the ucmf
    step ``x + gamma A.T (y - A x) / m`` with threshold ``gamma alpha`` for
    ``a = gamma / m`` (the PyLops backend sets ``eps = 2 m alpha``), so both run
    identical iterations.
    """
    step = float(default_gamma_from_operator(MatrixMult(torch.from_numpy(dictionary)))) / dictionary.shape[0]
    return pylops_fista_lasso_backend(dictionary, data, alpha, nonnegative, n_iter, {'alpha': step, 'tol': 0.0})


register_solver_backend('fista_lasso', 'pylops_ucmf_step', pylops_ucmf_step_backend, dependency='pylops')


class TimedSolver(LeastSquaresSolver):
    """Accumulate the time spent in the wrapped solver."""

    solver = Instance(SolverBase)
    elapsed = Float(0.0)

    def solve(self, problem, dictionary, data):
        start = time.perf_counter()
        output = self.solver.solve(problem, dictionary, data)
        self.elapsed += time.perf_counter() - start
        return output


# Three sources in front of the 64-microphone array; the CSM is computed once.
sfreq = 51200
mg = ac.MicGeom(file=Path(ac.__file__).parent / 'xml' / 'array_64.xml')
n1 = ac.WNoiseGenerator(sample_freq=sfreq, num_samples=sfreq, seed=1)
n2 = ac.WNoiseGenerator(sample_freq=sfreq, num_samples=sfreq, seed=2, rms=0.7)
n3 = ac.WNoiseGenerator(sample_freq=sfreq, num_samples=sfreq, seed=3, rms=0.5)
p1 = ac.PointSource(signal=n1, mics=mg, loc=(-0.1, -0.1, -0.3))
p2 = ac.PointSource(signal=n2, mics=mg, loc=(0.15, 0, -0.3))
p3 = ac.PointSource(signal=n3, mics=mg, loc=(0, 0.1, -0.3))
spectra = ac.PowerSpectra(source=ac.Mixer(source=p1, sources=[p2, p3]), block_size=128, window='Hanning')
ps = ac.PowerSpectraImport(csm=spectra.csm, frequencies=spectra.fftfreq())
rg = ac.RectGrid(x_min=-0.2, x_max=0.2, y_min=-0.2, y_max=0.2, z=-0.3, increment=0.01)
st = ac.SteeringVector(grid=rg, mics=mg)


def run(backend, **backend_kwargs):
    """Return the solver time and the CMF map of the third-octave band at 8 kHz."""
    timed = TimedSolver(solver=FISTALassoSolver(backend=backend, n_iter=N_ITER, backend_kwargs=backend_kwargs))
    problem = L1RegularizedLeastSquaresProblem(
        solver=timed, alpha=1e-9, nonnegative=False, dictionary_scaling='unit_l2'
    )
    bf = ac.BeamformerCMF(freq_data=ps, steer=st, problem=problem)
    result = bf.synthetic(8000, 3)
    return timed.elapsed, result


results = {}
for threads in (1, torch.get_num_threads()):
    torch.set_num_threads(threads)
    with threadpool_limits(limits=threads, user_api='blas'):
        results['PyLops', threads] = run('pylops_ucmf_step')
        results['ucmf CPU float64', threads] = run('ucmf')

if torch.cuda.is_available():
    for precision in ('float64', 'float32'):
        run('ucmf', device='cuda', precision=precision)  # CUDA/cuSOLVER initialization
        results[f'ucmf CUDA {precision}', '-'] = run('ucmf', device='cuda', precision=precision)

reference_time, reference = results['PyLops', 1]
print(f'{N_ITER} FISTA iterations per frequency bin')
print('| Implementation | Threads | Time [s] | Speed-up vs. PyLops (1 thread) | Rel. diff. to PyLops |')
print('|---|---|---|---|---|')
for (name, threads), (elapsed, result) in results.items():
    difference = np.linalg.norm(result - reference) / np.linalg.norm(reference)
    print(f'| {name} | {threads} | {elapsed:.2f} | {reference_time / elapsed:.1f}x | {difference:.1e} |')
