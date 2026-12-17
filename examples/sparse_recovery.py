"""CMF of three synthetic sources with ucmf's FISTA as a registered Acoular backend.

Uses the three-source setup from Acoular's introductory examples and compares
Acoular's LassoLars solver with FISTALassoSolver dispatched to the registered
'ucmf' (PyTorch FISTA) backend on the same problem. The source maps are written to
docs/images/three_sources_cmf.png (shown in the README).

Run from the repository root: uv run python examples/sparse_recovery.py
"""

import time
from pathlib import Path

import acoular as ac
from acoular.solvers import FISTALassoSolver, L1RegularizedLeastSquaresProblem, LassoLarsSolver

import ucmf.acoular  # noqa: F401  # registers backend='ucmf' for FISTALassoSolver

import matplotlib.pyplot as plt

ac.config.global_caching = 'none'

# Simulate three sources in front of the 64-microphone array.
sfreq = 51200
num_samples = sfreq
mg = ac.MicGeom(file=Path(ac.__file__).parent / 'xml' / 'array_64.xml')
n1 = ac.WNoiseGenerator(sample_freq=sfreq, num_samples=num_samples, seed=1)
n2 = ac.WNoiseGenerator(sample_freq=sfreq, num_samples=num_samples, seed=2, rms=0.7)
n3 = ac.WNoiseGenerator(sample_freq=sfreq, num_samples=num_samples, seed=3, rms=0.5)
p1 = ac.PointSource(signal=n1, mics=mg, loc=(-0.1, -0.1, -0.3))
p2 = ac.PointSource(signal=n2, mics=mg, loc=(0.15, 0, -0.3))
p3 = ac.PointSource(signal=n3, mics=mg, loc=(0, 0.1, -0.3))
ts = ac.Mixer(source=p1, sources=[p2, p3])

# Define spectral processing, grid and steering vector.
ps = ac.PowerSpectra(source=ts, block_size=128, window='Hanning')
rg = ac.RectGrid(x_min=-0.2, x_max=0.2, y_min=-0.2, y_max=0.2, z=-0.3, increment=0.01)
st = ac.SteeringVector(grid=rg, mics=mg)

# Solve the same L1-regularized CMF problem with two solvers and time the full
# computation (including CSM and dictionary assembly). See benchmark_solvers.py
# for a solver-only runtime comparison. FISTA runs via the registered 'ucmf' backend:
# switching to PyLops is just FISTALassoSolver(backend='pylops', n_iter=2000).
solvers = {
    'LassoLars': LassoLarsSolver(),
    'FISTA (ucmf)': FISTALassoSolver(backend='ucmf', n_iter=500, backend_kwargs={'device': 'cuda'}),
}
plt.figure(figsize=(8, 3.5))
for i, (name, solver) in enumerate(solvers.items(), start=1):
    problem = L1RegularizedLeastSquaresProblem(
        solver=solver, alpha=0.01, nonnegative=True, dictionary_scaling='unit_l2'
    )
    bf = ac.BeamformerCMF(freq_data=ps, steer=st, problem=problem)
    start = time.perf_counter()
    Lm = ac.L_p(bf.synthetic(8000, 3))
    elapsed = time.perf_counter() - start

    plt.subplot(1, 2, i)
    plt.imshow(Lm.T, origin='lower', vmin=Lm.max() - 20, extent=rg.extent, interpolation='nearest')
    plt.colorbar()
    plt.title(f'{name} ({elapsed:.1f} s)')
plt.tight_layout()
out_file = Path(__file__).resolve().parent.parent / 'docs' / 'images' / 'three_sources_cmf.png'
plt.savefig(out_file, dpi=150)
print(f'wrote {out_file}')
plt.show()
