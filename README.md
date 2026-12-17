# ucmf

PyTorch solvers for sparse recovery and acoustic source mapping via covariance matrix fitting (CMF).

```bash
uv sync  # add --extra train for training
```

## Sparse recovery

```python
import torch
from ucmf import FISTA  # ISTA has the same interface
from ucmf.optim.operator import MatrixMult

A = torch.eye(3)  # sensing matrix (m, n)
y = torch.tensor([[1.0, 0.0, 0.5]])  # measurements (batch, m)
with torch.no_grad():
    x = FISTA(nonnegative=True)(y, operator=MatrixMult(A), lam=0.01, t=100)
```

The objective is `||y - Ax||² / (2m) + lam * ||x||₁`. Operators can be shared or batched:
`MatrixMult` for dense matrices, `CMFDictionary` for dense CMF, or `CMFPropagation` for matrix-free CMF.
The solvers support CPU/CUDA, warm starts, and callbacks for early stopping and collecting iterates.

## Unfolded models

`AdaLFISTA` and `AdaLFISTASW` learn per-iteration steps and thresholds; `NA_` variants predict them per sample.
`AdaLFISTAR` and `AdaLFISTASWR` use reduced weights for CMF.

```python
from ucmf import NA_AdaLFISTASW
from ucmf.optim import generalized_mutual_coherence
from ucmf.scaling import normalize_operator, to_source

D, norms = normalize_operator(MatrixMult(A))
model_kwargs = dict(num_measurements=A.shape[0], gamma_init=0.3, theta_init=0.01)
model = NA_AdaLFISTASW(**model_kwargs)
model.init_normalizers(y, D)  # once for a fresh NA model
q = to_source(model(y, operator=D, t=10), norms)
mu = generalized_mutual_coherence(model.gram_matrix(D, normalize_diagonal=True))  # relative coupling
```

## Training

`ucmf.train` trains stage by stage with `nmse`, `lasso`, `bic`, or cross-validation (`cv`).

```python
from ucmf.train import TrainingConfig, train_model

config = TrainingConfig(
    model_name='NA_AdaLFISTASW', model_kwargs=model_kwargs,
    operator_name='MatrixMult', operator_kwargs={'matrix': A},
    device='cpu', compile=False,
)
result = train_model(config, y_train=y_train, y_val=y_val, q_train=q_train, q_val=q_val)  # NMSE needs targets
```

## Acoular integration

Acoular's solvers dispatch to registered *backend functions*. A backend function solves one
frequency bin of the scaled problem and is registered for a solver family. For
`FISTALassoSolver` (family `'fista_lasso'`), Acoular calls it with the scaled dictionary and data,
`alpha` (already multiplied by the zero threshold), `nonnegative`, the solver's `n_iter` and a
copy of its `backend_kwargs`, and expects a `SolverOutput`: the `solution` plus an optional
`info` dict with backend diagnostics. A minimal ucmf FISTA backend that stops early via
`SolutionChangeStopper` and reports its iteration count in `info`:

```python
import acoular as ac
from acoular.solvers import SolverOutput, register_solver_backend
import torch
from ucmf import FISTA
from ucmf.optim import SolutionChangeStopper
from ucmf.optim.operator import MatrixMult

def my_fista_backend(dictionary, data, alpha, nonnegative, n_iter, backend_kwargs):
    stopper = SolutionChangeStopper(tol=backend_kwargs.get('tol', 1e-6))  # checks every 100 steps
    operator = MatrixMult(torch.as_tensor(dictionary))
    with torch.no_grad():  # objective ||y - A x||² / (2 m) + alpha ||x||₁ equals Acoular's
        fista = FISTA(nonnegative=nonnegative, callbacks=[stopper])
        x = fista(torch.as_tensor(data), t=n_iter, operator=operator, lam=alpha)
    info = {'num_steps': stopper.num_steps, 'converged': stopper.converged}
    return SolverOutput(solution=x[0].cpu().numpy(), info=info)

register_solver_backend('fista_lasso', 'my_fista', my_fista_backend, dependency='torch')
```

The backend is selected by name, so switching to PyLops only needs `solver.backend = 'pylops'`
(`backend_kwargs` and `info` keys are backend-specific). `n_iter` and `backend_kwargs` are part
of the solver digest:

```python
from acoular.solvers import FISTALassoSolver, L1RegularizedLeastSquaresProblem

solver = FISTALassoSolver(backend='my_fista', n_iter=5000, backend_kwargs={'tol': 1e-5})
problem = L1RegularizedLeastSquaresProblem(
    solver=solver, alpha=1e-3, nonnegative=True, dictionary_scaling='unit_l2'
)
bf = ac.BeamformerCMF(freq_data=ps, steer=st, problem=problem)  # frequency data and steering vector
```

`problem.solve(dictionary, data)` returns the `SolverOutput` of one frequency bin. For a
beamformer, Acoular keeps the `info` per frequency index if collection is enabled (a private
trait; with caching, bins loaded from the cache are not solved and have no `info`). This shows
which bins hit `n_iter` before converging:

```python
ac.config.global_caching = 'none'
bf._collect_solver_info = True
Lm = ac.L_p(bf.synthetic(8000, 3))
for i, info in sorted(bf._solver_info.items()):
    print(f"{ps.fftfreq()[i]:.0f} Hz: {info['num_steps']} steps, converged={info['converged']}")
# three sources of examples/sparse_recovery.py:
# 7200 Hz: 2900 steps, converged=True
# 7600 Hz: 2400 steps, converged=True ...
```

`import ucmf.acoular` registers such a backend as `'ucmf'`
([`src/ucmf/acoular.py`](src/ucmf/acoular.py)). Its `backend_kwargs` are `device`, `precision`
(`'float64'` or `'float32'`), a warm start `x0`, and early-stopping options of
`SolutionChangeStopper` (`tol`, `check_every`, ...).

**Example:** `uv run python examples/sparse_recovery.py` compares LassoLars with `FISTALassoSolver`
using the registered `'ucmf'` backend on three sources and writes the source maps to
`docs/images/three_sources_cmf.png` (CUDA required for the `'ucmf'` backend):

![Source maps of three sources solved with LassoLars and FISTA via the ucmf backend](docs/images/three_sources_cmf.png)

**Benchmarks:** [PyLops comparison](docs/benchmarks/solvers.md) · [CMF operators](docs/benchmarks/operators.md) · [Training](docs/benchmarks/training.md)

[Architecture](docs/architecture.md) · [FA2026 migration](docs/migration.md)
