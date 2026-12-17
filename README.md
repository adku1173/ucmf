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

## Safeguarded IR-FISTA-B

```python
from ucmf import IRFISTAB

solver = IRFISTAB(positive=True, tol=1e-6)
with torch.no_grad():
    x_hat = solver(y, operator=operator, lam=0.01, t=100)
print(solver.diagnostics['status'], solver.diagnostics['natural_residual'])
```

**`t` counts outer working-set sweeps, not FISTA/ISTA proximal steps.** Each
unconverged row gets one reduced solve per sweep; batch rows are independent.
`positive=False` solves signed LASSO. The `nonnegative` constructor alias, when
provided, overrides `positive`. Positive warm starts are projected to `x >= 0`.
Only float32/float64 are accepted, strictly matching input/operator dtype/device.
`t=0` returns and globally certifies the prepared warm start. No Acoular import
is needed, including for `CMFPropagation`.

The normalized objective is unchanged: `||Ax-y||²/(2m) + lam*||x||₁`.
Source restriction never changes `m`. Reduced subproblems add
`delta/2 * ||z-anchor||²`, including **`delta*(v-anchor)`** in their gradient.
`delta=None` means `1e-3/m` (paper proximal weight `1e-3`); explicit `delta`
is already in normalized units, scalar or per-row, and may be zero.
Defaults: `tau=1e-4`, `inner_max_iter=100`, `inner_tol=0.1`,
`backtracking_factor=2`, `max_backtracking=60`, `min_lipschitz=1e-12`.
`gamma`, scalar or per-row, is only an initial inverse-curvature guess. Unlike
ISTA/FISTA, no spectral setup is performed: omitted gamma starts `L=max(1,floor)`.
Backtracking curvature never decreases within a reduced solve; the next outer
solve starts at `max(floor,last_L/2)`. Exhaustion/nonfinite arithmetic raises
`RuntimeError`, never a convergence claim. The quadratic energy test rescales
its displacement homogeneously to avoid squaring tiny values into zero.

Support is always retained; excluded zero coordinates can re-enter after each
full gradient scan. There is no top-K cap or permanent screening. Native
`select_columns` is used where available. Generic restriction scatters/gathers
through full-width products; batched operators inject one row into a full batch
and can compute unused rows. No Gram matrix or matrix-free CMF dictionary is
formed. Selected dense matrices do allocate column copies. Generic fallbacks
can allocate `(B,n)`/`(B,m)` scratch and do not promise reduced product savings.

The returned point always gets a fresh **full** KKT check. `converged` means
`||R||_inf <= tol + rtol*initial_residual` (`tol=1e-6`, `rtol=0`), with
cancellation-free `R=min(x,g+lam)` in positive mode and
`R=min(max(x,g-lam),g+lam)` in signed mode. This natural residual is **not an
objective-gap or coefficient-error bound**; tiny positive coefficients can have
small natural residual but large raw subgradient residual. Both are reported.

`diagnostics` is replaced each solve; forward still returns only `(B,n)`:

- `status`: list of `converged`, `max_iter`, or `callback_stopped` per row.
- Detached `(B,)` tensors: `natural_residual`, `raw_residual`, `objective`,
  `initial_residual`, `threshold`.
- `rows`: per-row `outer_iterations`, `inner_iterations`, `working_set_sizes`
  (one entry per actual reduced solve; already converged rows have empty lists),
  `counts`, and `inner` records. Each inner record has `iterations`,
  `backtracking_rejections`, `first_phi`, `best_phi`, `accepted_lipschitz`,
  `lipschitz`, `best_residual`, `target_met`, `best_target_met`, `budget_exhausted`.
  A later candidate can meet the target while the returned earlier best candidate
  does not, especially on objective ties. Ties retain the earlier candidate.
- `counts`: sum of row counters. `full_forward/adjoint` and
  `restricted_forward/adjoint` count logical calls, including rejected trials,
  initial/post-update scans and final certification. Restricted includes `p=n`.
  `fallback_forward/adjoint` count restricted calls actually using full width;
  `restriction_fallbacks` counts such reduced solves. `batch_fallback_calls`
  counts B-wide row-injection calls. `underlying_forward/adjoint_rows` sums
  actual batch rows processed, and `underlying_forward/adjoint_elements` sums
  batch rows times actual source width (a work proxy, **not FLOPs**).
  Calls made by user callbacks are outside these solver counters.

Callbacks run once per outer sweep with stable full `(B,n)` iterates, `A=W`
the full detached operator, full `y`, and `(B,1)` gamma/theta containing each
row's last accepted inverse curvature and `lam/L` (initial guesses for untouched
rows). Callback stop is honored but cannot override KKT status. Repeated solves
reset solver diagnostics/stop; callback-owned state follows existing conventions.
In-place callback edits are re-certified; positive edits are projected feasible.
With inference-mode tensors (no mutation version counter), callbacks trigger
conservative additional full scans, included in the counters.
This is eager host-driven optimization, with GPU synchronization and sequential
row scheduling; no `torch.compile` or differentiability guarantee across discrete
boundaries. Use `no_grad` to avoid retaining iteration graphs. Diagnostics retain
per-step scalar histories, so their host memory grows with total inner work.

This is a **safeguarded adaptation** of Wang et al. (2022),
[DOI 10.1137/20M1374328](https://doi.org/10.1137/20M1374328), not literal
Algorithm 5. It corrects the reduced gradient and replaces the paper's spectral
inner-decrease test with selection of the lowest-objective accepted candidate,
including the first step. The nonnegative extension and fixed-curvature policy
are adaptations. Exact-arithmetic descent/residual arguments do not establish
whole coefficient-sequence convergence, local linear rates, permanent support
identification, or universal speedups for these finite-budget defaults.
`docs/ir_fista.md` is a historical untrusted draft, **not** the implementation contract.

### Reproducible correctness and exploratory benchmarks

```bash
uv run pytest -q tests/test_ir_fista_b.py
uv run python examples/benchmark_ir_fista_b.py --mode correctness
# Only AFTER independent Gate 2 correctness approval:
uv run python examples/benchmark_ir_fista_b.py --mode benchmark --gate2-passed --large \
  --family both --m 512 --n 8192 --mics 16 --grid 32 --cap 30 --repeats 3
```

The bounded harness compares against existing FISTA/ISTA at a common full natural
KKT tolerance using callback stopping without restarting baseline momentum. It
checks actual product counters independently, reports objective/reference gaps
and raw/natural residuals, and includes Gaussian and explicitly described 8kHz
free-field acoustic `CMFPropagation` cases. Reference solves are independently
certified FISTA runs, not IR outputs. Uncertified references and budget-censored
performance runs are labelled. Correctness mode emits **no timing comparisons**.
Benchmark timings include spectral setup, selection, practical stopping and
instrumentation; construction/reference/final external oracle are excluded.
CPU memory is process-lifetime RSS high-water, not an isolated incremental solver
peak; CUDA allocator peaks omit driver allocations. Run fresh processes for
memory comparisons. CLI shape/budget/device controls are available via `--help`.
Full statistical studies, Acoular-captured data, and unavailable GPU experiments
are not implied by these small correctness runs or bounded exploratory tooling.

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
`SolutionChangeStopper` (`tol`, `check_every`, ...). It also registers `'ucmf_ir_fista_b'`
(IR-FISTA-B, see above): `n_iter` limits the outer sweeps, the remaining `backend_kwargs`
(`tol`, `inner_max_iter`, ...) configure `IRFISTAB`, and the initial step is FISTA's default `1 / L`.

**Example:** `uv run python examples/sparse_recovery.py` compares LassoLars with `FISTALassoSolver`
using the registered `'ucmf'` and `'ucmf_ir_fista_b'` backends on three sources and writes the
source maps to `docs/images/three_sources_cmf.png` (CUDA required for the `'ucmf'` backend):

![Source maps of three sources solved with LassoLars, FISTA and IR-FISTA-B via the ucmf backends](docs/images/three_sources_cmf.png)

**Benchmarks:** [PyLops comparison](docs/benchmarks/solvers.md) · [CMF operators](docs/benchmarks/operators.md) · [Training](docs/benchmarks/training.md)

[Architecture](docs/architecture.md) · [FA2026 migration](docs/migration.md)
