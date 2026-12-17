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

```python
import acoular as ac  # import before ucmf or NumPy
from acoular.solvers import L1RegularizedLeastSquaresProblem
from ucmf.acoular import FISTATorchSolver  # or ISTATorchSolver

problem = L1RegularizedLeastSquaresProblem(
    solver=FISTATorchSolver(device='cuda'), alpha=1e-9, dictionary_scaling='unit_l2',
)
bf = ac.BeamformerCMF(freq_data=ps, steer=st, problem=problem)  # frequency data and steering vector
```

**Example:** `uv run python examples/sparse_recovery.py` compares LassoLars, ISTA, and FISTA on
[three sources](docs/images/three_sources_cmf.png) (CUDA required).

**Benchmarks:** [PyLops comparison](docs/benchmarks/solvers.md) · [CMF operators](docs/benchmarks/operators.md) · [Training](docs/benchmarks/training.md)

[Architecture](docs/architecture.md) · [FA2026 migration](docs/migration.md)
