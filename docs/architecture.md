# Solver architecture

## Classical solvers

```text
forward → _prepare_operator_inputs → resolve lam/gamma/theta → _iterate
  ISTA:  x ← shrink(x + gamma · gradient(x), theta)
  FISTA: _iterate_accelerated: x_next ← step at z; tk, z ← Nesterov update
```

- Explicit loops with local `x`, `z`, `tk`; no state objects. Least squares is the only data fit.
- `_prepare_operator_inputs` validates `y`, `x0`, and the operator (shape, batch size, dtype,
  device), detaches the operator, and turns a missing `x0` into zeros. It never casts or moves.
- `_make_gradient(y, operator, weight_operator)` binds the data once per solve and returns
  `gradient(x)`; subclasses override it to change the direction.
- Stateless helpers live in `utils.py` and are no subclass hooks.

## Callback lifecycle

`_start_iterations` clears `stop`. Per step, `_on_iteration_begin` sets `iter` and runs the
begin callbacks (a requested stop ends the loop), then the step runs, then
`_on_iteration_end` passes `gamma`, `theta`, and `callback_metadata` (`A`, `W`, `y`,
model-specific entries) to the end callbacks. Classical solves pass `W = A`.
Solvers and callbacks are not reentrant.

## Unfolded models: weight base × step-parameter mixin

| Weight base | `LearnedParams` | `NeuralAugmentation` |
| --- | --- | --- |
| `_SingleWeight` (`B`) | `AdaLFISTASW` | `NA_AdaLFISTASW` |
| `_TwoWeights` (`B1`, `B2`) | `AdaLFISTA` | `NA_AdaLFISTA` |
| `_ReducedSingleWeight` (`Br`) | `AdaLFISTASWR` | `NA_AdaLFISTASWR` |
| `_ReducedTwoWeights` (`Br1`, `Br2`) | `AdaLFISTAR` | `NA_AdaLFISTAR` |

- Weight bases subclass FISTA and implement `_prepare_update(y, x0, operator, *, with_proxy=False)` →
  `(y, x0, gradient, controller_step, callback_metadata)`. Only NA requests `controller_step`,
  which returns `(residual, direction, proxy)` at the current extrapolated point `z`.
- Mixins own `forward`: `LearnedParams` runs `_iterate_accelerated` with per-layer
  `softplus(_gamma)`, `softplus(_theta)`; `NeuralAugmentation` runs its own loop with local
  LSTM state ([0008](adr/0008-neural-augmentation-mixins.md)). New step-parameter kinds are
  new mixins, new weight types new bases.
- Directions: SW/SWR `W.T (y - A z) / m` with `W = B A`; LFISTA/R `(M.T y - R.T R z) / m`
  with `R = B1 A`, `M = B2 A` ([0006](adr/0006-two-matrix-ada-lfista.md)). SWR/R use the congruence
  `B v = hvec(Br hvec*(v) Br^H)`. Subsets restrict the weights via `operator.rows` / `operator.mics`.
- NA features are `||q||_1 / m` and `||proxy||_1` with `q = y - A z` and the raw proxy
  `W.T q` (SW/SWR) or `R.T (B1 q)` (LFISTA/R), using the active weights. In the reduced
  variants, each weight application preserves the projection onto the active CSM coordinates.
  The proxy is not the forward direction. Older NA checkpoints store controller parameters
  and normalizers for the previous direction-norm feature; numerical replay is not guaranteed.
- `weight_mode='precomputed'` (SW, LFISTA) forms the dense product once per solve. The default
  `'factored'` works with every operator; `'precomputed'` pays off for one dense operator per
  batch with many rows (about 25 % at 64 microphones) and loses for per-problem operators.
- SWR/R default to `weight_mode='matrix_free'`: the congruence is applied directly and `B` is never
  formed. `'factored'` and `'precomputed'` form the dense active `B` once per solve (the adjoint of
  the identity, `_AuxiliaryPropagationOperator.dense_matrix`) and continue as SW/LFISTA. The
  congruence costs about as much as a dense `B` at 16 microphones but is cheaper at 64.

## Scaling

Solvers work in normalized coordinates and never see the column norms
([0009](adr/0009-column-normalization.md)):

```text
A → normalize_operator → (D = A U^-1, u) → solver(y, operator=D) → x → to_source(x, u) → q
ȳ → y = ȳ / lambda_max(D, ȳ),  q = q̄ / lambda_max       q̄ = lambda_max · q
```

- Operators provide `column_norms()` and `scale_columns(scale)`; `ucmf.scaling` composes them.
- Ada models require unit column norms (unchecked precondition); ISTA/FISTA accept any operator.
- Training normalizes the configured operator and, with `data_scaling='equireg'`, divides
  `y` and `q` per sample by `lambda_max` once; supervised losses compare `q`.
- CV recomputes both scalings on the training subset and applies them to the validation subset.

## Compilation

`compile_unrolled(model, t_max)` compiles once and returns the iterates `(t, B, n)` for any
`t <= t_max`: `t` enters the graph as a tensor (`active_iterations`), and iterations after `t`
keep `x_t`, so their untrained parameters cannot overflow into the gradient (`0 * inf = NaN`).
All models compile to one graph without host syncs.
`all_iterates(model, y, t)` is the eager counterpart.
Measured for Ada-LFISTA-SW (m = n = b = 256, T = 60, RTX 3090, CUDA graphs): the step time
is independent of `t` (4.9 ms shared A, 18 ms per-sample CV vs. 3–59 ms eager), about
5x (shared A) and 1.8x (CV) faster over all stages, but slower than eager for small `t`
with CV. Compilation takes about 1 min; the inductor cache reuses graphs across processes.

## Training

```text
train_model: normalize_operator → prepare_data (train, val; equireg) → build_loss, build_solve
  per step: (samples, problems) = next(iterate_batches) → batch_operator(D, u, problems)
            objective(solve, y, q, t, D_b, u_b) → solve(y, D_b, t) = iterates (t, B, n) → weighted_mean
  validation: mean objective over validation_batches (fixed permutation, drop_last)
```

- One function per objective in `OBJECTIVES` (`nmse`, `lasso`, `bic`, `cv`); `build_loss`
  binds `loss_kwargs`, `w`, and the CV generator ([0010](adr/0010-training-objectives.md)).
- `build_solve` uses `compile_unrolled(model, stages)` (`compile=True`) or `all_iterates`.
- CV splits `rows`, `complex_rows`, `mics`, `mics_cross` return `(op_t, train_rows, val_rows)`.
- Dictionary bank ([0011](adr/0011-dictionary-banks.md)): a per-problem operator of `K`
  entries plus `index_train`/`index_val`; `select_problems` picks a batch's entries.
  `batch_sampling='random'` mixes entries (one dictionary per sample), `'per_dictionary'`
  uses one entry per batch (shared operator).
- `HermitianVectorization` is a plain object: module buffers would be static CUDA-graph
  inputs, re-recorded for every newly derived CMF operator.

## Tests

`tests/cases/` holds the pytest-cases: `ModelCases` (every model as a `ModelSpec`, tagged
`classical`/`unfolded`, `learned`/`na`, `dense`, `cmf_only`, `weight_mode`, `matrix_free`, `two_weights`),
`ProblemCases`, and `OperatorCases`. `tests/helpers.py` holds callbacks and the dense
reference iteration. Shared properties are tested once in `test_models.py`.
