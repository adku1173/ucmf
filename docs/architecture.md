# Solver architecture

## Classical solvers

```text
forward → _prepare_update → resolve lam/gamma/theta → _make_update → _iterate
  ISTA:  x ← shrink(x + gamma · update(x), theta)
  FISTA: _iterate_accelerated: x_next ← step at z; tk, z ← Nesterov update
```

- Explicit loops with local `x`, `z`, `tk`; no state objects. Least squares is the only data fit.
- `_prepare_operator_inputs` validates `y`, `x0`, and the operator (shape, batch size, dtype,
  device), detaches the operator, and turns a missing `x0` into zeros. It never casts or moves.
- `_prepare_update(y, x0, operator)` calls it and returns `(y, x0, operator, proxy, offset,
  callback_metadata)`, the ingredients of the update direction (see below); ISTA/FISTA use
  `proxy = A.T` and `offset = 0`. Subclasses override it to change the direction.
- `_make_update(y, operator, proxy, offset)` binds the data once per solve and returns
  `update(x) = (proxy(y - A x) + offset) / m`, the negative gradient of the data term.
- Stateless helpers live in `utils.py` and are no subclass hooks.

## Callback lifecycle

`_start_iterations` clears `stop`. Per step, `_on_iteration_begin` sets `iter` and runs the
begin callbacks (a requested stop ends the loop), then the step runs, then
`_on_iteration_end` passes `gamma`, `theta`, and `callback_metadata` (the detached operator
`A` and `y`, for every solver) to the end callbacks. Solvers and callbacks are not reentrant.

## Unfolded models: weight base × step-parameter mixin

| Weight base | `LearnedParams` | `NeuralAugmentation` |
| --- | --- | --- |
| `_SingleWeight` (`B`) | `AdaLFISTASW` | `NA_AdaLFISTASW` |
| `_TwoWeights` (`B1`, `B2`) | `AdaLFISTA` | `NA_AdaLFISTA` |
| `_ReducedSingleWeight` (`Br`) | `AdaLFISTASWR` | `NA_AdaLFISTASWR` |
| `_ReducedTwoWeights` (`Br1`, `Br2`) | `AdaLFISTAR` | `NA_AdaLFISTAR` |

- Weight bases subclass FISTA and override `_prepare_update(y, x0, operator)` with their
  error proxy and offset.
- Mixins own `forward`: `LearnedParams` runs `_iterate_accelerated` with per-layer
  `softplus(_gamma)`, `softplus(_theta)`; `NeuralAugmentation` runs its own loop with local
  LSTM state. New step-parameter kinds are
  new mixins, new weight types new bases.
- Every direction is the chain residual → error proxy → direction:

  ```text
  r = y - A z                  residual, utils.residual
  u = proxy(r)                 A.T r (ISTA/FISTA), W.T r (SW/SWR), R.T (C1 r) (LFISTA/R)
  d = (u + offset) / m         offset = 0 for one weight, M.T y - R.T (C1 y) for LFISTA/R
  ```

  with `W = B A`, `R = C1 A`, `M = B2 A`, and `C1` the active recurrence weight. For LFISTA/R,
  `R z = C1 A z` gives `M.T y - R.T R z = R.T C1 (y - A z) + (M.T y - R.T C1 y)`; the
  derivation is in the docstring of `ucmf.optim.ada_lfista`. SWR/R use the congruence
  `B v = hvec(Br hvec*(v) Br^H)`. Subsets restrict the weights via `operator.rows` /
  `operator.mics` before they are composed (`make_active_weight`,
  `make_active_propagation_weight`); after masking, `C1.T C1` is not the restricted
  `B1.T B1` (or the congruence with `Br1^H Br1`).
- Coherence (`ucmf.optim.coherence`): `ISTA.gram_matrix(D)` forms `G = D^T B^T D` as
  `(P D)^T (Q D)` from the private hook `_gram_factors` (`P = Q = I` for ISTA/FISTA, `P = B`,
  `Q = I` for SW/SWR, `P = Q = C1` for LFISTA/R), so that `u = G (x* - z)` for `y = D x*`.
  `apply_to_columns` applies the active weights to the columns of `D`; no `m x m` weight is
  formed (matrix-free for SWR/R). `ISTA.gram_diagonal(D)` sums `P D * Q D` over the rows
  without forming `G`. The hook uses the same active weights as the proxy chain;
  `tests/test_coherence.py` checks that both agree.
  `gram_matrix` requires unit column norms in `D`. For relative coupling,
  `normalize_diagonal=True` divides each row of `G` by its diagonal entry without changing the
  proxy. `generalized_mutual_coherence(G)` requires a unit diagonal; for raw `G`, use
  `mutual_coherence(G)` and
  `diagonal_deviation(G)` to measure the off-diagonal maximum and diagonal error separately.
- NA controller features: `(||r||_1 / m, ||u||_1)` (`neural_augmentation_features`), so the error
  feature vanishes for `A z = y` and does not depend on `B2`/`Br2`. With a fixed readout, NA
  models reproduce the corresponding Ada models exactly.
- `weight_mode='precomputed'` (SW, LFISTA) forms the dense product once per solve. The default
  `'factored'` works with every operator; `'precomputed'` pays off for one dense operator per
  batch with many rows (about 25 % at 64 microphones) and loses for per-problem operators.
- SWR/R default to `weight_mode='matrix_free'`: the congruence is applied directly and `B` is never
  formed. `'factored'` and `'precomputed'` form the dense active `B` once per solve (the adjoint of
  the identity, `_AuxiliaryPropagationOperator.dense_matrix`) and continue as SW/LFISTA. The
  congruence costs about as much as a dense `B` at 16 microphones but is cheaper at 64.

## Scaling

Solvers work in normalized coordinates and never see the column norms:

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
  binds `loss_kwargs`, `w`, and the CV generator.
- `build_solve` uses `compile_unrolled(model, stages)` (`compile=True`) or `all_iterates`.
- NA models: `init_normalizers` once before training, on all rows (also for CV), from
  `NORMALIZER_SAMPLES = 16384` random training samples with an own generator (the batches are
  unchanged); stored data may be ordered, e.g. by frequency (issue #7).
- CV splits `rows`, `complex_rows`, `mics`, `mics_cross` return `(op_t, train_rows, val_rows)`.
- Dictionary bank: a per-problem operator of `K`
  entries plus `index_train`/`index_val`; `select_problems` picks a batch's entries.
  `batch_sampling='random'` mixes entries (one dictionary per sample), `'per_dictionary'`
  uses one entry per batch (shared operator).
- `LearnedParams` models: layer `t` starts stage `t` from `gamma`/`theta` of layer `t - 1`
  (warm start, issue #9). The step size can be absorbed into the weight
  (`gamma D^T B^T = D^T (gamma B)^T`), so with `gram_rescaling=True` (default) every stage ends
  with `rescale(diagonal_scale(gram_diagonal(D)))`: Gram scale `c = 1`, one `c` over all bank
  entries, output unchanged (issue #10).
- `HermitianVectorization` is a plain object: module buffers would be static CUDA-graph
  inputs, re-recorded for every newly derived CMF operator.

## Tests

`tests/cases/` holds the pytest-cases: `ModelCases` (every model as a `ModelSpec`, tagged
`classical`/`unfolded`, `learned`/`na`, `dense`, `cmf_only`, `weight_mode`, `matrix_free`, `two_weights`),
`ProblemCases`, and `OperatorCases`. `tests/helpers.py` holds callbacks and the dense
reference iteration. Shared properties are tested once in `test_models.py`.
`tests/regression/test_solvers.py` snapshots (pytest-regtest) all iterates and gradients of
every solver on every compatible operator variant, weight mode, and sign constraint; its
`SolverCases` live in the test module because pytest-cases creates the fixtures of the nested
`ProblemCases` there. After an intended change, reset the snapshots with
`uv run pytest --regtest-reset tests/regression`.
