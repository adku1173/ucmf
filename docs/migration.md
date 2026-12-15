# Migration from FA2026_code

Extracted from `FA2026_code` at `8bd9e64c35dbe65bb4e605529115fb530113e144`. `fa2026` is no
runtime dependency; ucmf needs only PyTorch and NumPy. Tests do not import `fa2026`.

## Mapping

| FA2026 (`src/fa2026/optim/`) | ucmf |
| --- | --- |
| `ista.py` | `ISTA`, `FISTA`: explicit loops, least squares only |
| general classes of `callbacks.py` | `ucmf.optim.callbacks` |
| `weights.py` | `weights.py`: weight operators |
| `preprocessing.py` | removed; normalization will be revisited |
| `ADA-ALFISTA` (`ada.py` + `alfista.py`) | `AdaLFISTASW` |
| `ADA-LFISTA` (`lfista.py`) | `AdaLFISTA`; `B1`/`B2` swapped |
| `ADA-CMF-ALFISTA` (`congruence.py`) | `AdaLFISTASWR` |
| `ADA-CMF-LFISTA` (`congruence.py` + `lfista.py`) | `AdaLFISTAR` |
| `ADA[-CMF]-NA-ALFISTA`, `ADA[-CMF]-NA-LFISTA` (`na_alista.py`) | `NA_AdaLFISTA*` |

Not migrated: TLS, `NA_ALISTA`, `NormLSTMB`/`NormLSTMC`, `LinearTransform`, NA with
`theta = lam * gamma`, `SFISTA`/`ALFISTA` without Ada weight, `L-` variants, checkpoints,
acoustic callbacks, and physical models. Training is reimplemented in `ucmf.train`.

## Behavior

Preserved: objective `||y - A x||² / (2 m) + lam ||x||₁`, direction `A.T (y - A x) / m`,
threshold `gamma * lam`, shrinkage, Nesterov recurrence, batching, callbacks, and autograd.
Changed: the default step `1 / L`, `L = 1.05 ||A||₂² / m`, uses 50 power iterations.

## Interface changes

- Operators instead of matrices:
  `operator=MatrixMult(A)`, `CMFDictionary`, or `CMFPropagation`. `select_rows` /
  `select_mics` replace `msm_subset` / `measurement_indices`; align `y` with `operator.rows`.
- No silent conversion: inputs must share `y`'s dtype and device; place models with `model.to(...)`.
- Classical forward takes no `W`; unfolded models own their forward.
- Renamed: `positive` → `nonnegative`, `n_*` → `num_*` (`num_iterations`, `num_measurements`,
  `num_mics`), `n_steps` → `num_steps`. Unfolded constructors are keyword-only.
- Removed: `ls_mode`/TLS, `A_init`, `solver.y` (use the `y` callback keyword),
  `normalize_sensing_matrix_columns`, `default_gamma_from_A`, and the state framework
  (explicit local loops instead).
- NA models: call `init_normalizers` once before solving (FA2026 did this lazily).
- NA features: the second feature is the L1 norm of the error proxy, `||A.T W.T r||_1` resp.
  `||A.T C1.T C1 r||_1` without `1 / m`, not of the update direction as in FA2026. NA models
  trained with the old feature must be retrained.
- End callbacks receive `gamma`, `theta`, `A`, and `y`; there is no `W` / `W_recurrent`.
- Custom subclasses override `_prepare_update(y, x0, operator)` (error proxy and offset)
  instead of `ls_grad` / `get_grad_func`; `_make_update` composes the direction, see
  [architecture](architecture.md).
