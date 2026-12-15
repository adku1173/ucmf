# 0008: Neural augmentation via step-parameter mixins

Status: Accepted — requested by the author. Controller features updated in [#5](https://github.com/adku1173/ucmf/issues/5).

## Context

FA2026 combined NA controllers (`NA_ALFISTA`, `NA_LFISTA`) with ADA wrappers. In ucmf,
unfolded models own their forward ([0006](0006-two-matrix-ada-lfista.md)). Four weight types × two step-parameter kinds
must not duplicate code.

## Decision

- Each weight type is a private FISTA base implementing
  `_prepare_update(y, x0, operator, *, with_proxy=False) -> (y, x0, gradient, controller_step, callback_metadata)`.
- Step parameters are mixins owning `forward`: `LearnedParams` (per-layer softplus
  `gamma`/`theta`) and `NeuralAugmentation` (LSTM). Models are one-line combinations,
  e.g. `NA_AdaLFISTASW(NeuralAugmentation, _SingleWeight)`. Constructors are
  keyword-only; the `state_dict` keys of the Ada models are unchanged.
- NA requests `controller_step(z)`, which returns `(q, direction, proxy)` for `q = y - A z`.
  SW/SWR use `proxy = W.T q` and `direction = proxy / m`. LFISTA/R use
  `proxy = R.T (B1_active q)` and keep their separate two-weight forward direction.
- Controller as FA2026's `NormLSTMCB` with init readout: features `||q||_1 / m`
  and `||proxy||_1`, `LSTMCell`, readout `softplus(linear(relu(lll(cell))))` predicting
  `gamma_k`, `theta_k` per sample. Only direct `theta` is migrated; `theta = lam * gamma`
  would be another mixin with `forward(..., lam)`.
- Explicit feature normalization: NaN buffers, set by `init_normalizers(y, operator, x0=None)`
  (batch mean and population std at `z = x0`). FA2026 set them lazily via `.item()` per step.
- Not migrated: `NA_ALISTA`, `NormLSTMB`/`NormLSTMC`, `LinearTransform`, NA without Ada weight.

## Consequences

- The former direction-norm feature was checked against FA2026 `NA_ALFISTA` for identity weights.
  Older NA checkpoints use that feature's learned parameters and normalizers; numerical replay
  is not guaranteed with the raw residual proxy.
- No host syncs: every model compiles to one graph, also with `compile_unrolled` and CUDA graphs.
- Without `init_normalizers`, outputs are NaN. NA depth is unlimited (`t >= 0`).
