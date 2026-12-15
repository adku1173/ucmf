"""Neural-augmentation specifics for every NA model (ModelCases with tag ``na``)."""

import math

from ucmf.optim import StepParamCollector
from ucmf.optim.compile import all_iterates
from ucmf.optim.neural_augmentation import _StepParamLSTM

from cases.models import ModelCases, T, build_model, dense_matrix, model_reference_iterates, perturb_weights
from cases.problems import BATCH, NUM_MICS, ProblemCases, cmf_problem
from helpers import r_diag_of

import pytest
import torch
from pytest_cases import parametrize_with_cases

SPEC = 'spec'


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_outputs_are_nan_until_normalizers_are_initialized(spec):
    operator, y, x0 = cmf_problem()
    model = spec.make_model(NUM_MICS, False, **spec.model_kwargs).double()
    assert torch.isnan(spec.solve(model, y, operator, x0)).all()


@pytest.mark.parametrize('warm_start', [False, True], ids=['zeros', 'warm-start'])
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_init_normalizers_uses_first_iteration_features(spec, warm_start):
    operator, y, x0 = cmf_problem()
    model = perturb_weights(build_model(spec))
    model.init_normalizers(y, operator, x0=x0 if warm_start else None)
    start = x0 if warm_start else torch.zeros_like(x0)
    with torch.no_grad():
        features = dense_controller_features(spec.residual_proxy(model, operator), dense_matrix(operator), y, start)
    torch.testing.assert_close(model.controller.feature_mean, features.mean(0))
    torch.testing.assert_close(model.controller.feature_std, features.std(0, unbiased=False))


def test_features_are_mean_absolute_residual_and_raw_proxy_l1_norm():
    residual = torch.tensor([[1.0, -2.0], [0.0, 4.0]])
    proxy = torch.tensor([[3.0, -4.0, 0.5], [0.0, 0.0, -1.0]])
    expected = torch.tensor([[1.5, 7.5], [2.0, 1.0]])
    torch.testing.assert_close(_StepParamLSTM.features(residual, proxy), expected)


def dense_controller_features(residual_proxy, A, y, z):
    residual = y - (A @ z.unsqueeze(-1)).squeeze(-1)
    return torch.stack((residual.abs().mean(1), residual_proxy(residual).abs().sum(1)), dim=1)


def run_with_controller_features(model, operator, y, x0, t):
    features = []
    # The fixture uses identity feature normalizers, so this observes the raw norms.
    hook = model.controller.lstm.register_forward_pre_hook(lambda module, args: features.append(args[0]))
    try:
        iterates = all_iterates(model, y, t, operator=operator, x0=x0)
    finally:
        hook.remove()
    return iterates, torch.stack(features)


@pytest.mark.parametrize('weight_mode', ['factored', 'precomputed'])
@parametrize_with_cases('operator, y, x0', cases=ProblemCases, glob='dictionary_rows')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
@torch.no_grad()
def test_lstm_inputs_and_updates_with_masked_dictionaries(spec, operator, y, x0, weight_mode):
    assert_lstm_inputs_and_updates(spec, operator, y, x0, weight_mode)


@parametrize_with_cases('operator, y, x0', cases=ProblemCases, glob='dictionary_rows')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag=('na', 'matrix_free'))
@torch.no_grad()
def test_lstm_inputs_and_updates_with_matrix_free_weights(spec, operator, y, x0):
    assert_lstm_inputs_and_updates(spec, operator, y, x0, 'matrix_free')


def assert_lstm_inputs_and_updates(spec, operator, y, x0, weight_mode):
    model = perturb_weights(build_model(spec, r_diag_of(operator), weight_mode=weight_mode, nonnegative=True))
    actual, features = run_with_controller_features(model, operator, y, x0, t=3)
    expected = model_reference_iterates(spec, model, operator, y, x0, t=3, nonnegative=True)
    A = dense_matrix(operator)
    residual_proxy = spec.residual_proxy(model, operator)
    t1 = (1 + math.sqrt(5)) / 2
    t2 = (1 + math.sqrt(1 + 4 * t1**2)) / 2
    z2 = expected[1] + (t1 - 1) / t2 * (expected[1] - expected[0])
    assert not torch.allclose(z2, expected[1])  # the third input must use extrapolation
    expected_features = torch.stack([dense_controller_features(residual_proxy, A, y, z) for z in (x0, expected[0], z2)])
    torch.testing.assert_close(features, expected_features)
    torch.testing.assert_close(actual, expected)


def change_measurement_weights(model):
    for name in ('B2', 'Br2_re', 'Br2_im'):
        if (weight := getattr(model, name, None)) is not None:
            weight.mul_(-0.2)


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag=('na', 'two_weights'))
@torch.no_grad()
def test_exact_fit_has_zero_proxy_despite_uncoupled_update(spec):
    operator, _, x0 = cmf_problem()
    y = operator.forward(x0)
    model = perturb_weights(build_model(spec))
    actual, features = run_with_controller_features(model, operator, y, x0, t=1)
    torch.testing.assert_close(features, torch.zeros_like(features), rtol=0, atol=0)
    M, P, Q = spec.dense_weights(model, operator)
    assert torch.linalg.vector_norm(M.mT @ y.unsqueeze(-1) - P.mT @ (Q @ x0.unsqueeze(-1))) > 0.1
    expected = model_reference_iterates(spec, model, operator, y, x0, t=1)
    torch.testing.assert_close(actual, expected)


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag=('na', 'two_weights'))
@torch.no_grad()
def test_measurement_weight_changes_update_but_not_first_lstm_input(spec):
    operator, y, x0 = cmf_problem()
    model = perturb_weights(build_model(spec))
    original, features = run_with_controller_features(model, operator, y, x0, t=1)
    assert features[0, :, 1].min() > 0
    change_measurement_weights(model)
    changed, unchanged_features = run_with_controller_features(model, operator, y, x0, t=1)
    torch.testing.assert_close(features, unchanged_features, rtol=0, atol=0)
    assert not torch.allclose(original, changed)
    expected = model_reference_iterates(spec, model, operator, y, x0, t=1)
    torch.testing.assert_close(changed, expected)


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_depth_is_not_limited(spec):
    operator, y, x0 = cmf_problem()
    assert spec.solve(build_model(spec), y, operator, x0, t=T + 20).shape == x0.shape


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_initial_controller_predicts_constant_per_sample_step_parameters(spec):
    operator, y, x0 = cmf_problem()
    collector = StepParamCollector()
    model = build_model(spec)
    model.callbacks = [collector]
    spec.solve(model, y, operator, x0)
    # The readout weight starts at zero, so every prediction equals the init.
    torch.testing.assert_close(collector.gammas_tensor, torch.full((T, BATCH, 1), 0.3, dtype=y.dtype))
    torch.testing.assert_close(collector.thetas_tensor, torch.full((T, BATCH, 1), 0.01, dtype=y.dtype))
