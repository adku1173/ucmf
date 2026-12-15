"""Neural-augmentation specifics for every NA model (ModelCases with tag ``na``)."""

from ucmf.optim import NA_AdaLFISTA, NA_AdaLFISTAR, NA_AdaLFISTASW, NA_AdaLFISTASWR, StepParamCollector
from ucmf.optim.neural_augmentation import neural_augmentation_features
from ucmf.optim.operator import HermitianVectorization
from ucmf.optim.utils import residual
from ucmf.scaling import normalize_operator

from cases.models import ModelCases, T, build_model, dense_matrix, perturb_weights, set_constant_step_params
from cases.operators import cmf_matrix
from cases.problems import BATCH, NUM_MICS, ProblemCases, cmf_problem
from helpers import r_diag_of

import pytest
import torch
from pytest_cases import parametrize_with_cases

SPEC = 'spec'
PROBLEM = 'operator, y, x0'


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
        _, P, C = spec.dense_weights(model, operator)
        residual = y - (dense_matrix(operator) @ start.unsqueeze(-1)).squeeze(-1)
        proxy = (P.mT @ (C @ residual.unsqueeze(-1))).squeeze(-1)
    features = torch.stack((residual.abs().sum(1) / y.shape[1], proxy.abs().sum(1)), dim=1)
    torch.testing.assert_close(model.controller.feature_mean, features.mean(0))
    torch.testing.assert_close(model.controller.feature_std, features.std(0, unbiased=False))


def test_features_are_mean_absolute_residual_and_proxy_l1_norm():
    residual = torch.tensor([[1.0, -2.0], [0.0, 4.0]])
    proxy = torch.tensor([[3.0, -4.0, 0.5], [0.0, 0.0, -1.0]])
    expected = torch.tensor([[1.5, 7.5], [2.0, 1.0]])
    torch.testing.assert_close(neural_augmentation_features(residual, proxy), expected)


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


def features_and_direction(model, operator, y, z):
    """Raw controller features and update direction of the model at the point ``z``."""
    y, _, operator, proxy, offset, _ = model._prepare_update(y, None, operator)
    r = residual(y, operator, z)
    u = proxy(r)
    return neural_augmentation_features(r, u), (u + offset) / y.shape[1]


def explicit_features(model, H, y, z):
    """Features from the formulas of issue #5 for the full CSM, with ``D z - y``."""
    error = z @ cmf_matrix(H, r_diag=False).mT - y
    if isinstance(model, NA_AdaLFISTASW):
        proxy = error @ model.B @ cmf_matrix(H, r_diag=False)  # D^T W^T (D z - y), row-wise
    elif isinstance(model, NA_AdaLFISTA):
        proxy = error @ model.B1.mT @ model.B1 @ cmf_matrix(H, r_diag=False)  # D^T W1^T W1 (D z - y)
    else:
        # sum_l |(V a_l)^H (sum_j z_j a_j a_j^H - C_hat) (V a_l)| with V = W~ (SWR) or W~1^H W~1 (R).
        csm_error = torch.complex(*HermitianVectorization(H.shape[0]).adjoint(error))
        if isinstance(model, NA_AdaLFISTAR):
            Br1 = torch.complex(model.Br1_re, model.Br1_im)
            steered = Br1.mH @ Br1 @ H
        else:
            steered = torch.complex(model.Br_re, model.Br_im) @ H
        proxy = torch.einsum('cl,bcd,dl->bl', steered.conj(), csm_error, steered)
    return torch.stack((error.abs().sum(1) / y.shape[1], proxy.abs().sum(1)), dim=1)


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_features_match_explicit_formulas(spec):
    """Nonzero point, nonidentity weights, distinct recurrence and measurement weights."""
    operator, y, z = cmf_problem()
    model = perturb_weights(build_model(spec))
    with torch.no_grad():
        actual, _ = features_and_direction(model, operator, y, z)
        expected = explicit_features(model, operator.H.detach(), y, z)
    torch.testing.assert_close(actual, expected)


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_features_vanish_for_consistent_measurements(spec):
    operator, _, z = cmf_problem()
    y = operator.forward(z).detach()
    model = perturb_weights(build_model(spec))
    with torch.no_grad():
        features, _ = features_and_direction(model, operator, y, z)
    torch.testing.assert_close(features, torch.zeros_like(features), rtol=0, atol=1e-12)


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag=('na', 'two_weights'))
def test_direction_without_feature_for_consistent_measurements(spec):
    """With ``y = D z``, the uncoupled direction is nonzero, the error feature is zero."""
    operator, _, z = cmf_problem()
    y = operator.forward(z).detach()
    model = perturb_weights(build_model(spec))
    with torch.no_grad():
        features, direction = features_and_direction(model, operator, y, z)
    torch.testing.assert_close(features[:, 1], torch.zeros(BATCH, dtype=y.dtype), rtol=0, atol=1e-12)
    assert torch.all(direction.abs().sum(1) > 1e-3)


@parametrize_with_cases(SPEC, cases=ModelCases, has_tag=('na', 'two_weights'))
def test_measurement_weight_changes_direction_but_not_features(spec):
    operator, y, z = cmf_problem()
    model = perturb_weights(build_model(spec))
    with torch.no_grad():
        features, direction = features_and_direction(model, operator, y, z)
        for name, parameter in model.named_parameters():
            if name in ('B2', 'Br2_re', 'Br2_im'):
                parameter.mul_(1.5)
        changed_features, changed_direction = features_and_direction(model, operator, y, z)
    torch.testing.assert_close(changed_features, features, rtol=0, atol=0)
    assert not torch.allclose(changed_direction, direction)


def dense_features(spec, model, operator, y, z):
    """Features ``(||r||_1 / m, ||P.T C r||_1)`` from the dense active weights of ``spec``."""
    _, P, C = spec.dense_weights(model, operator)
    r = y - (dense_matrix(operator) @ z.unsqueeze(-1)).squeeze(-1)
    proxy = (P.mT @ (C @ r.unsqueeze(-1))).squeeze(-1)
    return torch.stack((r.abs().sum(1) / y.shape[1], proxy.abs().sum(1)), dim=1)


def assert_features_match_dense_formula(spec, operator, y, z, **model_kwargs):
    """On the normalized active dictionary, as after the split-specific normalization."""
    operator, _ = normalize_operator(operator)
    model = perturb_weights(build_model(spec, r_diag_of(operator), **model_kwargs))
    with torch.no_grad():
        actual, _ = features_and_direction(model, operator, y, z)
        expected = dense_features(spec, model, operator, y, z)
    torch.testing.assert_close(actual, expected)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='cmf')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_features_on_masks_match_dense_formula(spec, operator, y, x0):
    """Retained or removed diagonal, microphone subsets, and CV row masks; default weight mode."""
    assert_features_match_dense_formula(spec, operator, y, x0)


@pytest.mark.parametrize('weight_mode', ['factored', 'precomputed'])
@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='dictionary')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_features_on_masks_match_dense_formula_in_every_weight_mode(spec, operator, y, x0, weight_mode):
    assert_features_match_dense_formula(spec, operator, y, x0, weight_mode=weight_mode)


LEARNED_COUNTERPART = {
    NA_AdaLFISTASW: ModelCases().case_sw(),
    NA_AdaLFISTA: ModelCases().case_lfista(),
    NA_AdaLFISTASWR: ModelCases().case_swr(),
    NA_AdaLFISTAR: ModelCases().case_r(),
}


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='cmf')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_fixed_step_parameters_reproduce_learned_model(spec, operator, y, x0):
    """For fixed gamma and theta, the update equals the Ada model's with the same weights."""
    model = perturb_weights(build_model(spec, r_diag_of(operator)))
    learned_spec = LEARNED_COUNTERPART[type(model)]
    learned = build_model(learned_spec, r_diag_of(operator))
    with torch.no_grad():
        model.controller.linear.weight.zero_()
        for name, parameter in learned.named_parameters():
            if name not in ('_gamma', '_theta'):
                parameter.copy_(model.get_parameter(name))
    set_constant_step_params(model, 0.2, 0.02)
    set_constant_step_params(learned, 0.2, 0.02)
    expected = learned_spec.solve(learned, y, operator, x0)
    torch.testing.assert_close(spec.solve(model, y, operator, x0), expected, rtol=0, atol=0)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='cmf')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='na')
def test_proxy_feature_is_l1_norm_of_g_times_error(spec, operator, y, x0):
    """For ``y = D x*``, ``u = ||G (z - x*)||_1`` with ``G = D^T B^T D`` of the active ``B``."""
    operator, _ = normalize_operator(operator)
    x_star = x0.abs()
    z = torch.randn(x0.shape, dtype=x0.dtype, generator=torch.Generator().manual_seed(9))
    y = operator.forward(x_star).detach()
    model = perturb_weights(build_model(spec, r_diag_of(operator)))
    with torch.no_grad():
        features, _ = features_and_direction(model, operator, y, z)
        _, P, C = spec.dense_weights(model, operator)
        G = P.mT @ C @ dense_matrix(operator)
    expected = (G @ (z - x_star).unsqueeze(-1)).squeeze(-1).abs().sum(1)
    torch.testing.assert_close(features[:, 1], expected)
