"""Mutual coherence and the generalized Gram matrix ``G = D^T B^T D`` of every model (issue #8)."""

from ucmf.optim import (
    diagonal_deviation,
    diagonal_scale,
    generalized_mutual_coherence,
    gram_matrix,
    mutual_coherence,
)
from ucmf.optim.operator import CMFDictionary, CMFPropagation, MatrixMult
from ucmf.optim.utils import residual
from ucmf.scaling import normalize_operator

from cases.models import ModelCases, build_model, congruence_weight, perturb_weights, restrict
from cases.problems import BATCH, NUM_MICS, NUM_SOURCES, ProblemCases
from helpers import r_diag_of

import pytest
import torch
from pytest_cases import parametrize_with_cases

SPEC = 'spec'
PROBLEM = 'operator, y, x0'


def test_coherence_metrics_of_explicit_gram_matrix():
    G = torch.tensor([[1.0, -0.3, 0.2], [0.5, 0.9, 0.1], [0.0, -0.4, 1.2]])
    torch.testing.assert_close(mutual_coherence(G), torch.tensor(0.5))
    torch.testing.assert_close(diagonal_deviation(G), torch.tensor(0.2))
    batched = torch.stack((G, torch.eye(3)))
    torch.testing.assert_close(mutual_coherence(batched), torch.tensor([0.5, 0.0]))
    torch.testing.assert_close(diagonal_deviation(batched), torch.tensor([0.2, 0.0]))


def test_diagonal_scale_spans_all_gram_diagonals():
    diagonal = torch.tensor([2.0, 6.0, 3.0])
    torch.testing.assert_close(diagonal_scale(diagonal), torch.tensor(4.0))
    torch.testing.assert_close(diagonal_deviation(torch.diag(diagonal) / diagonal_scale(diagonal)), torch.tensor(0.5))
    batched = torch.stack((diagonal, torch.full((3,), 5.0)))
    torch.testing.assert_close(diagonal_scale(batched), torch.tensor(4.0))
    torch.testing.assert_close(diagonal_scale(diagonal, torch.tensor([1.0, 4.0])), torch.tensor(3.5))


def test_generalized_mutual_coherence_of_unit_diagonal_cross_gram_matrix():
    G = torch.tensor([[1.0, -0.5], [0.2, 1.0]])
    torch.testing.assert_close(generalized_mutual_coherence(G), torch.tensor(0.5))
    batched = torch.stack((G, torch.eye(2)))
    torch.testing.assert_close(generalized_mutual_coherence(batched), torch.tensor([0.5, 0.0]))


def test_generalized_mutual_coherence_requires_unit_diagonal():
    G = torch.tensor([[1.0, 0.5], [0.2, -1.0]])
    with pytest.raises(ValueError, match='unit diagonal'):
        generalized_mutual_coherence(G)
    with pytest.raises(ValueError, match='unit diagonal'):
        generalized_mutual_coherence(torch.stack((torch.eye(2), G)))


def test_gram_matrix_normalizes_rows_per_problem():
    D = MatrixMult(torch.eye(2))
    weight = torch.tensor([[[1.0, 0.4], [0.4, 2.0]], [[-2.0, 1.0], [1.0, 4.0]]])
    raw = gram_matrix(D, weight)
    normalized = gram_matrix(D, weight, normalize_diagonal=True)
    torch.testing.assert_close(raw, weight)
    torch.testing.assert_close(normalized, torch.tensor([[[1.0, 0.4], [0.2, 1.0]], [[1.0, -0.5], [0.25, 1.0]]]))
    torch.testing.assert_close(generalized_mutual_coherence(normalized), torch.tensor([0.4, 0.5]))


def test_gram_matrix_cannot_normalize_zero_diagonal_entry():
    D = MatrixMult(torch.eye(2))
    weight = torch.tensor([[1.0, 0.4], [0.4, 0.0]])
    torch.testing.assert_close(gram_matrix(D, weight), weight)
    with pytest.raises(ValueError, match='zero diagonal entry'):
        gram_matrix(D, weight, normalize_diagonal=True)


@parametrize_with_cases(SPEC, cases=ModelCases)
def test_gram_matrix_requires_unit_column_norms(spec):
    H = torch.randn(NUM_MICS, NUM_SOURCES, dtype=torch.complex128, generator=torch.Generator().manual_seed(5))
    operator = CMFPropagation(H)
    model = build_model(spec)
    with pytest.raises(ValueError, match='unit column norms'):
        gram_matrix(operator)
    with pytest.raises(ValueError, match='unit column norms'):
        model.gram_matrix(operator)
    model.gram_matrix(normalize_operator(operator)[0])


def assert_initial_gram_matrix_is_dictionary_gram(spec, operator):
    """Identity weights: ``G = D^T D``, so ``mu_bar`` is the mutual coherence and ``eps_d = 0``."""
    D, _ = normalize_operator(operator)
    G = build_model(spec, r_diag_of(D)).gram_matrix(D)
    A = D.dense_matrix().detach()
    expected = A.mT @ A
    torch.testing.assert_close(G, expected)
    torch.testing.assert_close(generalized_mutual_coherence(G), mutual_coherence(gram_matrix(D)))
    torch.testing.assert_close(diagonal_deviation(G), torch.zeros_like(diagonal_deviation(G)), rtol=0, atol=1e-12)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='cmf')
@parametrize_with_cases(SPEC, cases=ModelCases)
def test_initial_generalized_coherence_is_mutual_coherence(spec, operator, y, x0):
    """Retained or removed diagonal, microphone subsets and CV row masks, CMF operators."""
    assert_initial_gram_matrix_is_dictionary_gram(spec, operator)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='rows')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='dense')
def test_initial_generalized_coherence_is_mutual_coherence_for_dense_row_subsets(spec, operator, y, x0):
    assert_initial_gram_matrix_is_dictionary_gram(spec, operator)


def assert_gram_diagonal_is_diagonal_of_gram_matrix(spec, operator):
    D, _ = normalize_operator(operator)
    model = perturb_weights(build_model(spec, r_diag_of(D)))
    with torch.no_grad():
        torch.testing.assert_close(model.gram_diagonal(D), model.gram_matrix(D).diagonal(dim1=-2, dim2=-1))


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='cmf')
@parametrize_with_cases(SPEC, cases=ModelCases)
def test_gram_diagonal_is_diagonal_of_gram_matrix(spec, operator, y, x0):
    """Retained or removed diagonal, microphone subsets and CV row masks, nonidentity weights."""
    assert_gram_diagonal_is_diagonal_of_gram_matrix(spec, operator)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='rows')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='dense')
def test_gram_diagonal_is_diagonal_of_gram_matrix_for_dense_row_subsets(spec, operator, y, x0):
    assert_gram_diagonal_is_diagonal_of_gram_matrix(spec, operator)


def assert_rescale_divides_gram_matrix_and_keeps_iterates(spec, operator, y, x0):
    D, _ = normalize_operator(operator)
    model = perturb_weights(build_model(spec, r_diag_of(D)))
    with torch.no_grad():
        G, x = model.gram_matrix(D), spec.solve(model, y, D, x0)
        model.rescale(3.7)
        torch.testing.assert_close(model.gram_matrix(D), G / 3.7)
        torch.testing.assert_close(spec.solve(model, y, D, x0), x)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='cmf')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='learned')
def test_rescale_divides_gram_matrix_and_keeps_iterates(spec, operator, y, x0):
    """Retained or removed diagonal, microphone subsets and CV row masks, nonidentity weights."""
    assert_rescale_divides_gram_matrix_and_keeps_iterates(spec, operator, y, x0)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='rows')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag=('learned', 'dense'))
def test_rescale_divides_gram_matrix_and_keeps_iterates_for_dense_row_subsets(spec, operator, y, x0):
    assert_rescale_divides_gram_matrix_and_keeps_iterates(spec, operator, y, x0)


def set_weights_from_reduced(model, Wt, r_diag):
    """Weights with the same ``G``, built from the reduced ``Wt`` and ``W1 = C(Wt)``, the dense congruence.

    SW: ``B = W1^T W1``, LFISTA: ``B1 = W1``, SWR: ``Br = Wt^H Wt``, R: ``Br1 = Wt``. Measurement
    weights (``B2``, ``Br2``) and the NA controller keep their values: they do not enter ``G``.
    """
    W1 = congruence_weight(Wt.real, Wt.imag, NUM_MICS, r_diag)
    S = Wt.mH @ Wt
    values = {'B': W1.mT @ W1, 'B1': W1, 'Br_re': S.real, 'Br_im': S.imag, 'Br1_re': Wt.real, 'Br1_im': Wt.imag}
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if name in values:
                parameter.copy_(values[name])
    return W1.mT @ W1


@pytest.mark.parametrize('batched', [False, True], ids=['shared-H', 'batched-H'])
@pytest.mark.parametrize('operator_type', [CMFDictionary, CMFPropagation])
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='unfolded')
def test_weights_from_reduced_matrix_give_closed_form_without_masks(spec, operator_type, batched):
    """Dense complex ``Wt``, full CSM: ``G[l, j] = |a_j^H Wt^H Wt a_l|^2`` for unit-norm ``a``."""
    rng = torch.Generator().manual_seed(21)
    H = torch.randn((BATCH, NUM_MICS, NUM_SOURCES) if batched else (NUM_MICS, NUM_SOURCES), dtype=torch.complex128,
                    generator=rng)
    Wt = torch.eye(NUM_MICS, dtype=torch.complex128) + 0.3 * torch.randn(NUM_MICS, NUM_MICS, dtype=torch.complex128,
                                                                         generator=rng)
    D, _ = normalize_operator(operator_type(H))
    model = perturb_weights(build_model(spec))
    set_weights_from_reduced(model, Wt, r_diag=False)
    with torch.no_grad():
        A = H / torch.linalg.vector_norm(H, dim=-2, keepdim=True)
        expected = (A.mH @ Wt.mH @ Wt @ A).abs().square().mT
        torch.testing.assert_close(model.gram_matrix(D), expected)
        normalized = expected / expected.diagonal(dim1=-2, dim2=-1).unsqueeze(-1)
        torch.testing.assert_close(model.gram_matrix(D, normalize_diagonal=True), normalized)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='cmf')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='unfolded')
def test_weights_from_real_diagonal_matrix_agree_on_masks(spec, operator, y, x0):
    """A real diagonal ``Wt`` couples no rows of ``hvec``, so masking commutes with ``W1^T W1``.

    Then all models give ``G = D^T B^T D`` with ``B = (W1^T W1)[rows, rows]``, also on microphone
    subsets and CV row masks (in general, masks restrict ``W1`` before it is composed).
    """
    D, _ = normalize_operator(operator)
    Wt = torch.diag(torch.tensor([1.3, 0.6, 0.9, 1.7], dtype=torch.float64)).to(torch.complex128)
    model = perturb_weights(build_model(spec, r_diag_of(D)))
    B = set_weights_from_reduced(model, Wt, r_diag_of(D))
    with torch.no_grad():
        A = D.dense_matrix()
        expected = (restrict(B, D.rows) @ A).mT @ A
        torch.testing.assert_close(model.gram_matrix(D), expected)


def assert_proxy_is_gram_matrix_times_error(spec, operator, x0):
    """For ``y = D x*``, the error proxy is ``u = D^T B^T (y - D z) = G (x* - z)``."""
    D, _ = normalize_operator(operator)
    x_star = x0.abs()
    z = torch.randn(x0.shape, dtype=x0.dtype, generator=torch.Generator().manual_seed(9))
    model = perturb_weights(build_model(spec, r_diag_of(D)))
    with torch.no_grad():
        y = D.forward(x_star)
        y, _, D, proxy, _, _ = model._prepare_update(y, None, D)
        u = proxy(residual(y, D, z))
        expected = (model.gram_matrix(D) @ (x_star - z).unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(u, expected)
    torch.testing.assert_close(u.abs().sum(1), expected.abs().sum(1))  # the NA error feature


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='cmf')
@parametrize_with_cases(SPEC, cases=ModelCases)
def test_proxy_is_gram_matrix_times_error(spec, operator, y, x0):
    """Retained or removed diagonal, microphone subsets and CV row masks, nonidentity weights."""
    assert_proxy_is_gram_matrix_times_error(spec, operator, x0)


@parametrize_with_cases(PROBLEM, cases=ProblemCases, has_tag='rows')
@parametrize_with_cases(SPEC, cases=ModelCases, has_tag='dense')
def test_proxy_is_gram_matrix_times_error_for_dense_row_subsets(spec, operator, y, x0):
    assert_proxy_is_gram_matrix_times_error(spec, operator, x0)
