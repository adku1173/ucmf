"""Snapshot regression of every solver with pytest-regtest.

``SolverCases`` runs every solver on every compatible problem of ``ProblemCases`` (all
operator variants, both ``r_diag`` settings) with every ``weight_mode`` and ``nonnegative``
setting, and returns all iterates followed by the gradients of ``||x_T||^2`` in the weights
and ``y`` as one array. Incompatible combinations are never generated: reduced models need
CMF operators, and ``weight_mode='precomputed'`` needs a ``CMFDictionary`` or ``MatrixMult``.
The cases live in this module because pytest-cases creates the fixtures of the nested
``ProblemCases`` here, where the test can see them.

NA models run with a zero readout weight, i.e. constant ``gamma`` / ``theta``; the snapshots
cover their update, but not the controller features.

To overwrite the snapshots after an intended change, run:
```bash
uv run pytest --regtest-reset tests/regression/test_solvers.py
```
"""

from ucmf.optim import IntermediateOutputCollector
from ucmf.optim.neural_augmentation import NeuralAugmentation

from cases.models import ModelCases, build_model, perturb_weights
from cases.problems import ProblemCases
from helpers import r_diag_of

import torch
from pytest_cases import filters as ft
from pytest_cases import parametrize, parametrize_with_cases

NONNEGATIVE = parametrize('nonnegative', [False, True], ids=['signed', 'nonnegative'])
DENSE_OPERATORS = ft.has_tag('dictionary') | ft.has_tag('rows')
RTOL, ATOL = 1e-10, 1e-12


def solver_result(spec, operator, y, x0, nonnegative, **model_kwargs):
    """All iterates, then the gradients in the weights and ``y``, flattened into one array."""
    model = perturb_weights(build_model(spec, r_diag_of(operator), nonnegative=nonnegative, **model_kwargs))
    if isinstance(model, NeuralAugmentation):
        with torch.no_grad():
            model.controller.linear.weight.zero_()
    collector = IntermediateOutputCollector()
    model.callbacks = [collector]
    y = y.clone().requires_grad_()
    x = spec.solve(model, y, operator, x0)
    # The controller gradients depend on the features, which these results do not cover.
    weights = [p for name, p in model.named_parameters() if not name.startswith('controller.')]
    grads = torch.autograd.grad(x.square().sum(), (*weights, y))
    iterates = torch.stack(collector.intermediates).detach()
    return torch.cat([iterates.flatten(), *(grad.flatten() for grad in grads)]).numpy()


class SolverCases:
    @NONNEGATIVE
    @parametrize_with_cases('operator, y, x0', cases=ProblemCases)
    @parametrize_with_cases('spec', cases=ModelCases, has_tag='classical')
    def case_classical(self, spec, operator, y, x0, nonnegative):
        return solver_result(spec, operator, y, x0, nonnegative)

    @NONNEGATIVE
    @parametrize_with_cases('operator, y, x0', cases=ProblemCases)
    @parametrize_with_cases('spec', cases=ModelCases, has_tag=('unfolded', 'dense'))
    def case_dense(self, spec, operator, y, x0, nonnegative):
        return solver_result(spec, operator, y, x0, nonnegative, weight_mode='factored')

    @NONNEGATIVE
    @parametrize_with_cases('operator, y, x0', cases=ProblemCases, filter=DENSE_OPERATORS)
    @parametrize_with_cases('spec', cases=ModelCases, has_tag=('unfolded', 'dense'))
    def case_dense_precomputed(self, spec, operator, y, x0, nonnegative):
        return solver_result(spec, operator, y, x0, nonnegative, weight_mode='precomputed')

    @NONNEGATIVE
    @parametrize('weight_mode', ['matrix_free', 'factored'])
    @parametrize_with_cases('operator, y, x0', cases=ProblemCases, has_tag='cmf')
    @parametrize_with_cases('spec', cases=ModelCases, has_tag='matrix_free')
    def case_reduced(self, spec, operator, y, x0, weight_mode, nonnegative):
        return solver_result(spec, operator, y, x0, nonnegative, weight_mode=weight_mode)

    @NONNEGATIVE
    @parametrize_with_cases('operator, y, x0', cases=ProblemCases, has_tag='dictionary')
    @parametrize_with_cases('spec', cases=ModelCases, has_tag='matrix_free')
    def case_reduced_precomputed(self, spec, operator, y, x0, nonnegative):
        return solver_result(spec, operator, y, x0, nonnegative, weight_mode='precomputed')


@parametrize_with_cases('result', cases=SolverCases)
def test_solver(snapshot, result):
    snapshot.check(result, rtol=RTOL, atol=ATOL)
