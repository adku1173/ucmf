"""Explicit loops retain scheduling, recurrent autograd, and callback behavior."""

from ucmf import FISTA, ISTA
from ucmf.optim import IntermediateOutputCollector
from ucmf.optim.operator import MatrixMult

from helpers import StopAt, reference_iterates, scheduled_step_params

import pytest
import torch


def scheduled_reference(A, y, x0, gammas, thetas, *, accelerated):
    """Final iterate of the shared dense reference with the classical direction."""
    step_params = scheduled_step_params(gammas, thetas)
    identity = torch.eye(A.shape[0], dtype=A.dtype)
    return reference_iterates(A, A, identity, A, y, x0, len(gammas), step_params, accelerated=accelerated)[-1]


class ScheduledFISTA(FISTA):
    """Test-only ALFISTA-style subclass, not a migrated production model."""

    def __init__(self, callbacks=None):
        super().__init__(nonnegative=False, callbacks=callbacks)
        self.gammas = torch.nn.Parameter(torch.tensor([0.1, 0.3, 0.2], dtype=torch.float64))
        self.thetas = torch.nn.Parameter(torch.tensor([0.01, 0.02, 0.015], dtype=torch.float64))

    def forward(self, y, x0=None, t=1, operator=None):
        y, x0, operator, proxy, offset, callback_metadata = self._prepare_update(y, x0, operator)
        return self._iterate_accelerated(
            x0, t, self._step_params,
            update=self._make_update(y, operator, proxy, offset),
            callback_metadata=callback_metadata,
        )

    def _step_params(self, k):
        return self.gammas[k], self.thetas[k]


def test_scheduled_steps_match_reference_values_and_gradients():
    outputs = IntermediateOutputCollector()
    solver = ScheduledFISTA(callbacks=[outputs])
    A = torch.tensor([[1.0, 0.2], [0.1, 1.3]], dtype=torch.float64)
    y = torch.tensor([[1.0, 0.5]], dtype=A.dtype, requires_grad=True)
    actual = solver(y, operator=MatrixMult(A), t=3)
    expected = scheduled_reference(A, y, torch.zeros_like(y), solver.gammas, solver.thetas, accelerated=True)
    torch.testing.assert_close(actual, expected)

    variables = (solver.gammas, solver.thetas, y)
    actual_grads = torch.autograd.grad(actual.square().sum(), variables, retain_graph=True)
    expected_grads = torch.autograd.grad(expected.square().sum(), variables)
    for actual_grad, expected_grad in zip(actual_grads, expected_grads, strict=True):
        torch.testing.assert_close(actual_grad, expected_grad)
    sum(x.square().sum() for x in outputs.intermediates).backward()
    assert solver.gammas.grad is not None and torch.all(solver.gammas.grad.abs() > 0)
    assert solver.thetas.grad is not None and torch.all(solver.thetas.grad.abs() > 0)
    assert len(outputs.intermediates) == 3
    assert list(solver.state_dict()) == ['gammas', 'thetas']


@pytest.mark.parametrize('solver_type', [ISTA, FISTA])
def test_own_recurrent_loop_keeps_graphs_and_resets_local_hidden_state(solver_type):
    visited = []

    class RecurrentSolver(solver_type):
        def __init__(self):
            super().__init__(nonnegative=False)
            self.gain = torch.nn.Parameter(torch.tensor(0.2, dtype=torch.float64))

        def _iterate(self, x0, gamma, theta, t, *, update, callback_metadata):
            shrink_func = self.get_shrink_func()
            x = x0.clone()
            z = x0.clone() if solver_type is FISTA else x
            tk = 1.0
            hidden = x0.new_zeros(x0.shape[0], 1)
            cell = x0.new_zeros(x0.shape[0], 1)
            lam = theta / gamma

            self._start_iterations()
            for k in range(t):
                if not self._on_iteration_begin(k, x):
                    break
                visited.append((k, hidden, cell))
                point = z if solver_type is FISTA else x
                direction = update(point)
                cell = torch.tanh(cell + self.gain * direction.mean(dim=1, keepdim=True))
                hidden = 0.5 * hidden + cell
                gamma = 0.1 + hidden.sigmoid() * 0.05
                theta = lam * gamma
                x_next = shrink_func(point + gamma * direction, theta)
                if solver_type is FISTA:
                    tk, z = self._nesterov_momentum(tk, x, x_next)
                x = x_next
                if not self._on_iteration_end(x, gamma, theta, **callback_metadata):
                    break
            return x

    solver = RecurrentSolver()
    A = torch.tensor([[1.0, 0.2], [0.1, 1.3]], dtype=torch.float64)
    y = torch.tensor([[1.0, 0.5]], dtype=A.dtype)
    first = solver(y, operator=MatrixMult(A), gamma=0.2, lam=0.01, t=4)
    first.square().sum().backward()
    first_grad = solver.gain.grad.clone()
    solver.zero_grad()
    second = solver(y, operator=MatrixMult(A), gamma=0.2, lam=0.01, t=4)
    second.square().sum().backward()  # No reference to the first solve's freed graph.

    torch.testing.assert_close(first, second, rtol=0, atol=0)
    torch.testing.assert_close(solver.gain.grad, first_grad)
    assert first_grad.abs() > 0
    assert visited[1][1].grad_fn is not None
    torch.testing.assert_close(visited[0][1], torch.zeros(1, 1, dtype=A.dtype))
    torch.testing.assert_close(visited[4][1], torch.zeros(1, 1, dtype=A.dtype))
    assert visited[0][1] is not visited[4][1]
    assert list(solver.state_dict()) == ['gain']
    assert not any(name in vars(solver) for name in ('x', 'z', 'tk', 'hidden', 'cell'))


def test_schedule_only_runs_for_executed_steps():
    calls = []

    class RecordingSchedule(ScheduledFISTA):
        def _step_params(self, k):
            calls.append(k)
            return super()._step_params(k)

    solver = RecordingSchedule(callbacks=[StopAt(2, 'begin')])
    y = torch.ones(2, dtype=torch.float64)
    for steps in (5, 0, 5):
        solver(y, operator=MatrixMult(torch.eye(2, dtype=y.dtype)), t=steps)
    assert calls == [0, 1, 0, 1]


def test_existing_momentum_hook_can_disable_acceleration():
    class UnacceleratedFISTA(FISTA):
        def _nesterov_momentum(self, tk, x, x_next):
            return 1.0, x_next

    A = torch.tensor([[1.0, 0.2], [0.3, 1.3]])
    y = torch.tensor([[1.0, 0.5]])
    operator = MatrixMult(A)
    expected = ISTA(nonnegative=False)(y, operator=operator, lam=0.01, gamma=0.2, t=9)
    actual = UnacceleratedFISTA(nonnegative=False)(y, operator=operator, lam=0.01, gamma=0.2, t=9)
    torch.testing.assert_close(actual, expected)


@pytest.mark.parametrize('solver_type', [ISTA, FISTA])
def test_update_and_callback_hooks_are_dispatched(solver_type):
    seen = []

    class CustomSolver(solver_type):
        def _make_update(self, y, operator, proxy, offset):
            seen.append('prepare update')
            update = super()._make_update(y, operator, proxy, offset)

            def scaled_update(x):
                seen.append('update')
                return 2 * update(x)

            return scaled_update

        def _start_iterations(self):
            seen.append('start')
            super()._start_iterations()

        def _on_iteration_begin(self, k, x):
            seen.append('begin')
            return super()._on_iteration_begin(k, x)

        def _on_iteration_end(self, x, gamma, theta, **callback_metadata):
            seen.append('end')
            return super()._on_iteration_end(x, gamma, theta, **callback_metadata)

    A = torch.eye(2)
    y = torch.ones(1, 2)
    operator = MatrixMult(A)
    actual = CustomSolver()(y, operator=operator, lam=0.0, gamma=0.2, t=3)
    expected = solver_type()(y, operator=operator, lam=0.0, gamma=0.4, t=3)
    torch.testing.assert_close(actual, expected)
    assert seen == ['prepare update', 'start'] + ['begin', 'update', 'end'] * 3


