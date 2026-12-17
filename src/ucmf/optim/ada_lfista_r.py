"""Two-weight reduced Ada-LFISTA (Ada-LFISTA-R) for CMF measurements.

Like ``AdaLFISTA``, but both ``m x m`` auxiliary weights are congruences with
learned complex ``c x c`` matrices ``Br1`` (recurrence ``R``) and ``Br2``
(measurement branch ``M``), as in ``AdaLFISTASWR``. By default
(``weight_mode='matrix_free'``), neither weight is materialized; ``'factored'`` and
``'precomputed'`` form both dense weights once per solve and continue as ``AdaLFISTA``.
``Br1 = Br2 = I`` recovers FISTA.

The direction is the chain ``r = y - A z``, ``u = R.T @ (C1 @ r)``,
``(u + offset) / m`` of :mod:`~ucmf.optim.ada_lfista` (see its derivation), with
``C1`` the active congruence of ``Br1``. Masks restrict ``C1`` before it is composed;
the full-CSM simplification to the congruence with ``Br1^H Br1`` does not hold then.
"""

from .ista import FISTA
from .learned_params import LearnedParams
from .neural_augmentation import NeuralAugmentation
from .weights import (
    apply_to_columns,
    make_active_propagation_weight,
    make_propagation_weight_operator,
    validate_cmf_operator,
)

import torch
from torch import nn


class _ReducedTwoWeights(FISTA):
    """Update direction ``(R.T @ (C1 @ r) + offset) / m``; ``Br1`` defines ``C1``, ``Br2`` ``M``."""

    def __init__(self, *, num_mics, nonnegative=True, callbacks=None, r_diag=False, weight_mode='matrix_free'):
        super().__init__(nonnegative=nonnegative, callbacks=callbacks)
        if weight_mode not in ('matrix_free', 'factored', 'precomputed'):
            raise ValueError("weight_mode must be 'matrix_free', 'factored' or 'precomputed'.")
        self.weight_mode = weight_mode
        if num_mics <= int(r_diag):
            raise ValueError(f'num_mics must exceed {int(r_diag)} for r_diag={r_diag}, got {num_mics}.')
        self.num_mics, self.r_diag = num_mics, r_diag
        self.Br1_re = nn.Parameter(torch.eye(num_mics))
        self.Br1_im = nn.Parameter(torch.zeros(num_mics, num_mics))
        self.Br2_re = nn.Parameter(torch.eye(num_mics))
        self.Br2_im = nn.Parameter(torch.zeros(num_mics, num_mics))

    def _gram_factors(self, operator, D):
        """``(C1 D, C1 D)``, ``C1`` the active congruence of ``Br1``, see ``ISTA._gram_factors``."""
        validate_cmf_operator(operator, self.num_mics, self.r_diag)
        C1D = apply_to_columns(make_active_propagation_weight(operator, self.Br1_re, self.Br1_im), D)
        return C1D, C1D

    def _rescale_weights(self, s):
        """``G -> G / s`` and ``M -> M / s``: ``Br1 / s^(1/4)``, ``Br2 / sqrt(s)``."""
        for weight in (self.Br1_re, self.Br1_im):
            weight.div_(s**0.25)
        for weight in (self.Br2_re, self.Br2_im):
            weight.div_(s**0.5)

    def _prepare_update(self, y, x0, operator):
        """Check CMF coordinates, detach the operator and bind the two-weight direction.

        For a microphone subset, align ``y`` with ``operator.rows``.
        """
        validate_cmf_operator(operator, self.num_mics, self.r_diag)
        y, x0, operator = self._prepare_operator_inputs(y, x0, operator)
        recurrent_weight = make_active_propagation_weight(operator, self.Br1_re, self.Br1_im)
        recurrent_operator = make_propagation_weight_operator(operator, self.Br1_re, self.Br1_im, self.weight_mode)
        weight_operator = make_propagation_weight_operator(operator, self.Br2_re, self.Br2_im, self.weight_mode)
        # Constant per solve, see the docstring of ucmf.optim.ada_lfista.
        offset = weight_operator.adjoint(y) - recurrent_operator.adjoint(recurrent_weight.forward(y))

        def proxy(r):
            return recurrent_operator.adjoint(recurrent_weight.forward(r))

        return y, x0, operator, proxy, offset, {'A': operator, 'y': y}


class AdaLFISTAR(LearnedParams, _ReducedTwoWeights):
    """Ada-LFISTA with two independent complex auxiliary propagation matrices.

    ``Br1`` defines the recurrence ``R``, and ``Br2`` the measurement branch
    ``M``. Both start at identity. The update direction is
    ``(M.T @ y - R.T @ (R @ z)) / m``. With a removed diagonal, both weights act
    on zero-diagonal CSMs and keep only the off-diagonal output. All arguments
    are keyword-only.

    Parameters
    ----------
    num_iterations : int
        Number of unfolded iterations (layers).
    gamma_init : float
        Initial applied step size of every iteration.
    theta_init : float
        Initial applied soft-threshold of every iteration.
    num_mics : int
        Number of microphones of the full array.
    nonnegative : bool, optional
        If True (default), constrain the solution to ``x >= 0``.
    callbacks : list of IterationCallback, optional
        Solver callbacks; end callbacks get the operator ``A`` and ``y``.
    r_diag : bool, optional
        Whether the CSM diagonal is omitted (default False); must match the operator.
    weight_mode : {'matrix_free', 'factored', 'precomputed'}, optional
        ``'matrix_free'`` (default) applies the congruence; ``'factored'`` and ``'precomputed'``
        form the dense weight once per solve, see
        :func:`~ucmf.optim.weights.make_propagation_weight_operator`.
    """


class NA_AdaLFISTAR(NeuralAugmentation, _ReducedTwoWeights):
    """NA-Ada-LFISTA-R: trainable ``Br1_*`` and ``Br2_*``; an LSTM predicts the step parameters.

    Same update direction as :class:`AdaLFISTAR`, but the step size and threshold
    are predicted per sample and iteration from the residual and error-proxy norms,
    see :class:`~ucmf.optim.neural_augmentation.NeuralAugmentation`. Any ``t >= 0``
    is allowed. Call ``init_normalizers`` once before solving. All arguments are
    keyword-only.

    Parameters
    ----------
    gamma_init : float
        Initial applied step size of the controller readout.
    theta_init : float
        Initial applied soft-threshold of the controller readout.
    lstm_dim : int, optional
        Hidden size of the LSTM controller (default 128).
    num_mics : int
        Number of microphones of the full array.
    nonnegative : bool, optional
        If True (default), constrain the solution to ``x >= 0``.
    callbacks : list of IterationCallback, optional
        Solver callbacks; end callbacks get the operator ``A`` and ``y``.
    r_diag : bool, optional
        Whether the CSM diagonal is omitted (default False); must match the operator.
    weight_mode : {'matrix_free', 'factored', 'precomputed'}, optional
        ``'matrix_free'`` (default) applies the congruence; ``'factored'`` and ``'precomputed'``
        form the dense weight once per solve, see
        :func:`~ucmf.optim.weights.make_propagation_weight_operator`.
    """
