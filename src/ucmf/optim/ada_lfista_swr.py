"""Single-weight reduced Ada-LFISTA (Ada-LFISTA-SWR) for CMF measurements.

Like ``AdaLFISTASW``, but the ``m x m`` auxiliary weight ``B`` is not stored.
It is the congruence with a learned complex ``Br = Br_re + i Br_im`` (``c x c``,
``c`` microphones) in the Frobenius-isometric vectorization ``hvec``:

    B v = hvec(Br hvec*(v) Br^H),     B^T v = hvec(Br^H hvec*(v) Br).

With ``r_diag=True``, ``hvec*`` restores a zero diagonal before weighting and
``hvec`` drops it afterwards. By default (``weight_mode='matrix_free'``), neither ``B`` nor
``W = B @ A`` is materialized; ``'factored'`` and ``'precomputed'`` form the dense ``B`` once per
solve and continue as ``AdaLFISTASW``.
``Br = I`` gives ``B = I``, recovering FISTA. The general update is:

    x_next = shrink(z + gamma_k * A^T B^T (y - A z) / m, theta_k)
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


class _ReducedSingleWeight(FISTA):
    """Update direction ``A^T B^T (y - A z) / m`` with ``B`` the congruence with ``Br``."""

    def __init__(self, *, num_mics, nonnegative=True, callbacks=None, r_diag=False, weight_mode='matrix_free'):
        super().__init__(nonnegative=nonnegative, callbacks=callbacks)
        if weight_mode not in ('matrix_free', 'factored', 'precomputed'):
            raise ValueError("weight_mode must be 'matrix_free', 'factored' or 'precomputed'.")
        self.weight_mode = weight_mode
        if num_mics <= int(r_diag):
            raise ValueError(f'num_mics must exceed {int(r_diag)} for r_diag={r_diag}, got {num_mics}.')
        self.num_mics = num_mics
        self.r_diag = r_diag
        self.Br_re = nn.Parameter(torch.eye(num_mics))
        self.Br_im = nn.Parameter(torch.zeros(num_mics, num_mics))

    def _gram_factors(self, operator, D):
        """``(B D, D)`` with the active congruence ``B`` of ``Br``, see ``ISTA._gram_factors``."""
        validate_cmf_operator(operator, self.num_mics, self.r_diag)
        return apply_to_columns(make_active_propagation_weight(operator, self.Br_re, self.Br_im), D), D

    def _rescale_weights(self, s):
        """``G -> G / s``: ``Br / sqrt(s)`` (the congruence is quadratic)."""
        for weight in (self.Br_re, self.Br_im):
            weight.div_(s**0.5)

    def _prepare_update(self, y, x0, operator):
        """Check CMF coordinates, detach the operator and bind the weighted direction.

        For a microphone subset, ``operator.mics`` must index the full array
        of ``Br`` and ``y`` must follow ``operator.rows`` in the full vectorization.
        """
        validate_cmf_operator(operator, self.num_mics, self.r_diag)
        y, x0, operator = self._prepare_operator_inputs(y, x0, operator)
        weight_operator = make_propagation_weight_operator(operator, self.Br_re, self.Br_im, self.weight_mode)
        # Error proxy u = W.T r; a single weight has no offset, so the direction is u / m.
        return y, x0, operator, weight_operator.adjoint, 0.0, {'A': operator, 'y': y}


class AdaLFISTASWR(LearnedParams, _ReducedSingleWeight):
    """Ada-LFISTA-SWR with trainable ``Br_re``, ``Br_im``, ``gamma`` and ``theta``.

    All arguments are keyword-only.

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


class NA_AdaLFISTASWR(NeuralAugmentation, _ReducedSingleWeight):
    """NA-Ada-LFISTA-SWR: trainable ``Br_re`` and ``Br_im``; an LSTM predicts the step parameters.

    Same update direction as :class:`AdaLFISTASWR`, but the step size and threshold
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
