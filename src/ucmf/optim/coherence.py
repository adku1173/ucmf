"""Mutual coherence of a dictionary and generalized mutual coherence of auxiliary weights.

For a dictionary ``D`` with unit-norm columns (see :func:`ucmf.scaling.normalize_operator`) and
an auxiliary weight ``B`` on its active rows, the generalized Gram matrix is

    G = D^T B^T D,    G[l, j] = (B d_l)^T d_j.

With ``B = I``, ``G = D^T D`` and :func:`mutual_coherence` is the mutual coherence of ``D``.
The conditions of Aberdam et al. (Ada-LISTA, Thm. 2) bound ``eps_d = max_i |G_ii - 1|``
(:func:`diagonal_deviation`) and ``mu_bar = max_{i != j} |G_ij|`` (:func:`mutual_coherence`).
For ``y = D x*``, the error proxy of the solvers is ``u = D^T B^T (y - D z) = G (x* - z)``.
"""

import torch


def gram_matrix(operator, weight=None):
    """Form the generalized Gram matrix ``G = D^T B^T D``.

    Parameters
    ----------
    operator : LinearOperator
        Dictionary ``D`` with unit-norm columns on its active rows; it provides ``dense_matrix``
        and is treated as fixed.
    weight : Tensor, optional
        Dense auxiliary weight ``B`` on the active rows, shared ``(m, m)`` or per problem
        ``(B, m, m)``; None for the identity.

    Returns
    -------
    Tensor
        ``G`` of shape ``(n, n)``, or ``(B, n, n)`` if the operator or the weight is per problem;
        differentiable in ``weight``.

    Raises
    ------
    ValueError
        If a column norm of ``D`` differs from 1 by more than ``sqrt(eps)`` of its dtype.
    """
    D = operator.detached().dense_matrix()
    deviation = (torch.linalg.vector_norm(D, dim=-2) - 1).abs().max()
    if deviation > torch.finfo(D.dtype).eps ** 0.5:
        msg = f'operator must have unit column norms (max deviation {deviation:.1e}); see normalize_operator.'
        raise ValueError(msg)
    weighted = D if weight is None else weight @ D
    return weighted.mT @ D


def mutual_coherence(G):
    """Return the largest off-diagonal magnitude ``max_{i != j} |G_ij|``.

    For ``G = D^T D`` this is the mutual coherence of ``D``; for a generalized Gram matrix, the
    generalized mutual coherence ``mu_bar``.

    Parameters
    ----------
    G : Tensor
        Gram matrix of shape ``(n, n)`` or ``(B, n, n)``.

    Returns
    -------
    Tensor
        Scalar or per-problem values of shape ``(B,)``.
    """
    diagonal = torch.eye(G.shape[-1], dtype=torch.bool, device=G.device)
    return G.abs().masked_fill(diagonal, 0).amax(dim=(-2, -1))


def diagonal_deviation(G):
    """Return the diagonal deviation ``eps_d = max_i |G_ii - 1|``.

    Parameters
    ----------
    G : Tensor
        Gram matrix of shape ``(n, n)`` or ``(B, n, n)``.

    Returns
    -------
    Tensor
        Scalar or per-problem values of shape ``(B,)``.
    """
    return (G.diagonal(dim1=-2, dim2=-1) - 1).abs().amax(dim=-1)
