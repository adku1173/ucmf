"""Mutual coherence of a dictionary and generalized mutual coherence of auxiliary weights.

For a dictionary ``D`` with unit-norm columns (see :func:`ucmf.scaling.normalize_operator`) and
an auxiliary weight ``B`` on its active rows, the generalized Gram matrix is

    G = D^T B^T D,    G[l, j] = (B d_l)^T d_j.

With ``B = I``, ``G = D^T D`` and :func:`mutual_coherence` is the mutual coherence of ``D``.
For unit-diagonal ``G``, :func:`generalized_mutual_coherence` returns ``max_{i != j} |G_ij|``.
Without that constraint, the conditions of Aberdam et al. (Ada-LISTA, Thm. 2) separately bound
``eps_d = max_i |G_ii - 1|`` (:func:`diagonal_deviation`) and ``max_{i != j} |G_ij|``
(:func:`mutual_coherence`).
For ``y = D x*``, the error proxy of the solvers is ``u = D^T B^T (y - D z) = G (x* - z)``.
Optional row normalization ``G[i, j] / G[i, i]`` measures coupling relative to each atom's
own response; it does not change the solver proxy.
"""

import torch


def gram_matrix(operator, weight=None, *, normalize_diagonal=False):
    """Form the generalized Gram matrix ``G = D^T B^T D``.

    Parameters
    ----------
    operator : LinearOperator
        Dictionary ``D`` with unit-norm columns on its active rows; it provides ``dense_matrix``
        and is treated as fixed.
    weight : Tensor, optional
        Dense auxiliary weight ``B`` on the active rows, shared ``(m, m)`` or per problem
        ``(B, m, m)``; None for the identity.
    normalize_diagonal : bool, optional
        Divide each row by its diagonal entry to obtain unit diagonal. False returns raw ``G``.

    Returns
    -------
    Tensor
        ``G`` of shape ``(n, n)``, or ``(B, n, n)`` if the operator or the weight is per problem;
        differentiable in ``weight``.

    Raises
    ------
    ValueError
        If a column norm of ``D`` differs from 1 by more than ``sqrt(eps)`` of its dtype,
        or if normalization is requested and a diagonal entry is zero.
    """
    D = _dense_dictionary(operator)
    return _gram(D if weight is None else weight @ D, D, normalize_diagonal)


def _dense_dictionary(operator):
    """Detached dense ``D`` of an operator with unit-norm columns (checked)."""
    D = operator.detached().dense_matrix()
    deviation = (torch.linalg.vector_norm(D, dim=-2) - 1).abs().max()
    if deviation > torch.finfo(D.dtype).eps ** 0.5:
        msg = f'operator must have unit column norms (max deviation {deviation:.1e}); see normalize_operator.'
        raise ValueError(msg)
    return D


def _gram(left, right, normalize_diagonal):
    """``G = left^T right`` of ``(m, n)`` or ``(B, m, n)`` matrices, optionally row-normalized."""
    G = left.mT @ right
    if normalize_diagonal:
        diagonal = G.diagonal(dim1=-2, dim2=-1)
        if (diagonal == 0).any():
            msg = 'cannot normalize Gram matrix with a zero diagonal entry.'
            raise ValueError(msg)
        G = G / diagonal.unsqueeze(-1)
    return G


def mutual_coherence(G):
    """Return the largest off-diagonal magnitude ``max_{i != j} |G_ij|``.

    For ``G = D^T D`` with unit-norm columns of ``D``, this is the mutual coherence of ``D``.
    This function does not check the diagonal.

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


def generalized_mutual_coherence(G):
    """Return ``max_{i != j} |G_ij|`` for a cross-Gram matrix with unit diagonal.

    Parameters
    ----------
    G : Tensor
        Cross-Gram matrix ``A^T B`` of shape ``(n, n)`` or ``(B, n, n)``.

    Returns
    -------
    Tensor
        Scalar or per-problem values of shape ``(B,)``.

    Raises
    ------
    ValueError
        If a diagonal entry differs from 1 by more than ``sqrt(eps)`` of its dtype.
    """
    deviation = diagonal_deviation(G).amax()
    if not deviation <= torch.finfo(G.dtype).eps ** 0.5:
        msg = f'cross-Gram matrix must have unit diagonal (max deviation {deviation:.1e}).'
        raise ValueError(msg)
    return mutual_coherence(G)


def diagonal_scale(*diagonals):
    """Return the scale ``c = (min + max) / 2`` of the diagonal entries of all Gram matrices.

    ``c`` minimizes the diagonal deviation of ``G / c``, see :func:`diagonal_deviation`. A shared
    weight with several dictionaries (e.g. frequencies) has one ``c`` over all their matrices.

    Parameters
    ----------
    *diagonals : Tensor
        Gram diagonals of shape ``(n,)`` or ``(B, n)`` (e.g. ``ISTA.gram_diagonal``, or
        ``G.diagonal(dim1=-2, dim2=-1)``); ``n`` may differ between them.

    Returns
    -------
    Tensor
        Scalar ``c``.
    """
    entries = torch.cat([diagonal.flatten() for diagonal in diagonals])
    return (entries.amin() + entries.amax()) / 2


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
