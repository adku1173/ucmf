"""Acoular solver backend for ucmf's PyTorch FISTA.

Importing this module registers the backend ``'ucmf'`` for Acoular's
:class:`acoular.solvers.FISTALassoSolver` (family ``'fista_lasso'``), so a problem can
switch between PyLops and ucmf by changing only the ``backend`` trait::

    import acoular
    import ucmf.acoular  # registers backend='ucmf'
    from acoular.solvers import FISTALassoSolver

    solver = FISTALassoSolver(backend='ucmf', n_iter=2000, backend_kwargs={'device': 'cuda'})
    solver.backend = 'pylops'  # same problem, PyLops FISTA

Import Acoular before ``ucmf`` (``import acoular`` first): ``ucmf`` loads NumPy via
PyTorch, and Acoular must be loaded before NumPy.
"""

from acoular.solvers import SolverOutput, register_solver_backend

from .optim import FISTA, SolutionChangeStopper
from .optim.operator import MatrixMult

import torch


def ucmf_fista_lasso_backend(dictionary, data, alpha, nonnegative, n_iter, backend_kwargs):
    """Solve L1-regularized least squares for one frequency bin with ucmf's FISTA.

    Acoular passes ``alpha`` already scaled by the zero threshold, so it is used
    directly as ``lam`` in the ucmf objective ``||y - A x||² / (2 m) + lam ||x||₁``,
    which equals Acoular's reference objective.

    Parameters
    ----------
    dictionary : numpy.ndarray
        Scaled dictionary of shape ``(n_data, n_sources)``.
    data : numpy.ndarray
        Scaled measurement data of shape ``(n_data,)``.
    alpha : float
        Regularization strength in ``||A x - y||² / (2 m) + alpha ||x||₁``.
    nonnegative : bool
        Constrain the solution to non-negative values.
    n_iter : int
        Number of iterations (maximum if ``tol`` is set).
    backend_kwargs : dict
        Shallow copy of the solver's options: ``device`` (default ``'cpu'``),
        ``precision`` (``'float64'`` or ``'float32'``, default ``'float64'``) and warm
        start ``x0`` of shape ``(n_sources,)`` in scaled problem coordinates. Any
        remaining options (e.g. ``tol``, ``check_every``) configure early stopping via
        :class:`ucmf.optim.SolutionChangeStopper`; without them, exactly ``n_iter``
        iterations run.

    Returns
    -------
    SolverOutput
        Solution as a NumPy array; with early stopping, ``info`` reports ``num_steps``
        and ``converged``, otherwise it is empty.
    """
    device = backend_kwargs.pop('device', 'cpu')
    dtype = getattr(torch, backend_kwargs.pop('precision', 'float64'))
    x0 = backend_kwargs.pop('x0', None)

    operator = MatrixMult(torch.as_tensor(dictionary, dtype=dtype, device=device))
    y = torch.as_tensor(data, dtype=dtype, device=device)
    x0 = None if x0 is None else torch.as_tensor(x0, dtype=dtype, device=device)
    callbacks = [SolutionChangeStopper(**backend_kwargs)] if backend_kwargs else []
    with torch.no_grad():
        x = FISTA(nonnegative=nonnegative, callbacks=callbacks)(y, x0=x0, t=n_iter, operator=operator, lam=alpha)
    info = {'num_steps': callbacks[0].num_steps, 'converged': callbacks[0].converged} if callbacks else {}
    return SolverOutput(solution=x[0].cpu().numpy(), info=info)


register_solver_backend('fista_lasso', 'ucmf', ucmf_fista_lasso_backend, dependency='torch')
