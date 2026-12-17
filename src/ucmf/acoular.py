"""Acoular solver backends for ucmf's PyTorch FISTA and IR-FISTA-B.

Importing this module registers two backends for Acoular's
:class:`acoular.solvers.FISTALassoSolver` (family ``'fista_lasso'``), so a problem can
switch between PyLops and ucmf by changing only the ``backend`` trait::

    import acoular
    import ucmf.acoular  # registers backend='ucmf' and backend='ucmf_ir_fista_b'
    from acoular.solvers import FISTALassoSolver

    solver = FISTALassoSolver(backend='ucmf', n_iter=2000, backend_kwargs={'device': 'cuda'})
    solver.backend = 'ucmf_ir_fista_b'  # same problem, working-set IR-FISTA-B
    solver.backend = 'pylops'  # same problem, PyLops FISTA

Import Acoular before ``ucmf`` (``import acoular`` first): ``ucmf`` loads NumPy via
PyTorch, and Acoular must be loaded before NumPy.
"""

from acoular.solvers import SolverOutput, register_solver_backend

from .optim import FISTA, IRFISTAB, SolutionChangeStopper
from .optim.operator import MatrixMult
from .optim.utils import default_gamma_from_operator

import torch


def _torch_inputs(dictionary, data, backend_kwargs):
    """Pop ``device``, ``precision`` and ``x0`` from ``backend_kwargs`` and convert the inputs.

    Returns the operator, the data and the warm start (or ``None``) as tensors.
    """
    device = backend_kwargs.pop('device', 'cpu')
    dtype = getattr(torch, backend_kwargs.pop('precision', 'float64'))
    x0 = backend_kwargs.pop('x0', None)
    operator = MatrixMult(torch.as_tensor(dictionary, dtype=dtype, device=device))
    y = torch.as_tensor(data, dtype=dtype, device=device)
    x0 = None if x0 is None else torch.as_tensor(x0, dtype=dtype, device=device)
    return operator, y, x0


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
    operator, y, x0 = _torch_inputs(dictionary, data, backend_kwargs)
    callbacks = [SolutionChangeStopper(**backend_kwargs)] if backend_kwargs else []
    with torch.no_grad():
        x = FISTA(nonnegative=nonnegative, callbacks=callbacks)(y, x0=x0, t=n_iter, operator=operator, lam=alpha)
    info = {'num_steps': callbacks[0].num_steps, 'converged': callbacks[0].converged} if callbacks else {}
    return SolverOutput(solution=x[0].cpu().numpy(), info=info)


def ucmf_ir_fista_b_backend(dictionary, data, alpha, nonnegative, n_iter, backend_kwargs):
    """Solve L1-regularized least squares for one frequency bin with ucmf's IR-FISTA-B.

    Same objective and ``alpha`` convention as :func:`ucmf_fista_lasso_backend`.
    IR-FISTA-B solves reduced problems on a working set of sources and stops once the
    natural KKT residual of the full problem is below its tolerance. The initial
    inverse curvature is FISTA's default step ``1 / L`` of the full dictionary, an upper
    bound for all reduced problems; IR-FISTA-B halves ``L`` once per outer sweep and
    increases it by backtracking. Without it, IR-FISTA-B starts at ``L = 1``, far above
    ``||A||² / m`` of unit-norm CMF dictionaries, and takes many more inner steps.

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
        Maximum number of outer working-set sweeps (not proximal steps).
    backend_kwargs : dict
        Shallow copy of the solver's options: ``device``, ``precision`` and ``x0`` as for
        :func:`ucmf_fista_lasso_backend`. Any remaining options (e.g. ``tol``, ``rtol``,
        ``inner_max_iter``) are passed to :class:`ucmf.optim.IRFISTAB`.

    Returns
    -------
    SolverOutput
        Solution as a NumPy array; ``info`` reports the number of outer sweeps
        (``num_steps``) and inner steps (``num_inner_steps``), the final natural KKT
        residual (``natural_residual``) and ``converged``.
    """
    operator, y, x0 = _torch_inputs(dictionary, data, backend_kwargs)
    solver = IRFISTAB(nonnegative=nonnegative, **backend_kwargs)
    with torch.no_grad():
        gamma = default_gamma_from_operator(operator)
        x = solver(y, x0=x0, t=n_iter, operator=operator, lam=alpha, gamma=gamma)
    diagnostics = solver.diagnostics
    row = diagnostics['rows'][0]
    info = {
        'num_steps': row['outer_iterations'],
        'num_inner_steps': row['inner_iterations'],
        'natural_residual': float(diagnostics['natural_residual'][0]),
        'converged': diagnostics['status'][0] == 'converged',
    }
    return SolverOutput(solution=x[0].cpu().numpy(), info=info)


register_solver_backend('fista_lasso', 'ucmf', ucmf_fista_lasso_backend, dependency='torch')
register_solver_backend('fista_lasso', 'ucmf_ir_fista_b', ucmf_ir_fista_b_backend, dependency='torch')
