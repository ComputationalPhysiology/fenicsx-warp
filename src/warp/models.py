import logging

from petsc4py import PETSc

import dolfinx
import dolfinx.fem.petsc
import ufl

logger = logging.getLogger(__name__)


_SIMPLICES = ("interval", "triangle", "tetrahedron")


def default_quadrature_degree(domain: dolfinx.mesh.Mesh) -> int | None:
    """The quadrature degree used when none is given: None (UFL's estimate) on simplices, where
    the forms are integrated exactly at low degree, and 4 on quadrilaterals and hexahedra, where
    UFL estimates degree 14 to 20 for the hyperelastic forms (over 1000 points per cell)."""
    return None if domain.topology.cell_type.name in _SIMPLICES else 4


def _dx(domain: dolfinx.mesh.Mesh, quadrature_degree: int | None) -> ufl.Measure:
    """The cell measure with `quadrature_degree`, or the default for the cell type if None."""
    degree = default_quadrature_degree(domain) if quadrature_degree is None else quadrature_degree
    metadata = {} if degree is None else {"quadrature_degree": degree}
    return ufl.Measure("dx", domain=domain, metadata=metadata)


def solver_options(prefix: str, petsc_options: dict | None) -> dict:
    """The PETSc options a warp's solver gets: `petsc_options`, plus a direct solve
    (``ksp_type=preonly``, ``pc_type=lu``, with MUMPS when PETSc has it) unless a linear solver
    is chosen, in `petsc_options` or as a global option with `prefix` (``ksp_type`` or
    ``pc_type``). A direct solve is robust and reproducible on the small template meshes a warp
    is used for; PETSc's default GMRES with ILU fails at random on hexahedral meshes. For meshes
    of millions of cells, where a direct solve needs much memory, choose an iterative solver."""
    options = dict(petsc_options or {})
    chosen = any(
        key in options or PETSc.Options().hasName(prefix + key) for key in ("ksp_type", "pc_type")
    )
    if chosen:
        return options
    direct = {"ksp_type": "preonly", "pc_type": "lu"}
    if PETSc.Sys.hasExternalPackage("mumps"):
        direct["pc_factor_mat_solver_type"] = "mumps"
    return {**direct, **options}


def _restore_options(prefix: str, options: dict, before: dict[str, str]) -> None:
    """Undo what dolfinx did to PETSc's global options for a solver: it writes `options` there
    with `prefix` and leaves them. New ones are removed; ones the user had set get their value
    back."""
    opts = PETSc.Options()
    for key in options:
        name = prefix + key
        if name in before:
            opts.setValue(name, before[name])
        elif opts.hasName(name):
            opts.delValue(name)


def _global_options(prefix: str) -> dict[str, str]:
    return {k: v for k, v in PETSc.Options().getAll().items() if k.startswith(prefix)}


class ConvergenceError(RuntimeError):
    """Raised when the PETSc solver of a warp does not converge."""


def _reason_name(reasons, reason: int) -> str:
    names = {v: k for k, v in vars(reasons).items() if isinstance(v, int) and not k.startswith("_")}
    return names.get(reason, str(reason))


def check_convergence(solver) -> None:
    """Raise a :class:`ConvergenceError` unless the PETSc solver (SNES or KSP) converged.

    Parameters
    ----------
    solver : petsc4py.PETSc.SNES or petsc4py.PETSc.KSP
        The solver after its solve.

    Raises
    ------
    ConvergenceError
        If the converged reason is not positive.
    """
    reason = solver.getConvergedReason()
    if reason > 0:
        return
    if isinstance(solver, PETSc.SNES):
        kind, name = "SNES", _reason_name(PETSc.SNES.ConvergedReason, reason)
    else:
        kind, name = "KSP", _reason_name(PETSc.KSP.ConvergedReason, reason)
    raise ConvergenceError(
        f"{kind} ({solver.getOptionsPrefix()}) did not converge: {name} ({reason}) "
        f"after {solver.getIterationNumber()} iterations"
    )


def solve_laplace(
    domain: dolfinx.mesh.Mesh,
    V: dolfinx.fem.FunctionSpace,
    bc: dolfinx.fem.DirichletBC,
    petsc_options: dict | None = None,
    quadrature_degree: int | None = None,
) -> dolfinx.fem.Function:
    """
    Solves the linear Laplace equation for mesh warping.

    Parameters
    ----------
    domain : dolfinx.mesh.Mesh
        The computational domain (template mesh).
    V : dolfinx.fem.FunctionSpace
        The vector function space defined on the domain.
    bc : dolfinx.fem.DirichletBC
        The Dirichlet boundary condition prescribing the displacement.
    petsc_options : dict, optional
        PETSc options for the linear solver (KSP). By default a direct solve (see
        :func:`solver_options`). Global PETSc options with the prefix ``warp_laplace_`` are
        read as well.
    quadrature_degree : int, optional
        Quadrature degree of the forms; by default :func:`default_quadrature_degree`.

    Returns
    -------
    dolfinx.fem.Function
        The computed displacement field.

    Raises
    ------
    ConvergenceError
        If the linear solver does not converge.
    """
    logger.info("Setting up Linear Laplace PDE...")
    u = ufl.TrialFunction(V)
    v = ufl.TestFunction(V)
    dx = _dx(domain, quadrature_degree)
    a = ufl.inner(ufl.grad(u), ufl.grad(v)) * dx
    L = (
        ufl.inner(dolfinx.fem.Constant(domain, dolfinx.default_scalar_type((0.0, 0.0, 0.0))), v)
        * dx
    )

    logger.info("Solving linear Laplace warping...")
    prefix = "warp_laplace_"
    options, before = solver_options(prefix, petsc_options), _global_options(prefix)
    problem = dolfinx.fem.petsc.LinearProblem(
        a, L, bcs=[bc], petsc_options=options, petsc_options_prefix=prefix
    )
    _restore_options(prefix, options, before)
    u_solution = problem.solve()
    check_convergence(problem.solver)
    assert isinstance(u_solution, dolfinx.fem.Function)  # a single form gives a single function

    return u_solution


def solve_hyperelastic(
    domain,
    V,
    bc,
    E=1.0e4,
    nu=0.45,
    petsc_options: dict | None = None,
    quadrature_degree: int | None = None,
):
    """
    Solves a non-linear Neo-Hookean hyperelastic model to prevent element inversion.

    Parameters
    ----------
    domain : dolfinx.mesh.Mesh
        The computational domain (template mesh).
    V : dolfinx.fem.FunctionSpace
        The vector function space defined on the domain.
    bc : dolfinx.fem.DirichletBC
        The Dirichlet boundary condition prescribing the displacement.
    E : float, optional
        Young's modulus of the hyperelastic material, by default 1.0e4.
    nu : float, optional
        Poisson's ratio of the hyperelastic material, by default 0.45.
    petsc_options : dict, optional
        PETSc options for the nonlinear solver (SNES) and its linear solver, e.g.
        ``{"snes_linesearch_type": "basic"}`` or ``{"ksp_type": "cg", "pc_type": "gamg"}``.
        By default Newton with a backtracking line search and a direct solve of each step
        (see :func:`solver_options`). Global PETSc options with the prefix
        ``warp_hyperelastic_`` are read as well.
    quadrature_degree : int, optional
        Quadrature degree of the forms; by default :func:`default_quadrature_degree`.

    Returns
    -------
    dolfinx.fem.Function
        The computed displacement field.

    Raises
    ------
    ConvergenceError
        If the nonlinear solver does not converge.
    """
    logger.info("Setting up Non-Linear Hyperelastic PDE...")
    u = dolfinx.fem.Function(V)
    v = ufl.TestFunction(V)
    d = len(u)
    I = ufl.variable(ufl.Identity(d))
    F = ufl.variable(I + ufl.grad(u))
    C = ufl.variable(F.T * F)
    J = ufl.variable(ufl.det(F))

    # Material Parameters (Stiff rubber to resist volume loss)
    mu = dolfinx.fem.Constant(domain, dolfinx.default_scalar_type(E / (2.0 * (1.0 + nu))))
    lmbda = dolfinx.fem.Constant(
        domain, dolfinx.default_scalar_type(E * nu / ((1.0 + nu) * (1.0 - 2.0 * nu)))
    )

    # Neo-Hookean Strain Energy
    Ic = ufl.variable(ufl.tr(C))
    psi = (mu / 2) * (Ic - d) - mu * ufl.ln(J) + (lmbda / 2) * (ufl.ln(J)) ** 2
    Pi = psi * _dx(domain, quadrature_degree)

    # Define the Non-Linear Residual
    residual = ufl.derivative(Pi, u, v)

    # Passing a dict (even an empty one) makes dolfinx call setFromOptions,
    # so global options with the prefix are read too
    prefix = "warp_hyperelastic_"
    options, before = solver_options(prefix, petsc_options), _global_options(prefix)
    problem = dolfinx.fem.petsc.NonlinearProblem(
        residual, u, bcs=[bc], petsc_options_prefix=prefix, petsc_options=options
    )
    _restore_options(prefix, options, before)

    logger.info("Solving non-linear hyperelastic warping...")
    u_solution = problem.solve()
    check_convergence(problem.solver)
    return u_solution
