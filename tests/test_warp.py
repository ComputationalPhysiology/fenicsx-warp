from mpi4py import MPI

import numpy as np
import pytest
from dolfinx.mesh import create_unit_cube

from warp import ConvergenceError, warp_mesh


def _global_max(domain):
    """The largest coordinates over all ranks (a rank's part of the mesh may miss the corner)."""
    return np.max(domain.comm.allgather(domain.geometry.x.max(axis=0)), axis=0)


@pytest.fixture
def sample_data():
    """
    Creates a simple unit cube mesh and displacement points to use across tests.
    """
    # Create a 3D unit cube mesh mapped across multiple elements
    domain = create_unit_cube(MPI.COMM_WORLD, 2, 2, 2)

    # We define the 8 corners of the cube as the mean points.
    points_mean = np.array(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )

    # We define a target set of points as a simple rigid translation (+0.1 on all axes).
    # Since it's a rigid shift, it's very easy to predict and check the final geometry.
    points_target = points_mean + 0.1

    return domain, points_mean, points_target


@pytest.mark.parametrize("interp_method", ["kdtree", "rbf"])
@pytest.mark.parametrize("solver_method", ["laplace", "hyperelastic"])
def test_warp_mesh(sample_data, interp_method, solver_method):
    domain, points_mean, points_target = sample_data

    # Copy the original coordinates to verify that the mesh is actually displaced.
    orig_coords = domain.geometry.x.copy()

    # Execute the modular warp pipeline
    warp_mesh(
        domain=domain,
        points_reference=points_mean,
        points_target=points_target,
        interpolation_method=interp_method,
        solver_method=solver_method,
    )

    # Assertion 2: Verify the coordinates have been updated
    assert not np.allclose(orig_coords, domain.geometry.x)

    # Assertion 3: Because our target points strictly shifted everything by +0.1,
    # we expect the mean displacement of the entire mesh to be very close to [0.1, 0.1, 0.1].
    # (The PDE propagates the boundary exactly inwards)
    mean_shift = np.mean(domain.geometry.x - orig_coords, axis=0)
    assert np.allclose(mean_shift[:3], [0.1, 0.1, 0.1], atol=1e-2)


def test_invalid_interp_method(sample_data):
    domain, points_mean, points_target = sample_data
    with pytest.raises(ValueError, match="Invalid interpolation method"):
        warp_mesh(
            domain,
            points_reference=points_mean,
            points_target=points_target,
            interpolation_method="invalid_name",
        )


def test_invalid_solver_method(sample_data):
    domain, points_mean, points_target = sample_data
    with pytest.raises(ValueError, match="Invalid solver method"):
        warp_mesh(
            domain,
            points_reference=points_mean,
            points_target=points_target,
            solver_method="invalid_name",
        )


@pytest.fixture
def stretch_data():
    """A 4x4x4 unit cube warped onto a 30 % stretch: needs several Newton (or Krylov) iterations."""
    domain = create_unit_cube(MPI.COMM_WORLD, 4, 4, 4)
    points_mean = (
        np.array(np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0])).reshape(3, -1).T
    )
    return domain, points_mean, 1.3 * points_mean


@pytest.fixture
def bend_data():
    """A 4x4x4 unit cube warped onto a non-uniform deformation: Newton needs several iterations
    even with a direct solve (a uniform stretch takes one)."""
    domain = create_unit_cube(MPI.COMM_WORLD, 4, 4, 4)
    grid = [0.0, 0.5, 1.0]
    points_mean = np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    return domain, points_mean, points_mean + 0.2 * np.sin(np.pi * points_mean[:, [1, 2, 0]])


def test_hyperelastic_stretch_converges_by_default(stretch_data):
    domain, points_mean, points_target = stretch_data
    warp_mesh(domain, points_mean, points_target, solver_method="hyperelastic")
    assert np.allclose(_global_max(domain), [1.3, 1.3, 1.3], atol=1e-2)


@pytest.mark.parametrize(
    "solver_method, petsc_options",
    [
        ("hyperelastic", {"snes_max_it": 1}),
        ("laplace", {"ksp_type": "cg", "pc_type": "none", "ksp_max_it": 1}),
    ],
)
def test_petsc_options_reach_the_solver(bend_data, solver_method, petsc_options):
    """Options that stop the solver early make it fail: the failure is reported and the mesh is
    left unchanged."""
    domain, points_mean, points_target = bend_data
    orig_coords = domain.geometry.x.copy()
    with pytest.raises(ConvergenceError, match="DIVERGED"):
        warp_mesh(
            domain,
            points_mean,
            points_target,
            solver_method=solver_method,
            petsc_options=petsc_options,
        )
    assert np.array_equal(domain.geometry.x, orig_coords)


def test_hyperelastic_reads_global_options_with_its_prefix(bend_data):
    from petsc4py import PETSc

    domain, points_mean, points_target = bend_data
    opts = PETSc.Options()
    opts["warp_hyperelastic_snes_max_it"] = 1
    try:
        with pytest.raises(ConvergenceError, match="DIVERGED_MAX_IT"):
            warp_mesh(domain, points_mean, points_target, solver_method="hyperelastic")
    finally:
        opts.delValue("warp_hyperelastic_snes_max_it")


@pytest.fixture
def hex_stretch_data():
    """The stretch of `stretch_data` on a 3x3x3 unit cube of hexahedra."""
    from dolfinx.mesh import CellType

    domain = create_unit_cube(MPI.COMM_WORLD, 3, 3, 3, CellType.hexahedron)
    points_mean = (
        np.array(np.meshgrid([0.0, 0.5, 1.0], [0.0, 0.5, 1.0], [0.0, 0.5, 1.0])).reshape(3, -1).T
    )
    return domain, points_mean, 1.3 * points_mean


def test_default_quadrature_degree_estimates_on_simplices_and_is_4_on_hexahedra():
    from dolfinx.mesh import CellType

    from warp.models import default_quadrature_degree

    tet = create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, CellType.tetrahedron)
    hexa = create_unit_cube(MPI.COMM_WORLD, 1, 1, 1, CellType.hexahedron)
    assert default_quadrature_degree(tet) is None
    assert default_quadrature_degree(hexa) == 4


@pytest.mark.parametrize("solver_method", ["laplace", "hyperelastic"])
def test_warp_hexahedral_mesh(hex_stretch_data, solver_method):
    """Warping works on hexahedra."""
    domain, points_mean, points_target = hex_stretch_data
    warp_mesh(domain, points_mean, points_target, solver_method=solver_method)
    assert np.allclose(_global_max(domain), [1.3, 1.3, 1.3], atol=1e-2)


@pytest.mark.parametrize("solver_method", ["laplace", "hyperelastic"])
def test_quadrature_degree_reaches_the_form(solver_method):
    """One point per hexahedron under-integrates the forms, so the warped mesh differs from the one
    at the default degree."""
    from dolfinx.mesh import CellType

    grid = [0.0, 0.5, 1.0]
    points_mean = np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    points_target = points_mean + 0.1 * np.sin(np.pi * points_mean[:, [1, 2, 0]])
    coords = []
    for degree in (1, None):
        domain = create_unit_cube(MPI.COMM_WORLD, 3, 3, 3, CellType.hexahedron)
        warp_mesh(
            domain,
            points_mean,
            points_target,
            solver_method=solver_method,
            quadrature_degree=degree,
        )
        coords.append(domain.geometry.x.copy())
    assert not np.allclose(coords[0], coords[1])


def test_default_quadrature_degree_on_hexahedra_is_4():
    """On hexahedra UFL estimates degree 14 (residual) to 20 (Jacobian) for the hyperelastic forms:
    1331 points per cell, minutes of assembly on a heart mesh. The default is degree 4 instead."""
    from dolfinx.mesh import CellType

    grid = [0.0, 0.5, 1.0]
    points_mean = np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    points_target = points_mean + 0.1 * np.sin(np.pi * points_mean[:, [1, 2, 0]])
    coords = []
    for degree in (None, 4):
        domain = create_unit_cube(MPI.COMM_WORLD, 3, 3, 3, CellType.hexahedron)
        warp_mesh(domain, points_mean, points_target, quadrature_degree=degree)
        coords.append(domain.geometry.x.copy())
    assert np.allclose(coords[0], coords[1], rtol=0, atol=1e-10)


def _has_mumps():
    from petsc4py import PETSc

    return PETSc.Sys.hasExternalPackage("mumps")


@pytest.mark.parametrize("prefix", ["warp_hyperelastic_", "warp_laplace_"])
def test_default_solver_is_direct(prefix):
    """Both warps solve directly by default (MUMPS when PETSc has it): PETSc's default GMRES with
    ILU fails at random on the hyperelastic warp of hexahedral meshes."""
    from warp.models import solver_options

    expected = {"ksp_type": "preonly", "pc_type": "lu"}
    if _has_mumps():
        expected["pc_factor_mat_solver_type"] = "mumps"
    assert solver_options(prefix, None) == expected
    assert solver_options(prefix, {"snes_max_it": 5}) == {**expected, "snes_max_it": 5}


def test_a_chosen_solver_replaces_the_default():
    from warp.models import solver_options

    options = {"ksp_type": "cg", "pc_type": "gamg"}
    assert solver_options("warp_hyperelastic_", options) == options
    assert solver_options("warp_hyperelastic_", {"pc_type": "ilu"}) == {"pc_type": "ilu"}


def test_a_global_solver_option_replaces_the_default():
    from petsc4py import PETSc

    from warp.models import solver_options

    opts = PETSc.Options()
    opts["warp_hyperelastic_ksp_type"] = "gmres"
    try:
        assert solver_options("warp_hyperelastic_", None) == {}
    finally:
        opts.delValue("warp_hyperelastic_ksp_type")


def test_hexahedral_warp_is_deterministic():
    """The same warp twice gives the same mesh, to rounding in parallel (with GMRES and ILU it
    sometimes did not converge, on a heart mesh)."""
    from dolfinx.mesh import CellType

    grid = [0.0, 0.5, 1.0]
    points_mean = np.array(np.meshgrid(grid, grid, grid)).reshape(3, -1).T
    points_target = points_mean + 0.1 * np.sin(np.pi * points_mean[:, [1, 2, 0]])
    coords = []
    for _ in range(2):
        domain = create_unit_cube(MPI.COMM_WORLD, 4, 4, 4, CellType.hexahedron)
        warp_mesh(domain, points_mean, points_target)
        coords.append(domain.geometry.x.copy())
    assert np.allclose(coords[0], coords[1], rtol=0, atol=1e-10)


@pytest.mark.parametrize("solver_method", ["laplace", "hyperelastic"])
def test_warp_leaves_no_options_behind(stretch_data, solver_method):
    """The options a warp passes to its solver are removed from PETSc's global options afterwards
    (dolfinx leaves them there), so the next warp does not read them as the user's; options the
    user set globally stay."""
    from petsc4py import PETSc

    opts = PETSc.Options()
    prefix = f"warp_{solver_method}_"
    opts[prefix + "ksp_rtol"] = 1e-10
    domain, points_mean, points_target = stretch_data
    try:
        warp_mesh(
            domain,
            points_mean,
            points_target,
            solver_method=solver_method,
            petsc_options={"ksp_type": "gmres", "pc_type": "jacobi", "ksp_rtol": 1e-12},
        )
        left = {k for k in opts.getAll() if k.startswith(prefix)}
        assert left == {prefix + "ksp_rtol"} and opts.getReal(prefix + "ksp_rtol") == 1e-10
    finally:
        opts.delValue(prefix + "ksp_rtol")
