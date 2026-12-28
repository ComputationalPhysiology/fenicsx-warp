# Warping hearts

## Atlas shapes from the mean

The points of ukb-atlas correspond between shapes, so the mean mesh can be warped onto any mode.
Mesh the mean once, then warp for each shape:

```python
from pathlib import Path

from mpi4py import MPI

import dolfinx
import ukb.atlas
import ukb.mesh
import ukb.surface
import warp

folder = Path("mean")
ukb.surface.main(folder=folder, mode=-1, case="ED")
ukb.mesh.main(folder=folder, case="ED", char_length_max=5.0, char_length_min=5.0)

atlas = ukb.atlas.download_atlas(Path.home() / ".ukb")
mean = ukb.atlas.generate_points(filename=atlas, mode=-1).ED

data = dolfinx.io.gmsh.read_from_msh(folder / "ED.msh", MPI.COMM_WORLD, 0, gdim=3)
mesh = data.mesh
template = mesh.geometry.x.copy()
for mode in range(3):
    mesh.geometry.x[:] = template
    target = ukb.atlas.generate_points(filename=atlas, mode=mode, std=2.0).ED
    warp.warp_mesh(mesh, mean, target)
    with dolfinx.io.XDMFFile(mesh.comm, f"mode{mode}.xdmf", "w") as file:
        file.write_mesh(mesh)
        file.write_meshtags(data.facet_tags, mesh.geometry)
```

Use the same case (ED or ES) for the mesh and both sets of points. With a mesh that was scaled, for
example to metres, scale the points alike.

## A template with a flat base

Pass a point on the base plane and its normal. The base then moves along the normal as one, and
stays flat:

```python
import ukb.clip

clip_origin = ukb.clip.default_origin()
clip_normal = ukb.clip.default_normal()
warp.warp_mesh(mesh, mean, target, clip_origin=clip_origin, clip_normal=clip_normal)
```

This is right for the clipped *tetrahedral* mesh of `ukb-atlas clip` with its default plane. Use the
full point clouds, not clipped ones. Run it on one process, and read the two entries on the flat
base in [gotchas.md](gotchas.md).

## Solver options

Both solvers use a direct solve (MUMPS when PETSc has it), which is robust up to roughly a million
cells. For larger meshes use `petsc_options={"ksp_type": "cg", "pc_type": "gamg"}`. If Newton's method
fails, try `petsc_options={"snes_linesearch_type": "basic"}`, or warp in two steps through a shape
halfway. `quadrature_degree` rarely needs changing.
