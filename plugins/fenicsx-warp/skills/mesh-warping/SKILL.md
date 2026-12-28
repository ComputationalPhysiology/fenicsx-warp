---
name: mesh-warping
description: Warp (morph) a dolfinx template volume mesh onto other shapes with fenicsx-warp, by interpolating the displacement between corresponding points on the boundary and solving a hyperelastic or Laplace problem inside. Use when the user wants many heart shapes with the same mesh topology, meshes for extreme PCA modes where direct meshing fails, or to deform an existing dolfinx mesh to target points, for example of the UK Biobank atlas.
---

# Template warping with fenicsx-warp

fenicsx-warp moves a good template mesh onto another shape. From N points on the template and the
same N points on the target it interpolates the displacement of the boundary, then solves for the
inside. Every warped mesh has the cells, tags and numbering of the template, so fields can be
compared cell by cell. The package is imported as `warp` and changes the mesh in place.

Work through the five steps in order. Ask one question at a time.

Reference files (read when a step needs them):
- [install.md](install.md): pip, DOLFINx, and the name clash with NVIDIA Warp
- [warping.md](warping.md): the arguments, clipped templates, several shapes, solver options
- [gotchas.md](gotchas.md): what fails or silently gives a wrong mesh

## Step 1: Check the environment

```bash
python3 -c "import dolfinx, warp, importlib.metadata as m; print(dolfinx.__version__, m.version('fenicsx-warp'), warp.warp_mesh)"
```

This skill describes fenicsx-warp 0.3.1 and needs that version or newer: before it, the hyperelastic
solver used an iterative linear solver by default, which fails at random on hexahedral meshes. If the
version is older, offer to upgrade, or pass `petsc_options={"ksp_type": "preonly", "pc_type": "lu"}`.
If the import fails, or `warp` has no `warp_mesh`, go to [install.md](install.md). Ask before you
install anything.

## Step 2: Interview the user

Skip a topic when the answer is clear or would not change what you do.

1. **The template**: which mesh, its unit, and whether it is linear (it has to be).
2. **The points.** Point `i` of the reference must be the same anatomical point as point `i` of the
   target, and the reference must lie on the template's surface, in its unit. For a clipped template,
   the points beyond the clip plane are the exception: they have no surface near them, but keep them.
   Without that correspondence this package cannot help: mesh each shape by itself instead.
3. **The shapes**: how many, and how far from the template.
4. **A flat base** that must stay flat?

If one mesh of one ordinary shape is all they need, meshing it directly is simpler: see
**cardiac-geometries** or **ukb-atlas-meshing**.

## Step 3: Propose alternatives

Recommend one of each and wait for a yes:

- **Solver.** `solver_method="hyperelastic"` (default) penalises inverted cells: use it for large
  deformations. `solver_method="laplace"` is linear and suits small deformations, but can invert
  cells.
- **Interpolation.** `interpolation_method="rbf"` (default) is smooth, and costs memory that grows
  with the square of the number of points. `interpolation_method="kdtree"` copies the nearest
  point's displacement, which is cheap but gives a stepped surface.

## Step 4: Warp

A self-contained check that the package works, on a cube:

```python
from mpi4py import MPI

import dolfinx
import numpy as np
import warp

mesh = dolfinx.mesh.create_unit_cube(MPI.COMM_WORLD, 4, 4, 4)
grid = np.array([[x, y, z] for x in (0, 0.5, 1) for y in (0, 0.5, 1) for z in (0, 0.5, 1)])
stretched = grid * [1.2, 0.9, 1.1]

template = mesh.geometry.x.copy()  # to go back: mesh.geometry.x[:] = template
warp.warp_mesh(mesh, grid, stretched, solver_method="hyperelastic")
print(mesh.geometry.x.max(axis=0))  # [1.2 0.9 1.1]
```

For hearts of the UK Biobank atlas, follow the example in [warping.md](warping.md).

## Step 5: Check, then hand over

1. No cell is inverted: in each cell the Jacobian determinant has the same sign as in that cell of
   the template (on hexahedra, check several points per cell), and the volume is plausible for the
   target. Do not ask for one sign everywhere: a valid mesh can mix orientations, for example after
   refinement.
2. The surface fits: the distance from the target points to the warped surface is small compared
   with the element size. For a clipped template, leave out the points whose reference lies on or
   beyond the clip plane.
3. A base that should be flat is flat.
4. Fibers, coordinates and regions are computed again on the warped mesh. The tags stay valid.

Hand over the meshes with the template, the shapes, the solver and the interpolation.

## Related skills

These packages are made to work together, and each has a skill of its own. Hand over to it when the
task moves there.

| Skill | Repository | Use it when |
|---|---|---|
| **cardiac-geometries-core-meshing** | `ComputationalPhysiology/cardiac-geometries-core` | an idealised shape is wanted as a gmsh `.msh` file, for a solver other than dolfinx; or what an ellipsoid or cylinder parameter means |
| **cardiac-geometries** | `ComputationalPhysiology/cardiac-geometriesx` | the task needs a dolfinx mesh with markers, fibers, regions or coordinates in one file; the place to start when several packages are involved |
| **ldrb-fibers** | `finsberg/fenicsx-ldrb` | fibers are needed on a dolfinx mesh that already exists, or with control over the method and all angles |
| **ukb-atlas-meshing** | `ComputationalPhysiology/ukb-atlas` | an anatomical heart from the UK Biobank atlas is wanted as surfaces, a `.msh` file or corresponding points, without dolfinx |
| **ventricular-coordinates** | `ComputationalPhysiology/cardiac-coordinates` | apicobasal, transmural or rotational coordinates, or AHA and RV regions, are needed on a BiV or LV mesh |

If a skill is not installed, offer the user its install command,
`npx skills add REPOSITORY --skill SKILL`, or read it at
`https://raw.githubusercontent.com/REPOSITORY/main/plugins/PACKAGE/skills/SKILL/SKILL.md`, where
`PACKAGE` is the last part of `REPOSITORY`.

## Ground rules

- Warp from the template each time, not from the previous shape.
- Catch `warp.ConvergenceError`: the mesh is then unchanged, so skip or split that shape and report
  it.
- Take arguments from the installed signature (`python3 -c "import warp; help(warp.warp_mesh)"`).
