# Gotchas

Checked with fenicsx-warp 0.3.1 and DOLFINx 0.12.

## The mesh is changed in place

`warp.warp_mesh` returns `None` and moves the mesh you pass. Keep `mesh.geometry.x.copy()` and restore
it before the next shape. A `Geometry` of cardiac-geometriesx that holds the mesh changes with it, but
its fibers and coordinates do not: compute them again.

## Quadratic meshes fail

A template of order 2 raises "operands could not be broadcast together". Use a linear template.

## The flat base is not flat with MPI

With `clip_origin` and `clip_normal`, each process averages the displacement of its own part of the
base. On 3 processes the base of the mean BiV, warped by mode 0 at 2 standard deviations, was 0.4 mm
out of plane; on one process it was flat. Warp clipped templates on one process.

## The flat base is ignored without a warning

Only points within 0.01 length units of the plane are held flat. If the plane misses the base,
nothing happens. Check with the distance of the base facets to the plane. Two common causes:

- the clipped *hexahedral* BiV of ukb-atlas has its base 10 mm below the clip plane, toward the
  apex: subtract 10 times the unit normal from the default origin;
- the mesh and the plane have different units. In metres, 0.01 is 10 mm, so far too many points are
  held.

## Point sets of different length

"operands could not be broadcast together with shapes (N, 3) (M, 3)" before any solve means that the
two point sets do not correspond. Matching the lengths is not enough: the order must match too.
