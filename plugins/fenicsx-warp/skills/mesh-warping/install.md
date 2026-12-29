# Installing fenicsx-warp

It needs DOLFINx 0.10 or newer with PETSc, which pip cannot install: start from a conda environment
or a DOLFINx image. fenicsx-warp itself is on PyPI only. Ask before installing anything.

```bash
conda install -c conda-forge fenics-dolfinx python-gmsh
python3 -m pip install "fenicsx-warp>=0.3.1"
```

The atlas example also needs `ukb-atlas`.

## The name `warp`

NVIDIA Warp (`warp-lang` on PyPI) is imported as `warp` too, and the two cannot share an environment.
If `warp.warp_mesh` does not exist, the other package is installed: use a separate environment.
