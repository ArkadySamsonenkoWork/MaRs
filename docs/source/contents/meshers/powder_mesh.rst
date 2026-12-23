Powder Mesh: DelaunayMesh
=========================

The :class:`mars.mesher.delaunay_mesh.DelaunayMesh` class implements a spherical
Delaunay triangulation for disordered (powder) samples. Molecular orientations
are sampled on the upper hemisphere or a restricted azimuthal sector using
golden-angle sampling and spherical Lloyd relaxation. The use of a reduced
integration domain requires the corresponding physical symmetry.

Key Features
------------

- Supports the full azimuthal range or restricted ranges via ``phi_limits``.
- Optional interpolation from a coarse initial grid to a finer evaluation grid.
- Provides rotation matrices for all independently sampled orientations.
- Provides spherical triangle areas for integration weighting.
- Reuses start-meridian values at the end meridian for reduced azimuthal
  sectors. Explicit boundary conditions are not yet implemented.

Usage
-----

Typical initialization:

.. code-block:: python

   import numpy as np
   import torch
   from mars import mesher

   device = torch.device("cpu")
   mesh = mesher.DelaunayMesh(
       initial_grid_frequency=30,
       interpolate=True,
       interpolation_grid_frequency=60,
       phi_limits=(0, 2 * np.pi),
       device=device,
       dtype=torch.float64,
   )

The mesh is used internally by :class:`mars.spin_model.SolidSample` to average
the spectrum over orientations.

Mesh construction
-----------------

.. toctree::
   :maxdepth: 2

   powder_mesh_geometry
