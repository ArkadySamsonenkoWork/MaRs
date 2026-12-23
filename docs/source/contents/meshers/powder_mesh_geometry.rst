.. _powder_mesh_geometry:

Powder Mesh Geometry
====================

The powder mesh describes the orientation of a molecule relative to the
static magnetic field :math:`\mathbf{B}_0`. For the construction of the mesh,
each pair of orientation angles is represented geometrically by the unit vector

.. math::

   \mathbf{n}(\phi,\theta)=
   \begin{pmatrix}
   \sin\theta\cos\phi\\
   \sin\theta\sin\phi\\
   \cos\theta
   \end{pmatrix},

where :math:`\phi` is the azimuthal angle, measured in the equatorial
plane from the positive :math:`x` axis, and :math:`\theta` is the polar
angle, measured from the positive :math:`z` axis.
For conventional powder EPR with transverse microwave excitation, the
remaining rotation about :math:`\mathbf{B}_0` changes the orientation of
the molecule relative to the oscillating magnetic field :math:`\mathbf{B}_1`.
Averaging over this rotation is performed analytically during the calculation
of transition intensities.
See `Transition Intensity Calculation <https://mars-docks-for-users.readthedocs.io/en/latest/contents/intensity_calculators/index.html>`_.

The integration domain is the upper hemisphere, or a smaller azimuthal
sector when the physical symmetry permits it:

.. math::

   D=\{(\phi,\theta):\phi_{\min}\leq\phi\leq\phi_{\max},
   \quad 0\leq\theta\leq\pi/2\},\qquad
   \Delta\phi=\phi_{\max}-\phi_{\min},\quad 0<\Delta\phi\leq2\pi.

Use of the upper hemisphere for the full powder average assumes equivalence
of antipodal orientations for the quantities being averaged.

Mesh construction
-----------------

The orientation grid consists of points on the unit sphere. Connecting
neighboring points by great-circle arcs divides the integration domain
into spherical triangles. Resonance fields, transition intensities and
linewidths are evaluated at the grid orientations (or interpolated onto
a finer grid). The spherical triangles and their solid angles are then
used for spectral integration.

The mesh is constructed in four stages:

#. Generate interior vertices using golden-angle sampling and place the
   vertices on the boundary of the integration domain.
#. Improve the distribution of interior vertices by Lloyd relaxation.
#. Assign symmetry-related boundary vertices to evaluated orientations.
#. Construct the spherical Delaunay triangulation of the resulting vertices.

For an integer grid frequency :math:`F\geq 4`, the number of independently
evaluated orientations :math:`N` and the number of spherical triangles
:math:`T` are

.. math::

   N=\frac{F(F-1)}{2}+2,\qquad T=(F-1)^2.

The distinction between evaluated orientations and geometric vertices is
important for reduced sectors. Let :math:`M` denote the total number of
vertices used to form triangles. For full azimuth, :math:`M=N`. In a reduced
sector, additional vertices on the end meridian complete the triangles at
the boundary. Their values are copied from the start meridian, so
:math:`M>N` without additional physical evaluations. For example, at
:math:`F=20` and :math:`\Delta\phi=\pi`, there are 192 evaluated
orientations, 12 additional boundary vertices and 204 geometric vertices.

1. Golden-angle sampling
------------------------

The interior vertices are generated using a Fibonacci sampling rule [1]_.
On a unit sphere, the solid-angle element is

.. math::

   d\Omega=\sin\theta\,d\theta\,d\phi=|dz|\,d\phi,
   \qquad z=\cos\theta.

Equal intervals in :math:`z` cover equal solid angles for a fixed
azimuthal span. The interior vertices are placed at equally spaced values
of :math:`z`. At each step, the azimuth advances by the golden angle

.. math::

   \gamma=\pi(3-\sqrt{5})\approx137.508^\circ.

The golden angle is the smaller of the two angles obtained by dividing a
full turn in the golden ratio. It is measured about the polar axis.

To illustrate the sampling rule, start at :math:`0^\circ` and add
:math:`\gamma` at each step, reducing the result modulo :math:`360^\circ`.
The first five azimuths are approximately :math:`0^\circ, 137.51^\circ,
275.02^\circ, 52.52^\circ, 190.03^\circ`. Each new vertex also has a
new value of :math:`z`.

The choice of :math:`\gamma` controls the distribution of azimuths. An
increment of :math:`90^\circ`, for example, repeats the same four azimuths
every four steps. The golden angle is an irrational fraction of a full
turn and avoids short repetitions. Its successive azimuths also avoid
strong near-alignment associated with simple rational fractions of a
turn. This provides a practical way to distribute a prescribed number
of vertices over the sphere without selecting a set of rings or their
individual populations. Uniform steps in :math:`z` control the sampling
with respect to solid angle; the golden angle controls the azimuthal
distribution. Lloyd relaxation subsequently improves the local vertex
spacing.

.. figure:: ../../_static/powder_mesh_geometry/mesh_golden_angle.png
   :alt: Five successive azimuths separated by the golden angle, and the initial interior vertices of a full-azimuth mesh.
   :width: 100%
   :align: center

   Left: successive azimuths in a sequence starting at zero; numbers
   indicate the order of generation. Right: interior vertices of the
   initial mesh at :math:`F=10`, projected onto the equatorial plane.
   The first five vertices are numbered; the polar coordinate changes
   at each step. The actual sequence starts at :math:`\gamma/2`.

The mesh reserves one vertex at the north pole, :math:`F+1` equatorial
vertices and :math:`s` additional independently evaluated vertices on the
start meridian (:math:`\phi=\phi_{\min}`). Here :math:`s` is the number
of vertices strictly between the north pole and the equatorial endpoint
of that meridian. For full azimuth, :math:`s=0`. For a reduced sector,

.. math::

   s=\min\left(\max\left(1,\operatorname{round}
   \left(\frac{\pi/2}{\sqrt{\Delta\phi/N}}\right)-1\right),
   N-(F+1)-2\right).

The number of movable interior vertices is :math:`n=N-(F+1)-s-1`.
Their initial coordinates are

.. math::

   z_{\min}&=\frac12\sqrt{\frac{\Delta\phi}{N}},\\
   z_i&=z_{\min}+(1-z_{\min})\frac{i+1/2}{n},\\
   \theta_i&=\arccos z_i,\\
   \phi_i&=\phi_{\min}+\frac{\Delta\phi}{2\pi}
   \left[(i+1/2)\gamma\bmod 2\pi\right],
   \qquad i=0,\ldots,n-1.

The interior vertices occupy the interval :math:`z\in[z_{\min},1]`.
Dividing this interval into :math:`n` equal parts gives the constant
step

.. math::

   \Delta z=\frac{1-z_{\min}}{n},\qquad
   z_i=z_{\min}+(i+1/2)\Delta z.

The first vertex is at :math:`z_{\min}+\Delta z/2`. The last is at
:math:`1-\Delta z/2`. The positive lower bound :math:`z_{\min}` reserves
space near the equator for the fixed equatorial vertices. The step
:math:`\Delta z` is dimensionless; the corresponding polar-angle step
is not constant because :math:`\theta_i=\arccos z_i`.

For example, the full-azimuth mesh at :math:`F=10` in the figure has
:math:`N=47`, of which :math:`n=35` are interior vertices.
Here :math:`z_{\min}\approx0.18281` and :math:`\Delta z\approx0.02335`.

In the actual mesh, the first interior azimuth is offset by half an
increment. For a reduced sector, the azimuthal step is

.. math::

   \Delta\phi_{\mathrm{step}}=\gamma\frac{\Delta\phi}{2\pi}.

The azimuth wraps within the selected interval. For example, for
:math:`\Delta\phi=\pi`, the step is approximately :math:`68.754^\circ`.

Fixed boundary vertices
~~~~~~~~~~~~~~~~~~~~~~~

The mesh must cover the entire integration domain, including its boundary.
Interior sampling alone does not ensure that the spherical triangles reach
the equator or, for a reduced sector, the two meridians. Boundary vertices
are therefore placed explicitly:

* The north pole provides an evaluated orientation at :math:`\theta=0`.
  In a reduced sector, it is also the common endpoint of the two meridians.
* Equatorial vertices define the equatorial boundary. Connecting them by
  great-circle arcs gives edges along the equator.
* In a reduced sector, meridian vertices define the lateral boundaries.
  Matching polar angles on the two meridians allow their function values
  to be identified through the symmetry mapping described in Section 3.

These vertices remain fixed during Lloyd relaxation to preserve the
prescribed boundary sampling. Only the interior vertices are moved.

The north pole is placed at :math:`\theta=0`. The equatorial vertices
are spaced uniformly in azimuth:

.. math::

   \theta_j=\pi/2,\qquad
   \phi_j=\phi_{\min}+\frac{j\Delta\phi}{F+1},
   \qquad j=0,\ldots,F.

In a reduced sector, the start-meridian vertices have polar angles
:math:`\theta_k=k\pi/[2(s+1)]`, for :math:`k=1,\ldots,s`.
The end meridian contains vertices at the same polar angles and an
additional equatorial endpoint. Both meridians share the north pole.
The total geometric vertex count is therefore :math:`M=N+s+1`.
The additional end-meridian vertices complete the geometry without
increasing the number of independently evaluated orientations.

2. Spherical Lloyd relaxation
-----------------------------

The initial sampling produces variations in the distances between neighboring
vertices. Lloyd relaxation improves the distribution by moving each interior
vertex towards the centroid of its spherical Voronoi cell [2]_. A Voronoi
cell consists of the surface points for which its generating vertex is a
nearest vertex.

The objective is to reduce the mean squared chord distance from a point
on the integration domain to the nearest mesh vertex. For uniform surface
density, this is equivalent to minimizing the integral

.. math::

   \mathcal{E}=\sum_{i=1}^{M}\int_{V_i\cap D}
   \|\mathbf{n}-\mathbf{n}_i\|^2\,d\Omega,

where :math:`V_i` is the Voronoi cell of vertex :math:`\mathbf{n}_i`.
For a fixed cell, the optimal unconstrained vertex direction on the unit
sphere is the normalized vector integral of the cell:

.. math::

   \mathbf{c}_i=\int_{V_i\cap D}\mathbf{n}\,d\Omega,\qquad
   \mathbf{n}_i^{\mathrm{new}}=\frac{\mathbf{c}_i}{\|\mathbf{c}_i\|}.

For a spherical polygon with consistently oriented unit vertices
:math:`\mathbf{v}_j`, this integral can be obtained from its great-circle
edges:

.. math::

   \mathbf{c}=\frac12\sum_j\alpha_j
   \frac{\mathbf{v}_j\times\mathbf{v}_{j+1}}
   {\|\mathbf{v}_j\times\mathbf{v}_{j+1}\|},\qquad
   \alpha_j=\operatorname{atan2}(\|\mathbf{v}_j\times\mathbf{v}_{j+1}\|,
   \mathbf{v}_j\cdot\mathbf{v}_{j+1}).

Three iterations are performed. In each iteration:

#. Reflect the vertices above the equator into the lower hemisphere and
   construct the spherical Voronoi cells. The reflected vertices restrict
   the cells to the upper hemisphere and are used only for this calculation.
#. Restrict the cells to the selected azimuthal sector by clipping them at
   the meridians. No azimuthal clipping is needed for full azimuth.
#. Calculate the centroid direction of each interior cell and move its
   vertex towards that direction, keeping it inside the integration domain.

The boundary vertices are not displaced. The procedure applies to full
and reduced azimuthal ranges and does not change the number of vertices.

Mesh geometry before and after relaxation
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The figures show the mesh at :math:`F=20` (192 evaluated orientations and
361 triangles), before and after three Lloyd iterations. The triangles are
shown in a Lambert azimuthal equal-area projection. The color indicates
the ratio of the spherical triangle area to the mean area,
:math:`A_t/\overline{A}`. Dark points are fixed boundary vertices; light
points are interior vertices. The same color scale is used in each pair.

.. figure:: ../../_static/powder_mesh_geometry/mesh_relaxation_360.png
   :alt: Full azimuth mesh before and after three Lloyd iterations.
   :width: 100%
   :align: center

   Full azimuth (:math:`\Delta\phi=2\pi`).

.. figure:: ../../_static/powder_mesh_geometry/mesh_relaxation_180.png
   :alt: Half-azimuth mesh before and after three Lloyd iterations.
   :width: 100%
   :align: center

   Half azimuth (:math:`\Delta\phi=\pi`).

3. Azimuthal symmetry
---------------------

For full azimuth, :math:`\phi` and :math:`\phi+2\pi` represent the same
orientation, so the mesh has no separate azimuthal boundary vertices.

For a reduced sector, the physical quantities at each end-meridian vertex
are taken from the start-meridian vertex with the same polar angle:

.. math::

   f(\phi_{\min},\theta)=f(\phi_{\max},\theta).

For example, the sector :math:`[0,\pi]` uses
:math:`f(0,\theta)=f(\pi,\theta)`. An integer index array (the gather map)
identifies the evaluated orientation associated with each geometric vertex.

.. admonition:: Notice
   :class: note

   Reduction of the azimuthal range requires a corresponding physical
   symmetry. The current version supports only the boundary mapping
   :math:`f(\phi_{\min},\theta)=f(\phi_{\max},\theta)`.

4. Spherical Delaunay triangulation
-----------------------------------

At this stage the vertex positions are already fixed. The remaining task is
to decide which triples of vertices form spherical triangles.

For the full azimuthal range and for sectors with span at most :math:`\pi`,
this is done through a three-dimensional convex hull. The spherical vertices
are converted to Cartesian coordinates and the origin :math:`(0,0,0)` is
added. The convex hull of this set is then computed.

For example, consider the full-azimuth mesh with :math:`F=4`. It contains
eight vertices: one at the north pole, two interior vertices and five
equatorial vertices.
The convex hull contains 12 triangular faces. Nine faces form the outer surface of the convex hull. Three faces fill the equatorial opening.

.. figure:: ../../_static/powder_mesh_geometry/mesh_convex_hull_f4.png
   :alt: Convex hull for the full-azimuth mesh with F equals 4. The removed faces are highlighted.
   :width: 100%
   :align: center

   Full-azimuth example with :math:`F=4`. Left: outer surface of the convex hull. Right: all three faces of
   the equatorial base, viewed from below. These faces fill the
   equatorial opening. They are not part of the spherical surface, so they
   are deleted.

The retained faces define the triangulation on the spherical surface. Their
vertex indices are kept, and their straight edges are interpreted as great-
circle arcs on the sphere.

.. figure:: ../../_static/powder_mesh_geometry/mesh_spherical_triangulation_f4.png
   :alt: Triangulation kept for the full-azimuth mesh with F equals 4.
   :width: 85%
   :align: center

   Full-azimuth example with :math:`F=4` after removing the three equatorial
   faces. The remaining nine faces form the spherical triangulation used for
   integration.

If interpolation is enabled, two meshes are constructed by the same
procedure: a coarse mesh for evaluating the resonance quantities and a
finer mesh for spectral integration. See :doc:`interpolation`.

Spherical triangle area statistics
----------------------------------

Let us consider a spherical triangle with unit Cartesian vertices
:math:`\mathbf{u},\mathbf{v},\mathbf{w}`. Its area is calculated as

.. math::

   A_t=2\operatorname{atan2}\left(
   |\mathbf{u}\cdot(\mathbf{v}\times\mathbf{w})|,
   1+\mathbf{u}\cdot\mathbf{v}+\mathbf{v}\cdot\mathbf{w}
   +\mathbf{w}\cdot\mathbf{u}\right).

On the unit sphere this area is the solid angle, in steradians (sr).
The total solid angle and mean triangle area satisfy

.. math::

   \sum_{t=1}^{T} A_t=\Delta\phi,\qquad
   \overline{A}=\frac{1}{T}\sum_{t=1}^{T}A_t
   =\frac{\Delta\phi}{(F-1)^2}.

The mean area is fixed by the integration domain and the triangle count,
so relaxation cannot change it apart from rounding error. To quantify area
dispersion, use the population variance, standard deviation and coefficient
of variation (CV):

.. math::

   \sigma_A^2&=\frac{1}{T}\sum_{t=1}^{T}(A_t-\overline{A})^2,\\
   \sigma_A&=\sqrt{\sigma_A^2},\\
   C_A&=100\frac{\sigma_A}{\overline{A}}\ \%.

The variance has units sr², the standard deviation has units sr, and CV is
reported in percent. CV permits comparison of relative area dispersion
between meshes of different resolutions and azimuthal spans.

.. area-table-start

.. list-table:: Spherical triangle area statistics before and after Lloyd relaxation.
   :header-rows: 1
   :widths: auto

   * - F
     - Span (deg)
     - N
     - T
     - Mean (sr)
     - Std. before (sr)
     - Std. after (sr)
     - CV before (%)
     - CV after (%)
   * - 20
     - 90
     - 192
     - 361
     - 0.00435124
     - 0.00117282
     - 0.000756565
     - 26.95
     - 17.39
   * - 20
     - 180
     - 192
     - 361
     - 0.00870247
     - 0.00196248
     - 0.00128824
     - 22.55
     - 14.80
   * - 20
     - 360
     - 192
     - 361
     - 0.0174049
     - 0.0026158
     - 0.00185503
     - 15.03
     - 10.66
   * - 40
     - 90
     - 782
     - 1521
     - 0.00103274
     - 0.000187852
     - 0.000126415
     - 18.19
     - 12.24
   * - 40
     - 180
     - 782
     - 1521
     - 0.00206548
     - 0.000327473
     - 0.000224651
     - 15.85
     - 10.88

.. area-table-end

.. figure:: ../../_static/powder_mesh_geometry/mesh_area_dispersion.png
   :alt: Grouped bars comparing triangle area coefficients of variation before and after relaxation at F=20 and F=40 for 90 and 180 degree spans.
   :width: 100%
   :align: center

   Coefficient of variation before and after three Lloyd iterations for
   :math:`F=20,40` and :math:`\Delta\phi=\pi/2,\pi`.

The standard deviation and the coefficient of variation decrease in the
examples above, indicating
a more uniform distribution of spherical triangle areas. The relaxation
minimizes a geometrical distance objective, not the error of the calculated
EPR spectrum.

.. [1] A. González, Measurement of Areas on a Sphere Using Fibonacci and Latitude–Longitude Lattices, *Mathematical Geosciences* **42**, 49–64 (2010), https://doi.org/10.1007/s11004-009-9257-x.

.. [2] Q. Du, M. D. Gunzburger and L. Ju, Constrained Centroidal Voronoi Tessellations for Surfaces, *SIAM Journal on Scientific Computing* **24**, 1488–1506 (2003), https://doi.org/10.1137/S1064827501391576.
