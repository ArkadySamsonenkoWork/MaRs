from __future__ import annotations

import math
import numbers
import typing as tp

import numpy as np

from ._mesh_geometry import (
    cartesian_to_spherical,
    golden_angle_vertices,
    spherical_to_cartesian,
    triangulate_sector,
)

from ._mesh_relaxation import relax_interior


def _validate_mesh_parameters(
        frequency: tp.Union[int, np.integer],
        phi_limits: tp.Union[tp.Sequence[float], np.ndarray],
) -> tuple[int, float, float, float]:
    """Validate the mesh frequency and azimuthal integration domain.

       The supported domains are a sector with 0 < span <= pi and the full
       azimuth, span = 2*pi. Sectors with pi < span < 2*pi are rejected, because
       they are nonconvex and the convex hull triangulation cannot mesh them.

       :param frequency: Integer grid frequency F >= 4; booleans are excluded.
       :param phi_limits: Finite angles (phi_min, phi_max), in radians.
       :return: (frequency, start, end, span). A span within 8 machine epsilons
           of pi or 2*pi is snapped to that value; end is returned unchanged.
       :raises ValueError: If the frequency or azimuthal limits are invalid.
       """
    if isinstance(frequency, bool) or not isinstance(frequency, numbers.Integral) or frequency < 4:
        raise ValueError("grid frequency must be an integer >= 4")
    limits = np.asarray(phi_limits, dtype=np.float64)
    if limits.shape != (2,) or not np.isfinite(limits).all():
        raise ValueError("phi_limits must contain two finite angles")
    frequency = int(frequency)
    start, end = map(float, limits)
    span = end - start
    if math.isclose(span, 2 * math.pi, rel_tol=0.0,
                    abs_tol=8 * np.finfo(np.float64).eps):
        span = 2 * math.pi
    elif math.isclose(span, math.pi, rel_tol=0.0,
                      abs_tol=8 * np.finfo(np.float64).eps):
        span = math.pi
    if not (0 < span <= math.pi or span == 2 * math.pi):
        raise ValueError("phi_limits must span (0, pi] or exactly 2*pi")
    return frequency, start, end, span


def _create_initial_vertices(
        frequency: int, start: float, span: float,
) -> tuple[np.ndarray, int, np.ndarray]:
    """Generate independently evaluated vertices using the golden angle.

    The total number of vertices is N = F*(F-1)//2 + 2. They consist of one
    north pole, F+1 equatorial vertices, start-meridian vertices (reduced
    sectors only) and interior vertices.

    Equatorial azimuths are start + k*span/(F+1), k = 0..F, so the end
    azimuth is not included. Interior vertices use equal increments in
    z = cos(theta), because the solid angle element is |dz| dphi, and
    successive golden-angle phases scaled to the span. A positive lower bound
    for z keeps them away from the equator.

    :param frequency: Validated grid frequency.
    :param start: Start azimuth in radians.
    :param span: Azimuthal span in radians, in (0, pi] or 2*pi.
    :return: (initial, interior_count, side_theta). initial has shape (N, 2),
        columns (phi, theta), ordered as pole, interior, equator, start
        meridian. side_theta holds the polar angles of the start-meridian
        vertices, without the pole and the equator; it is empty for 2*pi.
    """

    count = frequency * (frequency - 1) // 2 + 2
    equator_count = frequency + 1
    side_count = 0 if span == 2 * math.pi else min(
        max(1, round((math.pi / 2) / math.sqrt(span / count)) - 1),
        count - equator_count - 2,
    )
    interior_count = count - equator_count - side_count - 1
    z_min = 0.5 * math.sqrt(span / count)
    interior = golden_angle_vertices(interior_count, span, z_min)
    interior[:, 0] += start
    equator = np.column_stack((start + np.arange(equator_count) * span / equator_count,
                               np.full(equator_count, math.pi / 2)))
    side_theta = np.arange(1, side_count + 1) * (math.pi / 2) / (side_count + 1)
    side = np.column_stack((np.full(side_count, start), side_theta))
    initial = np.vstack(([start, 0.0], interior, equator, side))
    return initial, interior_count, side_theta


def _complete_geometric_boundary(
        initial: np.ndarray, side_theta: np.ndarray,
        end: float, periodic_circle: bool,) -> np.ndarray:
    """Append the end-meridian vertices of a reduced sector.

    :param initial: Evaluation vertices (N, 2).
    :param side_theta: Polar angles of the start-meridian sites.
    :param end: End azimuth in radians.
    :param periodic_circle: Whether the sector spans the full azimuth.
    :return: Geometric vertices; initial itself for a full azimuth.
    """
    if periodic_circle:
        return initial
    end_side = np.column_stack((np.full(len(side_theta) + 1, end),
                                np.r_[side_theta, math.pi / 2]))
    return np.vstack((initial, end_side))


def _relax_mesh_vertices(
        initial: np.ndarray, final: np.ndarray, interior_count: int,
        start: float, span: float,
) -> np.ndarray:
    """Relax the interior vertices with three spherical Lloyd iterations.

    This is the step between vertex generation and triangulation. The
    azimuth is shifted so that the sector starts at phi = 0, the vertices are
    converted to unit vectors, relaxed, and converted back. The pole, equator
    and meridians stay fixed.

    Relaxation spreads the vertices more evenly.

    :param initial: Evaluation vertices (N, 2), modified in place.
    :param final: Geometric vertices (M, 2), modified in place. For a full
        azimuth it is the same array as initial.
    :param interior_count: Number of movable vertices following the pole.
    :param start: Start azimuth in radians.
    :param span: Azimuthal span in radians, in (0, pi] or 2*pi.
    :return: Relaxed unit vectors (M, 3) in the shifted frame, in the same
        order as final.
    """
    relative = final.copy()
    relative[:, 0] -= start
    xyz = spherical_to_cartesian(relative)
    xyz = relax_interior(xyz, interior_count, float(span))
    relaxed = cartesian_to_spherical(xyz[1:1 + interior_count])
    relaxed[:, 0] += start
    initial[1:1 + interior_count] = relaxed
    if span != 2 * math.pi:
        final[1:1 + interior_count] = relaxed
    return xyz


def _create_gather_map(
        count: int, interior_count: int, side_count: int, periodic_circle: bool,
) -> np.ndarray:
    """Map geometric vertices to independently evaluated vertices.

    For full azimuth, return the identity map. For a reduced sector, assign
    each end-meridian vertex the value at its matching start-meridian site,
    including the equatorial endpoint. This imposes the current convention
    f(phi_min, theta) = f(phi_max, theta), e.g. f(0, theta) = f(pi, theta)
    for the sector [0, pi]. No extra physical evaluations are performed.

    This value mapping does not establish periodicity throughout the domain
    or periodicity of derivatives. The caller must ensure the relevant
    physical symmetry. General boundary conditions, including reflection
    f(phi, theta) = f(pi - phi, theta), are not implemented here.

    :param count: Number of independently evaluated vertices.
    :param interior_count: Number of interior vertices.
    :param side_count: Number of start-meridian sites excluding endpoints.
    :param periodic_circle: Whether the sector spans the full azimuth.
    :return: Integer gather map of shape (M,), such that geometric function
        values are obtained as f_initial[..., gather].
    """
    gather = np.arange(count, dtype=np.int64)
    if not periodic_circle:
        gather = np.r_[gather, np.arange(count - side_count, count),
                       1 + interior_count]
    return gather


def _triangulate_mesh(xyz: np.ndarray, frequency: int) -> np.ndarray:
    """Triangulate the relaxed vertices and check the triangle count.

    :param xyz: Relaxed unit vectors (M, 3) relative to the start azimuth.
    :param frequency: Validated grid frequency.
    :return: Vertex indices of shape ((F-1)**2, 3). They refer to the rows of
        xyz and therefore also to the rows of the geometric vertex array.
    :raises ValueError: If the number of triangles differs from (F-1)**2.
    :raises scipy.spatial.QhullError: If the geometry is degenerate.
    """
    triangles = triangulate_sector(xyz)
    if len(triangles) != (frequency - 1) ** 2:
        raise ValueError("Spherical triangulation did not preserve the triangle count")
    return triangles


def hemisphere_mesh(
        frequency: tp.Union[int, np.integer],
        phi_limits: tp.Union[tp.Sequence[float], np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Construct a triangular mesh of the upper hemisphere or a sector.

    Steps: validate the input, generate golden-angle vertices, append the end
    meridian, relax the interior vertices, build the gather map and
    triangulate.

    For a reduced sector the end meridian reuses the values of the start
    meridian, f(phi_min, theta) = f(phi_max, theta). The caller must make
    sure the physical system has this symmetry.

    :param frequency: Integer grid frequency F >= 4.
    :param phi_limits: (phi_min, phi_max) in radians. The difference must be
        in (0, pi] or equal to 2*pi.
    :return: (initial, final, triangles, gather):
        initial, (N, 2) vertices (phi, theta) where the function is evaluated,
        N = F*(F-1)//2 + 2;
        final, (M, 2) geometric vertices;
        triangles, ((F-1)**2, 3) indices into final;
        gather, (M,) indices such that f_final = f_initial[..., gather].
        For a full azimuth M = N and initial and final are the same array.
    :raises ValueError: If the input is invalid or the geometry is degenerate.
    :raises scipy.spatial.QhullError: If the geometry is degenerate.
    """
    frequency, start, end, span = _validate_mesh_parameters(frequency, phi_limits)
    periodic_circle = span == 2 * math.pi

    initial, interior_count, side_theta = _create_initial_vertices(frequency, start, span)
    final = _complete_geometric_boundary(initial, side_theta, end, periodic_circle)
    xyz = _relax_mesh_vertices(initial, final, interior_count, start, span)
    gather = _create_gather_map(len(initial), interior_count, len(side_theta), periodic_circle)
    triangles = _triangulate_mesh(xyz, frequency)
    return initial, final, triangles, gather
