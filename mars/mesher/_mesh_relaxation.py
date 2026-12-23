from __future__ import annotations

import math
import typing as tp

import numpy as np
from scipy.spatial import SphericalVoronoi, cKDTree


def _polygon_vector_integral(vertices: np.ndarray) -> np.ndarray:
    """Return the oriented integral of the unit position vector over a polygon.

    Consecutive vertices are joined by minor great-circle arcs. Reversing the
    vertex order reverses the sign. The factor 1/2 follows from the vector
    surface integral; the direction is used for centroid updates.
    """
    if len(vertices) < 3:
        return np.zeros(3, dtype=np.float64)
    following = np.roll(vertices, -1, axis=0)
    cross = np.cross(vertices, following)
    length = np.linalg.norm(cross, axis=1)
    valid = length > 1e-14
    angle = np.arctan2(length[valid], (vertices[valid] * following[valid]).sum(axis=1))
    return 0.5 * (cross[valid] * (angle / length[valid])[:, None]).sum(axis=0)


def _clip_spherical_polygon(vertices: np.ndarray, normal: np.ndarray) -> np.ndarray:
    """Intersect an ordered spherical polygon with normal @ x >= 0.

    The clipping boundary is a great circle. For a crossing edge, the
    normalized linear combination of its endpoints lies on both the edge's
    great circle and the clipping plane. Vertex order is preserved.
    """
    if len(vertices) == 0:
        return vertices
    distances = vertices @ normal
    inside = distances >= 0.0
    if inside.all():
        return vertices
    if not inside.any():
        return np.empty((0, 3), dtype=np.float64)
    clipped: list[np.ndarray] = []
    for i, current in enumerate(vertices):
        j = (i - 1) % len(vertices)
        previous = vertices[j]
        if inside[j] != inside[i]:
            intersection = abs(distances[i]) * previous + abs(distances[j]) * current
            norm = np.linalg.norm(intersection)
            if norm > 0.0:
                clipped.append(intersection / norm)
        if inside[i]:
            clipped.append(current)
    return np.asarray(clipped, dtype=np.float64).reshape(-1, 3)


def _sector_planes(span: float) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return the meridian planes that bound a sector starting at phi = 0.
    A point x is inside the sector if normal @ x >= 0 for both normals.
    :param span: Azimuthal span in radians, in (0, pi].
    :return: List with one pair (start_normal, end_normal) of unit vectors.
    """
    return [(np.array([0.0, 1.0, 0.0]), np.array([math.sin(span), -math.cos(span), 0.0]))]

def _restricted_cell_integral(vertices: np.ndarray, site: np.ndarray,
                              planes: tp.Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Integrate the position vector over a Voronoi cell restricted to a sector.

    The original polygon orientation determines the common sign of all
    clipped pieces. For a nonconvex sector, integrate each convex part and
    add the vectors before normalizing, averaging unit centroids is incorrect.
    The equatorial restriction is already provided by the mirrored sites.
    """
    integral = _polygon_vector_integral(vertices)
    sign = -1.0 if integral @ site < 0 else 1.0
    if not planes:
        return sign * integral
    result = np.zeros(3, dtype=np.float64)
    for first, second in planes:
        polygon = _clip_spherical_polygon(vertices, first)
        polygon = _clip_spherical_polygon(polygon, second)
        result += _polygon_vector_integral(polygon)
    return sign * result


def _inside_sector(site: np.ndarray, span: float) -> bool:
    """Check whether a point lies strictly inside the movable domain.

    The pole, equator and meridians count as outside.

    :param site: Unit vector (3,).
    :param span: Azimuthal span in radians.
    :return: True if the point is strictly inside.
    """
    if not 0.0 < site[2] < 1.0:
        return False
    if span == 2 * math.pi:
        return True
    phi = math.atan2(site[1], site[0]) % (2 * math.pi)
    return 0.0 < phi < span


def _voronoi_threshold(sites: np.ndarray) -> float:
    """Choose the SphericalVoronoi tolerance from the closest pair of sites.

    :param sites: Unit vectors of shape (N, 3).
    :return: Distance tolerance.
    :raises ValueError: If the sites are too close to resolve reliably.
    """
    nearest = cKDTree(sites).query(sites, k=2)[0][:, 1]
    threshold = min(1e-6, 0.1 * float(nearest.min()))
    if threshold < 32 * np.finfo(np.float64).eps:
        raise ValueError("Spherical sites are too close to resolve reliably")
    return threshold


def _build_mirrored_voronoi(xyz: np.ndarray, is_sector: bool) -> SphericalVoronoi:
    """Build the Voronoi tessellation of the sites and their equatorial mirrors.

    :param xyz: Unit vectors (M, 3) with z >= 0 up to rounding.
    :param is_sector: Whether the azimuth is reduced.
    :return: Tessellation with sorted regions; regions 0..M-1 match xyz.
    """
    reflected = xyz[xyz[:, 2] > 1e-12] * [1, 1, -1]
    sites = np.vstack((xyz, reflected))
    if is_sector:
        voronoi = SphericalVoronoi(sites, threshold=_voronoi_threshold(sites))
    else:
        voronoi = SphericalVoronoi(sites)
    voronoi.sort_vertices_of_regions()
    return voronoi


def _cell_centroid(cell: np.ndarray, site: np.ndarray,
                   planes: tp.Sequence[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """Return the unnormalized centroid direction of a restricted cell.

    :param cell: Ordered Voronoi cell vertices (K, 3).
    :param site: Site generating the cell.
    :param planes: Sector wedges; empty for a full azimuth.
    :return: Vector of shape (3,) oriented towards the cell.
    """
    if planes:
        return _restricted_cell_integral(cell, site, planes)
    centroid = 2 * _polygon_vector_integral(cell)
    return -centroid if centroid @ site < 0 else centroid


def _move_site(site: np.ndarray, centroid: np.ndarray, span: float) -> np.ndarray:
    """Move a site towards its cell centroid without leaving the domain.

    If the centroid direction lies outside a nonconvex domain, backtrack along
    the normalized chord towards it, retaining only an interior update that
    does not increase the fixed-cell objective.

    :param site: Current unit vector.
    :param centroid: Unnormalized centroid direction.
    :param span: Azimuthal span in radians.
    :return: New unit vector, or site if no feasible step exists.
    :raises ValueError: If the Voronoi cell is degenerate.
    """
    norm = np.linalg.norm(centroid)
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("Degenerate spherical Voronoi cell during Lloyd relaxation")
    target = centroid / norm
    if _inside_sector(target, span):
        return target
    for k in range(1, 54):
        step = 2.0 ** (-k)
        candidate = (1 - step) * site + step * target
        length = np.linalg.norm(candidate)
        if length == 0:
            continue
        candidate /= length
        if _inside_sector(candidate, span) and candidate @ centroid >= site @ centroid:
            return candidate
    return site


def relax_interior(xyz: np.ndarray, interior_count: int, span: float,
                   iterations: int = 3) -> np.ndarray:
    """Apply constrained spherical Lloyd relaxation for any azimuthal sector.

    The objective is the integral over the selected domain of squared chord
    distance to the nearest geometric site. The north pole (index 0), equator
    and both meridians remain fixed. Only sites 1 through interior_count move.

    At each iteration, mirror positive-z sites across the equator, construct
    a spherical Voronoi tessellation, and restrict each movable cell to the
    azimuthal domain. For a full circle the equatorial reflection is enough,
    for a convex sector clip by two meridian planes. For a sector wider than
    pi, split the domain into two convex wedges and sum the cell integrals.
    Normalize the resulting vector integral to obtain the spherical centroid.
    If this direction lies outside a nonconvex domain, backtrack along the
    normalized chord towards it, retaining only an interior update that does
    not increase the fixed-cell objective. The fixed boundary sites are
    already part of the geometric mesh; reflected sites are temporary and
    never require additional physical evaluations. No periodic copies across the
    meridians or physical reflection conditions are assumed here.

    :param xyz: Unit vectors (M, 3), ordered as pole, movable interior sites,
        then fixed boundary sites, including both sector meridians if present.
        Distinct sites must be numerically resolvable by spherical Voronoi.
    :param interior_count: Number of movable vertices after the pole.
    :param span: Relative azimuthal span in radians, in (0, 2*pi].
    :param iterations: Number of Lloyd iterations (nonnegative).
    :return: Copy of xyz with relaxed interior sites and unchanged fixed sites.
    :raises ValueError: If input dimensions or the Voronoi geometry are invalid.
    """
    if xyz.ndim != 2 or xyz.shape[1] != 3 or not 0 <= interior_count < len(xyz):
        raise ValueError("Invalid spherical site array or interior count")
    if not 0 < span <= 2 * math.pi or iterations < 0:
        raise ValueError("Invalid azimuthal span or Lloyd iteration count")
    xyz = xyz.copy()
    planes = [] if span == 2 * math.pi else _sector_planes(span)
    for _ in range(iterations):
        voronoi = _build_mirrored_voronoi(xyz, bool(planes))
        for index in range(1, interior_count + 1):
            cell = voronoi.vertices[voronoi.regions[index]]
            centroid = _cell_centroid(cell, xyz[index], planes)
            xyz[index] = _move_site(xyz[index], centroid, span)
    return xyz