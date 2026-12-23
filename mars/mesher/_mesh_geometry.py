from __future__ import annotations

import math
import typing as tp

import numpy as np
from scipy.spatial import ConvexHull


def spherical_to_cartesian(vertices: np.ndarray) -> np.ndarray:
    """Convert (phi, theta) coordinates of shape (N, 2) to unit vectors (N, 3)."""
    phi, theta = vertices.T
    return np.column_stack((np.sin(theta) * np.cos(phi),
                            np.sin(theta) * np.sin(phi), np.cos(theta)))


def cartesian_to_spherical(xyz: np.ndarray) -> np.ndarray:
    """Convert unit vectors to (phi, theta), with phi in [0, 2*pi).

    The pole has no unique azimuth. Its azimuth is set to zero by the caller
    if an exact pole coordinate is required.
    """
    return np.column_stack((np.remainder(np.arctan2(xyz[:, 1], xyz[:, 0]), 2 * math.pi),
                            np.arccos(np.clip(xyz[:, 2], -1, 1))))


def golden_angle_vertices(count: int, span: float, z_min: float) -> np.ndarray:
    """Generate interior sites using equal increments in z and golden phases.

    :param count: Number of vertices.
    :param span: Azimuthal span in radians, in (0, pi] or 2*pi.
    :param z_min: Lower bound for z = cos(theta), in [0, 1).
    :return: Array (count, 2) of (phi, theta), with phi measured from the
        start of the sector.
    """
    i = np.arange(count, dtype=np.float64)
    z = z_min + (1 - z_min) * (i + 0.5) / count
    golden_angle = math.pi * (3 - math.sqrt(5))
    phase = np.remainder((i + 0.5) * golden_angle, 2 * math.pi)
    return np.column_stack((phase * span / (2 * math.pi), np.arccos(z)))


def _hull_triangles(xyz: np.ndarray) -> np.ndarray:
    """Return the outer convex hull facets, excluding those through the origin."""
    hull = ConvexHull(np.vstack((xyz, np.zeros(3))))
    return hull.simplices[hull.equations[:, 3] < -1e-12].copy()


def _orient_outward(triangles: np.ndarray, xyz: np.ndarray) -> np.ndarray:
    """Orient all triangles outward, modifying the array in place."""
    u, v, w = np.moveaxis(xyz[triangles], 1, 0)
    reverse = np.einsum("ij,ij->i", u, np.cross(v, w)) < 0
    triangles[reverse] = triangles[reverse][:, [0, 2, 1]]
    return triangles


def _canonical_order(triangles: np.ndarray) -> np.ndarray:
    """Start each triangle at its smallest index and sort the triangles."""
    offset = np.argmin(triangles, axis=1)[:, None]
    triangles = triangles[np.arange(len(triangles))[:, None],
                          (np.arange(3) + offset) % 3]
    return triangles[np.lexsort(triangles.T[::-1])].astype(np.int64, copy=False)


def triangulate_sector(xyz: np.ndarray) -> np.ndarray:
    """Triangulate points on a hemisphere or a convex sector.

    The triangles are the facets of the convex hull of the points and the
    origin, without the facets passing through the origin. The domain must be
    a sector with span <= pi or the full azimuth; this is not checked here.

    :param xyz: Unit vectors (M, 3).
    :return: Indices (T, 3), oriented outward. Each triangle starts at its
        smallest index, and the rows are sorted.
    """
    triangles = _hull_triangles(xyz)
    return _canonical_order(_orient_outward(triangles, xyz))
