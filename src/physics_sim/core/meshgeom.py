"""Geometry queries on evaluated meshes: collision proxy spheres and ray hits. No GL / GUI imports."""
from __future__ import annotations

import math

import numpy as np

from . import modifiers
from .mesh import ray_triangles, triangulate

uses_mesh = modifiers.uses_mesh


def local_mesh(scene, obj):
    """(verts, faces) of the object's final geometry in its local space (cached)."""
    r = modifiers.evaluate_cached(scene, obj)
    return r.verts, r.faces


def triangles(scene, obj):
    """(points, tris) of the evaluated mesh, local space (cached together with the evaluation)."""
    r = modifiers.evaluate_cached(scene, obj)
    tri = getattr(r, "_tri", None)
    if tri is None:
        pts, t, _ = triangulate(r.verts, r.faces)
        tri = r._tri = (pts, t)
    return tri


def ray_hit(scene, obj, origin, direction, pos, R, scale):
    """Distance along a world ray to the object's mesh, or None. pos / R / scale = its world transform."""
    pts, tris = triangles(scene, obj)
    if len(tris) == 0:
        return None
    s = np.where(np.abs(scale) < 1e-6, 1e-6, scale)
    o = ((np.asarray(origin, dtype=float) - pos) @ R) / s
    d = (np.asarray(direction, dtype=float) @ R) / s
    t = ray_triangles(o, d, pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]])
    i = int(np.argmin(t))
    return float(t[i]) if np.isfinite(t[i]) else None


def _inside(points, A, B, C):
    """Parity test of many points against a closed triangle soup (ray along a skewed direction)."""
    d = np.array([1.0, 0.0137, 0.0071])
    d /= np.linalg.norm(d)
    inside = np.zeros(len(points), dtype=bool)
    e1, e2 = B - A, C - A
    p = np.cross(d, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    for k in range(0, len(points), 48):                       # chunks keep the K x M temporaries small
        P = points[k:k + 48]
        tv = P[:, None, :] - A[None, :, :]
        u = np.einsum("kmj,mj->km", tv, p) * inv
        q = np.cross(tv, e1[None, :, :])
        v = (q @ d) * inv
        t = np.einsum("mj,kmj->km", e2, q) * inv
        hit = ok & (u >= 0) & (v >= 0) & (u + v <= 1) & (t > 1e-9)
        inside[k:k + 48] = (hit.sum(axis=1) % 2) == 1
    return inside


def proxy_spheres(scene, obj, scale, max_per_axis=8):
    """Approximate the solid by spheres, in the body frame (local mesh scaled by `scale`).

    A voxel grid is filled by an inside test; a hollow / thin mesh with no filled cells falls back to
    spheres placed on its vertices.
    """
    pts, tris = triangles(scene, obj)
    if len(tris) == 0:
        return []
    s = np.abs(np.asarray(scale, dtype=float))
    P = pts * np.where(s < 1e-6, 1e-6, s)
    lo, hi = P.min(axis=0), P.max(axis=0)
    ext = np.maximum(hi - lo, 1e-6)
    cell = float(ext.max()) / max_per_axis
    counts = [max(1, min(max_per_axis + 4, int(math.ceil(e / cell - 1e-9)))) for e in ext]
    axes = [lo[i] + (np.arange(counts[i]) + 0.5) * (ext[i] / counts[i]) for i in range(3)]
    grid = np.array(np.meshgrid(*axes, indexing="ij")).reshape(3, -1).T
    step = ext / np.array(counts)
    inside = _inside(grid, P[tris[:, 0]], P[tris[:, 1]], P[tris[:, 2]])
    r = max(0.5 * float(step.min()) * 1.15, 1e-3)
    out = [(c.copy(), r) for c in grid[inside]]
    if out:
        return out
    uniq = np.unique(np.round(P, 4), axis=0)
    stride = max(1, len(uniq) // 40)
    return [(c.copy(), max(0.5 * float(ext.max()) / 8.0, 1e-3)) for c in uniq[::stride]]
