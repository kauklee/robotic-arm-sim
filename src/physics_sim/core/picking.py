"""Ray picking of scene objects (meshes exact, cube / plane exact, others via their proxy spheres)."""
from __future__ import annotations

import numpy as np

from . import meshgeom, shapes
from .mathutil import quat_to_matrix

EMPTY_PICK_RADIUS = 0.3


def _ray_sphere(o, d, c, r):
    oc = o - c
    b = float(oc @ d)
    disc = b * b - (float(oc @ oc) - r * r)
    if disc < 0:
        return None
    t = -b - disc ** 0.5
    if t < 0:
        t = -b + disc ** 0.5
    return t if t >= 0 else None


def _ray_obb(o, d, centre, R, half):
    lo, ld = R.T @ (o - centre), R.T @ d
    tmin, tmax = 0.0, 1e30
    for i in range(3):
        if abs(ld[i]) < 1e-12:
            if abs(lo[i]) > half[i]:
                return None
            continue
        t1, t2 = (-half[i] - lo[i]) / ld[i], (half[i] - lo[i]) / ld[i]
        if t1 > t2:
            t1, t2 = t2, t1
        tmin, tmax = max(tmin, t1), min(tmax, t2)
        if tmin > tmax:
            return None
    return tmin


def hit_distance(scene, obj, origin, direction):
    """Distance along the ray to obj (not its children), or None."""
    pos, q, s = scene.world(obj)
    if obj.kind == "empty":
        return _ray_sphere(origin, direction, pos, EMPTY_PICK_RADIUS)
    if not obj.is_shape or not obj.render:
        return None
    R = quat_to_matrix(q)
    if meshgeom.uses_mesh(obj):
        return meshgeom.ray_hit(scene, obj, origin, direction, pos, R, s)
    d = shapes.dims(obj.kind, obj.params, s)
    if obj.kind == "cube":
        return _ray_obb(origin, direction, pos, R, np.array(d) / 2)
    if obj.kind == "plane":
        return _ray_obb(origin, direction, pos, R, np.array([d[0] / 2, d[1] / 2, 0.02]))
    best = None
    for c, r in shapes.proxy_spheres(obj.kind, d):
        t = _ray_sphere(origin, direction, pos + R @ c, r)
        if t is not None and (best is None or t < best):
            best = t
    return best


def pick(scene, origin, direction):
    """Nearest object under the ray, or None."""
    best, best_t = None, 1e30
    for o in scene.all_objects():
        t = hit_distance(scene, o, origin, direction)
        if t is not None and t < best_t:
            best, best_t = o, t
    return best
