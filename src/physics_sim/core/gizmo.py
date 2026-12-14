"""Transform-gizmo maths with no GUI / GL imports (so it is unit-testable).

A gizmo has three *move* arrows and three *rotation rings* (the "gimbal"), one pair per axis,
drawn either in the GLOBAL frame (world axes) or the LOCAL frame (the object's own axes).
Handles are picked in screen space; dragging them changes the object's transform.
"""
from __future__ import annotations

import math

import numpy as np

from .mathutil import (normalize, quat_conj, quat_from_axis_angle, quat_mul, quat_to_euler_deg,
                       quat_to_matrix)

SPACES = ("global", "local")
AXIS_NAMES = "XYZ"
AXIS_COLORS = ((1.0, 0.25, 0.25), (0.3, 0.9, 0.3), (0.35, 0.5, 1.0))   # X red, Y green, Z blue
RING_FRACTION = 0.75        # ring radius as a share of the arrow length
ARROW_DEAD_ZONE = 0.2       # arrows cannot be grabbed within this share of their length from the origin
MIN_SCALE, MAX_SCALE = 0.01, 1000.0


def frame(scene, obj, space):
    """(origin, R) of the gizmo; the columns of R are the three axis directions in world space."""
    pos, q, _ = scene.world(obj)
    R = np.eye(3) if space == "global" else quat_to_matrix(q)
    return np.array(pos, dtype=float), R


def screen_length(camera, origin, viewport_h, pixels=110.0):
    """World length that appears `pixels` tall at the origin, so gizmos keep a constant size."""
    dist = float(np.linalg.norm(np.asarray(origin) - camera.eye()))
    return 2.0 * dist * math.tan(math.radians(camera.fov) / 2.0) * pixels / max(viewport_h, 1)


def camera_right(camera):
    fwd = normalize(camera.target - camera.eye())
    return normalize(np.cross(fwd, [0.0, 0.0, 1.0]))


# --------------------------------------------------------------------------- picking

def ring_points(origin, R, i, radius, n=40):
    """Closed polyline (n+1 points) of the ring around axis i."""
    e1, e2 = R[:, (i + 1) % 3], R[:, (i + 2) % 3]
    a = np.linspace(0.0, 2 * math.pi, n + 1)
    return np.asarray(origin) + radius * (np.cos(a)[:, None] * e1 + np.sin(a)[:, None] * e2)


def _seg_dist(p, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float((p - a) @ ab) / L2))
    return float(np.linalg.norm(p - (a + t * ab)))


def pick_handle(camera, origin, R, length, mx, my, w, h, tol=9.0, parts=("move", "ring")):
    """Handle under the mouse (pixels, origin top-left): ("move", i), ("ring", i) or None.

    Arrows win ties against rings (they get a 2 px advantage), so the axis near the origin stays easy to grab.
    `parts` limits which kinds can be grabbed (the Move / Scale tools show arrows, the Rotate tool rings).
    """
    p = np.array([mx, my], dtype=float)
    best, best_d = None, tol
    vp = camera.proj(w / h) @ camera.view()          # computed once: this runs on every mouse move

    def project(q):
        c = vp @ np.array([q[0], q[1], q[2], 1.0])
        if c[3] <= 1e-6:
            return 0.0, 0.0, False
        return (c[0] / c[3] * 0.5 + 0.5) * w, (1 - (c[1] / c[3] * 0.5 + 0.5)) * h, True

    for i in range(3 if "move" in parts else 0):
        # arrows are only grabbable beyond a dead zone around the origin, so the object's centre
        # stays "the object" (free move / uniform resize) instead of picking one of three axes
        ox, oy, ook = project(np.asarray(origin) + R[:, i] * length * ARROW_DEAD_ZONE)
        tx, ty, tok = project(np.asarray(origin) + R[:, i] * length)
        if ook and tok:
            d = _seg_dist(p, np.array([ox, oy]), np.array([tx, ty])) - 2.0
            if d < best_d:
                best, best_d = ("move", i), d
    for i in range(3 if "ring" in parts else 0):
        pts = [project(q) for q in ring_points(origin, R, i, length * RING_FRACTION)]
        for (x0, y0, ok0), (x1, y1, ok1) in zip(pts[:-1], pts[1:]):
            if ok0 and ok1:
                d = _seg_dist(p, np.array([x0, y0]), np.array([x1, y1]))
                if d < best_d:
                    best, best_d = ("ring", i), d
    return best


# ------------------------------------------------------------------------- transforms

def axis_param(origin, axis, ray_o, ray_d):
    """Parameter t of the point origin + t*axis that is closest to the mouse ray (None if parallel)."""
    w0 = np.asarray(origin, dtype=float) - ray_o
    b = float(axis @ ray_d)
    d = float(axis @ w0)
    e = float(ray_d @ w0)
    denom = float(axis @ axis) * float(ray_d @ ray_d) - b * b
    if abs(denom) < 1e-6:
        return None
    return (b * e - float(ray_d @ ray_d) * d) / denom


def translate(scene, obj, delta):
    scene.set_world_position(obj, scene.world(obj)[0] + np.asarray(delta, dtype=float))


def rotate_world(scene, obj, axis, angle):
    """Rotate obj about its own origin by `angle` radians around the world-space `axis`."""
    _, q, _ = scene.world(obj)
    new_q = quat_mul(quat_from_axis_angle(axis, angle), q)
    if obj.parent is not None:
        new_q = quat_mul(quat_conj(scene.world(obj.parent)[1]), new_q)
    obj.rotation = np.array(quat_to_euler_deg(new_q))


def local_axis_for(scene, obj, space, i):
    """Index of the object's own axis that a handle of `space` acts on (scale lives in local axes)."""
    if space == "local":
        return i
    Rl = quat_to_matrix(scene.world(obj)[1])
    return int(np.argmax(np.abs(Rl[i, :])))       # local axis most aligned with world axis i


def scale_object(obj, factor, local_axis=None):
    """Multiply obj.scale by factor (uniform, or along one local axis), clamped to a sane range."""
    s = np.array(obj.scale, dtype=float)
    if local_axis is None:
        s = s * factor
    else:
        s[local_axis] *= factor
    obj.scale = np.clip(s, MIN_SCALE, MAX_SCALE)
