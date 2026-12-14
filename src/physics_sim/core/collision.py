"""Contact generation. Active bodies are clouds of proxy spheres; passive bodies may use
exact boxes / rectangles. Everything is therefore "spheres versus X", vectorised with numpy.

Every function returns a list of (index_of_sphere, point, normal, depth). Normals point
away from the *other* shape, towards the sphere, except sphere_sphere (A -> B).
"""
from __future__ import annotations

import numpy as np

MAX_CONTACTS_PER_PAIR = 8


def _deepest(items, key_index=3):
    if len(items) > MAX_CONTACTS_PER_PAIR:
        items = sorted(items, key=lambda t: -t[key_index])[:MAX_CONTACTS_PER_PAIR]
    return items


def sphere_sphere(cA, rA, cB, rB):
    """Returns list of (i, j, point, normal A->B, depth)."""
    d = cB[None, :, :] - cA[:, None, :]
    dist = np.linalg.norm(d, axis=2)
    pen = rA[:, None] + rB[None, :] - dist
    ii, jj = np.nonzero(pen > 1e-9)
    out = []
    for i, j in zip(ii, jj):
        dd = float(dist[i, j])
        n = d[i, j] / dd if dd > 1e-9 else np.array([0.0, 0.0, 1.0])
        depth = float(pen[i, j])
        out.append((int(i), int(j), cA[i] + n * (rA[i] - depth * 0.5), n, depth))
    return _deepest(out, 4)


def spheres_vs_obb(c, r, centre, R, half):
    local = (c - centre) @ R                      # world -> box frame (rows are points)
    q = np.clip(local, -half, half)
    diff = local - q
    dist = np.linalg.norm(diff, axis=1)
    hit = np.nonzero(dist < r)[0]
    out = []
    for i in hit:
        if dist[i] > 1e-9:
            n_l = diff[i] / dist[i]
            depth = float(r[i] - dist[i])
            p_l = q[i]
        else:                                      # centre inside the box: leave by nearest face
            room = half - np.abs(local[i])
            ax = int(np.argmin(room))
            n_l = np.zeros(3)
            n_l[ax] = 1.0 if local[i][ax] >= 0 else -1.0
            depth = float(r[i] + room[ax])
            p_l = local[i].copy()
            p_l[ax] = half[ax] * n_l[ax]
        out.append((int(i), centre + R @ p_l, R @ n_l, depth))
    return _deepest(out)


def spheres_vs_rect(c, r, centre, R, half_xy):
    local = (c - centre) @ R
    q = np.array(local)
    q[:, 0] = np.clip(local[:, 0], -half_xy[0], half_xy[0])
    q[:, 1] = np.clip(local[:, 1], -half_xy[1], half_xy[1])
    q[:, 2] = 0.0
    diff = local - q
    dist = np.linalg.norm(diff, axis=1)
    out = []
    for i in np.nonzero(dist < r)[0]:
        if dist[i] > 1e-9:
            n_l = diff[i] / dist[i]
            depth = float(r[i] - dist[i])
        else:
            n_l = np.array([0.0, 0.0, 1.0 if local[i][2] >= 0 else -1.0])
            depth = float(r[i])
        out.append((int(i), centre + R @ q[i], R @ n_l, depth))
    return _deepest(out)


def spheres_vs_halfspace(c, r, z):
    pen = z + r - c[:, 2]
    out = []
    for i in np.nonzero(pen > 0)[0]:
        out.append((int(i), np.array([c[i][0], c[i][1], z]), np.array([0.0, 0.0, 1.0]), float(pen[i])))
    return _deepest(out)
