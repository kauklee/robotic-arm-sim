"""The six primitives: parameters, unit meshes for rendering, and collision proxies.

Axes: cylinder / cone / torus point along local Z; a plane lies in local XY (normal +Z);
a cone has its base at -Z and its apex at +Z. All shapes are centred on their origin.
"""
from __future__ import annotations

import math
from functools import lru_cache

import numpy as np

KINDS = ("cube", "sphere", "cylinder", "plane", "cone", "torus")
LABELS = {
    "cube": "Rectangle (Box)", "sphere": "Sphere", "cylinder": "Cylinder",
    "plane": "Plane", "cone": "Cone", "torus": "Torus",
}
DEFAULT_PARAMS = {
    "cube": {"size": [1.0, 1.0, 1.0]},
    "sphere": {"radius": 0.5},
    "cylinder": {"radius": 0.5, "height": 1.0},
    "plane": {"size": [2.0, 2.0]},
    "cone": {"radius": 0.5, "height": 1.0},
    "torus": {"major": 0.5, "minor": 0.15},
}


def default_params(kind: str) -> dict:
    return {k: (list(v) if isinstance(v, list) else v) for k, v in DEFAULT_PARAMS[kind].items()}


def dims(kind: str, p: dict, scale) -> tuple:
    """Effective world-size dimensions (parameters x world scale).

    cube (sx, sy, sz) | sphere (r,) | cylinder/cone (r, h) | plane (w, d) | torus (R, a)
    """
    sx, sy, sz = (max(abs(float(s)), 1e-4) for s in scale)
    if kind == "cube":
        return (p["size"][0] * sx, p["size"][1] * sy, p["size"][2] * sz)
    if kind == "sphere":
        return (p["radius"] * max(sx, sy, sz),)
    if kind in ("cylinder", "cone"):
        return (p["radius"] * max(sx, sy), p["height"] * sz)
    if kind == "plane":
        return (p["size"][0] * sx, p["size"][1] * sy)
    if kind == "torus":
        s = max(sx, sy)
        major = p["major"] * s
        return (major, min(p["minor"] * s, major * 0.95))
    raise ValueError(kind)


# ------------------------------------------------------------------ meshes

def _grid(fn, nu, nv):
    """Build a (nu x nv) cell grid from fn(u, v) -> (position, normal)."""
    pos, nor = [], []
    for j in range(nv + 1):
        for i in range(nu + 1):
            p, n = fn(i / nu, j / nv)
            pos.append(p)
            nor.append(n)
    idx, edges = [], []
    row = nu + 1
    for j in range(nv + 1):
        for i in range(nu + 1):
            k = j * row + i
            if i < nu:
                edges += [k, k + 1]
            if j < nv:
                edges += [k, k + row]
            if i < nu and j < nv:
                idx += [k, k + 1, k + row + 1, k, k + row + 1, k + row]
    return pos, nor, idx, edges


def _merge(parts):
    P, N, I, E = [], [], [], []
    for pos, nor, idx, edges in parts:
        off = len(P)
        P += pos
        N += nor
        I += [i + off for i in idx]
        E += [e + off for e in edges]
    return (np.array(P, dtype=np.float32), np.array(N, dtype=np.float32),
            np.array(I, dtype=np.uint32), np.array(E, dtype=np.uint32))


def _cube_mesh():
    parts = []
    for axis in range(3):
        for sign in (-1.0, 1.0):
            n = np.zeros(3)
            n[axis] = sign
            ua, va = np.zeros(3), np.zeros(3)
            ua[(axis + 1) % 3] = 1.0
            va[(axis + 2) % 3] = 1.0
            if sign < 0:
                ua = -ua
            parts.append(_grid(lambda u, v, n=n, ua=ua, va=va:
                               (n * 0.5 + (u - 0.5) * ua + (v - 0.5) * va, n), 1, 1))
    return _merge(parts)


def _sphere_mesh(nu=24, nv=14):
    def fn(u, v):
        th, ph = 2 * math.pi * u, math.pi * v
        n = np.array([math.sin(ph) * math.cos(th), math.sin(ph) * math.sin(th), math.cos(ph)])
        return n, n
    return _merge([_grid(fn, nu, nv)])


def _disc(z, nz, nu):
    n = np.array([0.0, 0.0, nz])
    return _grid(lambda u, v: (np.array([v * math.cos(2 * math.pi * u),
                                         v * math.sin(2 * math.pi * u), z]), n), nu, 1)


def _cylinder_mesh(nu=28):
    def side(u, v):
        th = 2 * math.pi * u
        return (np.array([math.cos(th), math.sin(th), v - 0.5]),
                np.array([math.cos(th), math.sin(th), 0.0]))
    return _merge([_grid(side, nu, 1), _disc(0.5, 1.0, nu), _disc(-0.5, -1.0, nu)])


def _cone_mesh(nu=28):
    def side(u, v):  # v: 0 base -> 1 apex
        th = 2 * math.pi * u
        n = np.array([math.cos(th), math.sin(th), 1.0])
        return np.array([(1 - v) * math.cos(th), (1 - v) * math.sin(th), v - 0.5]), n / np.linalg.norm(n)
    return _merge([_grid(side, nu, 1), _disc(-0.5, -1.0, nu)])


def _torus_mesh(q, nu=32, nv=14):
    def fn(u, v):
        th, ph = 2 * math.pi * u, 2 * math.pi * v
        r = 1 + q * math.cos(ph)
        return (np.array([r * math.cos(th), r * math.sin(th), q * math.sin(ph)]),
                np.array([math.cos(ph) * math.cos(th), math.cos(ph) * math.sin(th), math.sin(ph)]))
    return _merge([_grid(fn, nu, nv)])


def _plane_mesh():
    n = np.array([0.0, 0.0, 1.0])
    return _merge([_grid(lambda u, v: (np.array([u - 0.5, v - 0.5, 0.0]), n), 4, 4)])


@lru_cache(maxsize=64)
def unit_mesh(kind: str, ratio: float = 0.0):
    """(positions, normals, triangle_indices, edge_indices) of the unit-size mesh.

    `ratio` is only used by the torus (minor / major radius, rounded to 2 decimals).
    """
    if kind == "cube":
        return _cube_mesh()
    if kind == "sphere":
        return _sphere_mesh()
    if kind == "cylinder":
        return _cylinder_mesh()
    if kind == "cone":
        return _cone_mesh()
    if kind == "plane":
        return _plane_mesh()
    if kind == "torus":
        return _torus_mesh(ratio)
    raise ValueError(kind)


def mesh_key_and_scale(kind: str, d: tuple):
    """Cache key for unit_mesh and the (sx, sy, sz) that sizes it to dims d."""
    if kind == "cube":
        return (kind, 0.0), d
    if kind == "sphere":
        return (kind, 0.0), (d[0], d[0], d[0])
    if kind in ("cylinder", "cone"):
        return (kind, 0.0), (d[0], d[0], d[1])
    if kind == "plane":
        return (kind, 0.0), (d[0], d[1], 1.0)
    return (kind, round(d[1] / d[0], 2)), (d[0], d[0], d[0])


# ------------------------------------------------------------ collision proxies

def _ring_count(radius, r):
    return max(6, int(math.ceil(math.pi * radius / max(r, 1e-6))))


def proxy_spheres(kind: str, d: tuple, max_per_axis: int = 10):
    """Approximate the solid by spheres: list of (centre (3,), radius), local frame."""
    out = []
    if kind == "sphere":
        return [(np.zeros(3), d[0])]
    if kind == "cube":
        r = max(min(d) / 4.0, max(d) / (2.0 * max_per_axis))
        r = min(r, min(d) / 2.0)
        axes = []
        for dim in d:
            n = max(1, min(max_per_axis, int(math.ceil(dim / (2 * r) - 1e-9))))
            span = max(dim / 2 - r, 0.0)
            axes.append(np.linspace(-span, span, n) if n > 1 else np.array([0.0]))
        for x in axes[0]:
            for y in axes[1]:
                for z in axes[2]:
                    out.append((np.array([x, y, z]), r))
        return out
    if kind in ("cylinder", "cone"):
        R, H = d
        r = max(min(R, H / 2) / 2.0, max(R, H / 2) / 8.0)
        r = min(r, R, H / 2)
        nz = max(2, min(8, int(math.ceil(H / (2 * r) - 1e-9))))
        for zc in np.linspace(-H / 2 + r, H / 2 - r, nz):
            rad_here = R if kind == "cylinder" else R * (1 - (zc + H / 2) / H)
            ring = max(rad_here - r, 0.0)
            rr = min(r, max(rad_here, r * 0.3))
            out.append((np.array([0.0, 0.0, zc]), rr))
            if ring > 1e-6:
                m = _ring_count(ring, rr)
                for k in range(m):
                    th = 2 * math.pi * k / m
                    out.append((np.array([ring * math.cos(th), ring * math.sin(th), zc]), rr))
        return out
    if kind == "plane":
        w, dd = d
        thick = max(0.02, min(w, dd) / 12.0)
        r = thick / 2
        nx = max(1, min(8, int(math.ceil(w / (2 * r)))))
        ny = max(1, min(8, int(math.ceil(dd / (2 * r)))))
        xs = np.linspace(-w / 2 + r, w / 2 - r, nx) if nx > 1 else np.array([0.0])
        ys = np.linspace(-dd / 2 + r, dd / 2 - r, ny) if ny > 1 else np.array([0.0])
        return [(np.array([x, y, 0.0]), r) for x in xs for y in ys]
    if kind == "torus":
        R, a = d
        n = max(10, min(48, int(math.ceil(math.pi * R / a))))
        return [(np.array([R * math.cos(2 * math.pi * k / n), R * math.sin(2 * math.pi * k / n), 0.0]), a)
                for k in range(n)]
    raise ValueError(kind)
