"""Mesh modifiers (Array, Mirror, Boolean) and evaluation of an object's final mesh.

No GL / GUI imports. A modifier is a plain dict (so it serialises and undoes with the scene):
  {"type": "array",   "enabled": True, "count": 3, "use_relative": True, "relative": [1,0,0],
                      "use_constant": False, "constant": [1,0,0]}
  {"type": "mirror",  "enabled": True, "axis": [True, False, False]}
  {"type": "boolean", "enabled": True, "operation": "difference", "operand": <object id>, "hide_operand": True}

Modifiers never touch the base mesh; `evaluate` builds the result on the fly. "Apply" bakes it into the mesh.
The Boolean modifier is Blender's Boolean (union / difference / intersect), done with a BSP-tree CSG.
"""
from __future__ import annotations

import copy
import json
import math
import sys

import numpy as np

from . import mesh as meshlib
from .mathutil import quat_rotate, quat_to_matrix, quat_from_euler_deg, quat_mul

TYPES = ("array", "mirror", "boolean")
LABELS = {"array": "Array", "mirror": "Mirror", "boolean": "Boolean"}
OPERATIONS = ("union", "difference", "intersect")
MAX_COUNT = 100
MAX_CSG_POLYGONS = 1500


def new_modifier(kind: str) -> dict:
    if kind == "array":
        return {"type": "array", "enabled": True, "count": 3, "use_relative": True, "relative": [1.0, 0.0, 0.0],
                "use_constant": False, "constant": [1.0, 0.0, 0.0]}
    if kind == "mirror":
        return {"type": "mirror", "enabled": True, "axis": [True, False, False]}
    if kind == "boolean":
        return {"type": "boolean", "enabled": True, "operation": "difference", "operand": None,
                "hide_operand": True}
    raise ValueError(kind)


def uses_mesh(obj) -> bool:
    """True when the object's geometry comes from a mesh (editable mesh, or a primitive with active modifiers)."""
    return obj.is_shape and (obj.kind == "mesh" or any(m.get("enabled", True) for m in obj.modifiers))


# ------------------------------------------------------------------ static (edit-pose) transforms

def static_world(obj):
    """(position, quaternion, scale) from the editable pose only; ignores simulation poses so a Boolean
    result stays stable while the rigid bodies move."""
    q = quat_from_euler_deg(obj.rotation)
    if obj.parent is None:
        return np.array(obj.position, dtype=float), q, np.array(obj.scale, dtype=float)
    pp, pq, ps = static_world(obj.parent)
    return pp + quat_rotate(pq, ps * np.asarray(obj.position, dtype=float)), quat_mul(pq, q), ps * obj.scale


def _relative(scene_obj, operand):
    """Callable mapping the operand's local points into scene_obj's local space (edit pose)."""
    p1, q1, s1 = static_world(scene_obj)
    p2, q2, s2 = static_world(operand)
    R1, R2 = quat_to_matrix(q1), quat_to_matrix(q2)
    s1 = np.where(np.abs(s1) < 1e-6, 1e-6, s1)

    def fn(P):
        world = p2 + (np.asarray(P, dtype=float) * s2) @ R2.T
        return ((world - p1) @ R1) / s1
    return fn, (p1, q1, s1, p2, q2, s2)


# ------------------------------------------------------------------ base geometry

def base_mesh(obj):
    """(verts, faces) before modifiers, in the object's local space."""
    if obj.kind == "mesh":
        m = obj.mesh if obj.mesh is not None else meshlib.box()
        return m.verts, m.faces
    m = meshlib.from_primitive(obj.kind, obj.params)
    return m.verts, m.faces


# ------------------------------------------------------------------ array / mirror

def apply_array(verts, faces, m):
    count = int(max(1, min(MAX_COUNT, m.get("count", 2))))
    verts = np.asarray(verts, dtype=float)
    if len(verts) == 0 or count == 1:
        return verts, faces
    size = verts.max(axis=0) - verts.min(axis=0)
    step = np.zeros(3)
    if m.get("use_relative", True):
        step += np.asarray(m.get("relative", [1, 0, 0]), dtype=float) * size
    if m.get("use_constant", False):
        step += np.asarray(m.get("constant", [0, 0, 0]), dtype=float)
    out_v, out_f = [], []
    n = len(verts)
    for k in range(count):
        out_v.append(verts + step * k)
        out_f += [[i + k * n for i in f] for f in faces]
    return np.vstack(out_v), out_f


def apply_mirror(verts, faces, m):
    verts = np.asarray(verts, dtype=float)
    faces = [list(f) for f in faces]
    for axis, on in enumerate(m.get("axis", [True, False, False])):
        if not on or len(verts) == 0:
            continue
        flip = np.ones(3)
        flip[axis] = -1.0
        n = len(verts)
        faces = faces + [[i + n for i in reversed(f)] for f in faces]      # a mirror reverses the winding
        verts = np.vstack([verts, verts * flip])
    return verts, faces


# ------------------------------------------------------------------ BSP CSG (convex polygons)

_EPS = 1e-5


def _sub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def _dot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


class _Poly:
    __slots__ = ("v", "n", "w")

    def __init__(self, verts, n, w):
        self.v, self.n, self.w = verts, n, w

    def flip(self):
        self.v.reverse()
        self.n = (-self.n[0], -self.n[1], -self.n[2])
        self.w = -self.w


def _make_poly(pts):
    """Convex polygon from points (None if degenerate). Normal by Newell, so it is robust to tiny wobble."""
    nx = ny = nz = 0.0
    k = len(pts)
    for i in range(k):
        a, b = pts[i], pts[(i + 1) % k]
        nx += (a[1] - b[1]) * (a[2] + b[2])
        ny += (a[2] - b[2]) * (a[0] + b[0])
        nz += (a[0] - b[0]) * (a[1] + b[1])
    L = math.sqrt(nx * nx + ny * ny + nz * nz)
    if L < 1e-12:
        return None
    n = (nx / L, ny / L, nz / L)
    w = sum(_dot(n, p) for p in pts) / k
    return _Poly(list(pts), n, w)


def _split(plane_n, plane_w, poly, cof, cob, front, back):
    types, kind = [], 0
    for p in poly.v:
        t = _dot(plane_n, p) - plane_w
        ty = 2 if t < -_EPS else (1 if t > _EPS else 0)       # 0 coplanar, 1 front, 2 back
        kind |= ty
        types.append(ty)
    if kind == 0:
        (cof if _dot(plane_n, poly.n) > 0 else cob).append(poly)
    elif kind == 1:
        front.append(poly)
    elif kind == 2:
        back.append(poly)
    else:                                                      # spanning: cut it in two
        f, b = [], []
        k = len(poly.v)
        for i in range(k):
            j = (i + 1) % k
            ti, tj = types[i], types[j]
            vi, vj = poly.v[i], poly.v[j]
            if ti != 2:
                f.append(vi)
            if ti != 1:
                b.append(vi)
            if (ti | tj) == 3:
                d = _sub(vj, vi)
                t = (plane_w - _dot(plane_n, vi)) / _dot(plane_n, d)
                v = (vi[0] + d[0] * t, vi[1] + d[1] * t, vi[2] + d[2] * t)
                f.append(v)
                b.append(v)
        if len(f) >= 3:
            front.append(_Poly(f, poly.n, poly.w))
        if len(b) >= 3:
            back.append(_Poly(b, poly.n, poly.w))


class _Node:
    __slots__ = ("n", "w", "front", "back", "polys")

    def __init__(self, polys=None):
        self.n = self.w = self.front = self.back = None
        self.polys = []
        if polys:
            self.build(polys)

    def invert(self):
        for p in self.polys:
            p.flip()
        if self.n is not None:
            self.n = (-self.n[0], -self.n[1], -self.n[2])
            self.w = -self.w
        if self.front:
            self.front.invert()
        if self.back:
            self.back.invert()
        self.front, self.back = self.back, self.front

    def clip_polys(self, polys):
        if self.n is None:
            return list(polys)
        front, back = [], []
        for p in polys:
            _split(self.n, self.w, p, front, back, front, back)
        if self.front:
            front = self.front.clip_polys(front)
        back = self.back.clip_polys(back) if self.back else []
        return front + back

    def clip_to(self, other):
        self.polys = other.clip_polys(self.polys)
        if self.front:
            self.front.clip_to(other)
        if self.back:
            self.back.clip_to(other)

    def all_polys(self):
        out = list(self.polys)
        if self.front:
            out += self.front.all_polys()
        if self.back:
            out += self.back.all_polys()
        return out

    def build(self, polys):
        if not polys:
            return
        if self.n is None:
            self.n, self.w = polys[0].n, polys[0].w
        front, back = [], []
        for p in polys:
            _split(self.n, self.w, p, self.polys, self.polys, front, back)
        if front:
            if self.front is None:
                self.front = _Node()
            self.front.build(front)
        if back:
            if self.back is None:
                self.back = _Node()
            self.back.build(back)


def _convex_polys(verts, faces):
    """Polygons for CSG: planar convex faces stay whole, anything else is triangulated."""
    polys = []
    for f in faces:
        pts = [tuple(float(x) for x in verts[i]) for i in f]
        p = _make_poly(pts)
        if p is None:
            continue
        ok = len(pts) == 3
        if not ok:
            scale = max(1e-9, max(abs(c) for q in pts for c in q))
            planar = all(abs(_dot(p.n, q) - p.w) < 1e-6 * max(1.0, scale) for q in pts)
            convex = planar
            if planar:
                for i in range(len(pts)):
                    c = _cross(_sub(pts[(i + 1) % len(pts)], pts[i]), _sub(pts[(i + 2) % len(pts)], pts[(i + 1) % len(pts)]))
                    if _dot(c, p.n) < -1e-9:
                        convex = False
                        break
            ok = planar and convex
        if ok:
            polys.append(p)
        else:
            P, T, _ = meshlib.triangulate(verts, [f])
            for t in T:
                tp = _make_poly([tuple(float(x) for x in P[i]) for i in t])
                if tp is not None:
                    polys.append(tp)
    return polys


def csg(verts_a, faces_a, verts_b, faces_b, op):
    """Boolean of two closed meshes (b already in a's space). Returns (verts, faces) with welded vertices."""
    pa, pb = _convex_polys(verts_a, faces_a), _convex_polys(verts_b, faces_b)
    if len(pa) + len(pb) > MAX_CSG_POLYGONS:
        raise ValueError(f"Boolean skipped: {len(pa) + len(pb)} polygons is too many (limit {MAX_CSG_POLYGONS})")
    old = sys.getrecursionlimit()
    sys.setrecursionlimit(max(old, 20000))
    try:
        a, b = _Node(pa), _Node(pb)
        if op == "union":
            a.clip_to(b)
            b.clip_to(a)
            b.invert()
            b.clip_to(a)
            b.invert()
            a.build(b.all_polys())
        elif op == "difference":
            a.invert()
            a.clip_to(b)
            b.clip_to(a)
            b.invert()
            b.clip_to(a)
            b.invert()
            a.build(b.all_polys())
            a.invert()
        elif op == "intersect":
            a.invert()
            b.clip_to(a)
            b.invert()
            a.clip_to(b)
            b.clip_to(a)
            a.build(b.all_polys())
            a.invert()
        else:
            raise ValueError(f"unknown boolean operation '{op}'")
        polys = a.all_polys()
    finally:
        sys.setrecursionlimit(old)
    index: dict = {}
    out_v: list = []
    out_f: list = []
    for p in polys:
        ids = []
        for v in p.v:
            key = (round(v[0], 5), round(v[1], 5), round(v[2], 5))
            if key not in index:
                index[key] = len(out_v)
                out_v.append(v)
            ids.append(index[key])
        dedup = [i for k, i in enumerate(ids) if i != ids[k - 1]]
        if len(dedup) >= 3 and len(set(dedup)) >= 3:
            out_f.append(dedup)
    return np.array(out_v, dtype=float).reshape(-1, 3), out_f


# ------------------------------------------------------------------ evaluation

class Result:
    def __init__(self, verts, faces, notes=None):
        self.verts, self.faces, self.notes = verts, faces, notes or []


def evaluate(scene, obj, depth=0) -> Result:
    """The object's mesh after its enabled modifiers, in the object's local space."""
    verts, faces = base_mesh(obj)
    verts = np.array(verts, dtype=float)
    faces = [list(f) for f in faces]
    notes = []
    for m in obj.modifiers:
        if not m.get("enabled", True):
            continue
        t = m.get("type")
        try:
            if t == "array":
                verts, faces = apply_array(verts, faces, m)
            elif t == "mirror":
                verts, faces = apply_mirror(verts, faces, m)
            elif t == "boolean":
                operand = scene.get(m.get("operand")) if m.get("operand") is not None else None
                if operand is None or operand is obj or not operand.is_shape:
                    notes.append("Boolean: choose an operand object")
                elif depth >= 3:
                    notes.append("Boolean: operands are nested too deeply")
                else:
                    sub = evaluate(scene, operand, depth + 1) if uses_mesh(operand) else \
                        Result(*base_mesh(operand))
                    fn, _ = _relative(obj, operand)
                    verts, faces = csg(verts, faces, fn(sub.verts), sub.faces, m.get("operation", "difference"))
        except ValueError as e:
            notes.append(str(e))
    return Result(verts, faces, notes)


def signature(scene, obj, depth=0):
    """Hashable fingerprint of everything that decides the evaluated mesh (cheap; used as a cache key)."""
    mesh_v = obj.mesh.version if (obj.kind == "mesh" and obj.mesh is not None) else 0
    params = json.dumps(obj.params, sort_keys=True) if obj.kind != "mesh" else ""
    mods = json.dumps(obj.modifiers, sort_keys=True)
    extra = []
    if depth < 4:
        for m in obj.modifiers:
            if m.get("enabled", True) and m.get("type") == "boolean" and m.get("operand") is not None:
                op = scene.get(m["operand"])
                if op is not None and op is not obj:
                    _, rel = _relative(obj, op)
                    extra.append((op.id, signature(scene, op, depth + 1),
                                  tuple(round(float(x), 5) for part in rel for x in np.ravel(part))))
    return (obj.kind, mesh_v, params, mods, tuple(extra))


_CACHE: dict = {}


def evaluate_cached(scene, obj) -> Result:
    sig = signature(scene, obj)
    hit = _CACHE.get(obj.id)
    if hit is not None and hit[0] == sig:
        return hit[1]
    res = evaluate(scene, obj)
    if len(_CACHE) > 256:
        _CACHE.clear()
    _CACHE[obj.id] = (sig, res)
    return res


def hidden_operands(scene) -> set:
    """Ids of objects that an enabled Boolean modifier asks to hide (drawn as wireframe)."""
    out = set()
    for o in scene.all_objects():
        for m in o.modifiers:
            if m.get("enabled", True) and m.get("type") == "boolean" and m.get("hide_operand") \
                    and m.get("operand") is not None:
                out.add(m["operand"])
    return out


def apply_all(scene, obj) -> str:
    """Bake the modifier stack into the object's mesh (a primitive becomes an editable mesh)."""
    if not obj.modifiers:
        return "No modifiers to apply"
    res = evaluate(scene, obj)
    new = meshlib.EditMesh(res.verts, res.faces)
    new.sanitize()
    obj.mesh = new
    obj.kind = "mesh"
    obj.params = {}
    obj.modifiers = []
    return "Applied modifiers" + (f" ({'; '.join(res.notes)})" if res.notes else "")


def copy_modifiers(mods):
    return copy.deepcopy(mods)
