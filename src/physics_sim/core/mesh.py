"""Editable polygon mesh: vertices, polygon faces, selection, transforms, extrude, delete and picking.

No GL / GUI imports, so everything here is unit-testable. Faces are lists of vertex indices, wound
counter-clockwise when seen from outside (the normal points out). Vertices live in the object's local
space; `Xform` converts to / from world space for gizmo work and screen picking.
"""
from __future__ import annotations

import itertools
import math

import numpy as np

_versions = itertools.count(1)          # every mutation takes a fresh number, so caches can key on it


def edge_key(a: int, b: int) -> tuple[int, int]:
    return (a, b) if a < b else (b, a)


class EditMesh:
    def __init__(self, verts, faces):
        self.verts = np.array(verts, dtype=float).reshape(-1, 3)
        self.faces: list[list[int]] = [[int(i) for i in f] for f in faces]
        self.version = next(_versions)

    def touch(self):
        self.version = next(_versions)

    def copy(self) -> "EditMesh":
        return EditMesh(self.verts.copy(), [list(f) for f in self.faces])

    def to_dict(self):
        return {"verts": np.round(self.verts, 6).tolist(), "faces": [list(f) for f in self.faces]}

    @classmethod
    def from_dict(cls, d) -> "EditMesh":
        m = cls(d.get("verts", []), d.get("faces", []))
        m.sanitize()
        return m

    def sanitize(self):
        """Drop faces that are too short or point at missing vertices (a corrupt file must not crash the app)."""
        n = len(self.verts)
        good = []
        for f in self.faces:
            if len(f) >= 3 and all(0 <= i < n for i in f) and len(set(f)) == len(f):
                good.append(f)
        self.faces = good

    # ----------------------------------------------------------- topology
    def edge_faces(self) -> dict:
        """edge -> list of faces using it, in first-seen order."""
        out: dict = {}
        for fi, f in enumerate(self.faces):
            for k in range(len(f)):
                out.setdefault(edge_key(f[k], f[(k + 1) % len(f)]), []).append(fi)
        return out

    def edges(self) -> list:
        return list(self.edge_faces().keys())

    def face_normal(self, fi) -> np.ndarray:
        """Unit normal by Newell's method (robust for non-planar / concave faces)."""
        f = self.faces[fi]
        P = self.verts[f]
        Q = np.roll(P, -1, axis=0)
        n = np.array([np.sum((P[:, 1] - Q[:, 1]) * (P[:, 2] + Q[:, 2])),
                      np.sum((P[:, 2] - Q[:, 2]) * (P[:, 0] + Q[:, 0])),
                      np.sum((P[:, 0] - Q[:, 0]) * (P[:, 1] + Q[:, 1]))])
        L = float(np.linalg.norm(n))
        return n / L if L > 1e-12 else np.array([0.0, 0.0, 1.0])

    def face_center(self, fi) -> np.ndarray:
        return self.verts[self.faces[fi]].mean(axis=0)

    def bounds(self):
        if len(self.verts) == 0:
            return np.zeros(3), np.zeros(3)
        return self.verts.min(axis=0), self.verts.max(axis=0)

    def signed_volume(self) -> float:
        """Positive for a closed mesh whose faces point outward."""
        pts, tris, _ = triangulate(self.verts, self.faces)
        if len(tris) == 0:
            return 0.0
        a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
        return float(np.sum(np.einsum("ij,ij->i", a, np.cross(b, c))) / 6.0)

    def remove_unused_vertices(self) -> dict:
        """Delete vertices no face uses and renumber. Returns old index -> new index."""
        used = sorted({i for f in self.faces for i in f})
        remap = {old: new for new, old in enumerate(used)}
        self.verts = self.verts[used] if used else np.zeros((0, 3))
        self.faces = [[remap[i] for i in f] for f in self.faces]
        self.touch()
        return remap

    def set_world(self, ids, xf: "Xform", world_points):
        """Move vertices `ids` to the given world positions."""
        ids = list(ids)
        if ids:
            self.verts[ids] = xf.to_local(np.asarray(world_points, dtype=float))
            self.touch()


class Xform:
    """Local mesh space <-> world space: world = pos + R @ (scale * local)."""

    def __init__(self, pos, R, scale):
        self.pos = np.asarray(pos, dtype=float)
        self.R = np.asarray(R, dtype=float)
        s = np.asarray(scale, dtype=float)
        self.scale = np.where(np.abs(s) < 1e-6, 1e-6, s)

    def to_world(self, v):
        return self.pos + (np.asarray(v, dtype=float) * self.scale) @ self.R.T

    def to_local(self, p):
        return ((np.asarray(p, dtype=float) - self.pos) @ self.R) / self.scale


# =========================================================================== triangulation

def triangulate(verts, faces):
    """(points, triangles (K,3), owner (K,)): quads split along the shorter diagonal, larger polygons fanned
    from their centre (an extra point appended after the mesh vertices)."""
    pts = [np.asarray(v, dtype=float) for v in verts]
    tris, owner = [], []
    for fi, f in enumerate(faces):
        n = len(f)
        if n == 3:
            tris.append(f)
            owner.append(fi)
        elif n == 4:
            a, b, c, d = f
            if np.linalg.norm(pts[a] - pts[c]) <= np.linalg.norm(pts[b] - pts[d]):
                tris += [[a, b, c], [a, c, d]]
            else:
                tris += [[a, b, d], [b, c, d]]
            owner += [fi, fi]
        elif n > 4:
            centre = np.mean([pts[i] for i in f], axis=0)
            pts.append(centre)
            ci = len(pts) - 1
            for k in range(n):
                tris.append([f[k], f[(k + 1) % n], ci])
                owner.append(fi)
    return (np.array(pts, dtype=float).reshape(-1, 3), np.array(tris, dtype=int).reshape(-1, 3),
            np.array(owner, dtype=int))


def ray_triangles(origin, direction, A, B, C):
    """Moller-Trumbore for many triangles: distance t (inf where missed). t >= 0 only."""
    if len(A) == 0:
        return np.zeros(0)
    e1, e2 = B - A, C - A
    p = np.cross(direction, e2)
    det = np.einsum("ij,ij->i", e1, p)
    ok = np.abs(det) > 1e-12
    inv = np.where(ok, 1.0 / np.where(ok, det, 1.0), 0.0)
    tv = origin - A
    u = np.einsum("ij,ij->i", tv, p) * inv
    q = np.cross(tv, e1)
    v = (q @ direction) * inv
    t = np.einsum("ij,ij->i", e2, q) * inv
    hit = ok & (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9) & (t >= 0)
    return np.where(hit, t, np.inf)


# =========================================================================== primitives

def _ring(n, r, z):
    return [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for i in range(n)]


def box(size=(1.0, 1.0, 1.0)) -> EditMesh:
    hx, hy, hz = (abs(float(s)) / 2 for s in size)
    v = [(x * hx, y * hy, z * hz) for z in (-1, 1) for y in (-1, 1) for x in (-1, 1)]   # index = x + 2y + 4z bits
    f = [[4, 5, 7, 6], [0, 2, 3, 1], [1, 3, 7, 5], [0, 4, 6, 2], [2, 6, 7, 3], [0, 1, 5, 4]]
    return EditMesh(v, f)


def plane(w=2.0, d=2.0) -> EditMesh:
    return EditMesh([(-w / 2, -d / 2, 0), (w / 2, -d / 2, 0), (w / 2, d / 2, 0), (-w / 2, d / 2, 0)], [[0, 1, 2, 3]])


def cylinder(r=0.5, h=1.0, n=24) -> EditMesh:
    v = _ring(n, r, -h / 2) + _ring(n, r, h / 2)
    f = [[i, (i + 1) % n, n + (i + 1) % n, n + i] for i in range(n)]
    f.append(list(range(n, 2 * n)))
    f.append(list(range(n - 1, -1, -1)))
    return EditMesh(v, f)


def cone(r=0.5, h=1.0, n=24) -> EditMesh:
    v = _ring(n, r, -h / 2) + [(0.0, 0.0, h / 2)]
    f = [[i, (i + 1) % n, n] for i in range(n)]
    f.append(list(range(n - 1, -1, -1)))
    return EditMesh(v, f)


def sphere(r=0.5, nu=20, nv=12) -> EditMesh:
    v = [(0.0, 0.0, r)]
    for j in range(1, nv):
        ph = math.pi * j / nv
        v += _ring(nu, r * math.sin(ph), r * math.cos(ph))
    v.append((0.0, 0.0, -r))
    south = len(v) - 1

    def ring(j):                       # j = 1 .. nv-1
        return 1 + (j - 1) * nu

    f = [[0, ring(1) + i, ring(1) + (i + 1) % nu] for i in range(nu)]
    # (pole, i, i+1) is counter-clockwise seen from above the north pole
    for j in range(1, nv - 1):
        for i in range(nu):
            i2 = (i + 1) % nu
            f.append([ring(j) + i, ring(j + 1) + i, ring(j + 1) + i2, ring(j) + i2])
    last = ring(nv - 1)
    f += [[south, last + (i + 1) % nu, last + i] for i in range(nu)]
    return EditMesh(v, f)


def torus(major=0.5, minor=0.15, nu=24, nv=12) -> EditMesh:
    v = []
    for i in range(nu):
        th = 2 * math.pi * i / nu
        for j in range(nv):
            ph = 2 * math.pi * j / nv
            r = major + minor * math.cos(ph)
            v.append((r * math.cos(th), r * math.sin(th), minor * math.sin(ph)))
    f = []
    for i in range(nu):
        for j in range(nv):
            i2, j2 = (i + 1) % nu, (j + 1) % nv
            f.append([i * nv + j, i2 * nv + j, i2 * nv + j2, i * nv + j2])
    return EditMesh(v, f)


def from_primitive(kind: str, p: dict) -> EditMesh:
    """The editable twin of one of the six primitives (same size as its parameters)."""
    if kind == "cube":
        return box(p["size"])
    if kind == "sphere":
        return sphere(p["radius"])
    if kind == "cylinder":
        return cylinder(p["radius"], p["height"])
    if kind == "cone":
        return cone(p["radius"], p["height"])
    if kind == "plane":
        return plane(p["size"][0], p["size"][1])
    if kind == "torus":
        return torus(p["major"], p["minor"])
    raise ValueError(f"no editable mesh for kind '{kind}'")


# =========================================================================== selection

MODES = ("vertex", "edge", "face")


class Selection:
    """Selected components of one mesh. items: vertex ids, edge keys (a, b) with a < b, or face ids."""

    def __init__(self, mode="vertex"):
        self.mode = mode
        self.items: set = set()

    def clear(self):
        self.items = set()

    def __len__(self):
        return len(self.items)

    def verts(self, mesh) -> list:
        """Vertex ids touched by the selection (what a transform moves)."""
        if self.mode == "vertex":
            out = set(self.items)
        elif self.mode == "edge":
            out = {i for e in self.items for i in e}
        else:
            out = {i for fi in self.items if fi < len(mesh.faces) for i in mesh.faces[fi]}
        return sorted(i for i in out if 0 <= i < len(mesh.verts))

    def validate(self, mesh):
        """Forget items that no longer exist (after undo or an edit that changed the topology)."""
        nv, nf = len(mesh.verts), len(mesh.faces)
        if self.mode == "vertex":
            self.items = {i for i in self.items if 0 <= i < nv}
        elif self.mode == "edge":
            have = set(mesh.edges())
            self.items = {e for e in self.items if e in have}
        else:
            self.items = {i for i in self.items if 0 <= i < nf}

    def convert(self, mesh, mode):
        """Switch component type, keeping what the old selection implies (like Blender)."""
        if mode == self.mode:
            return
        self.validate(mesh)
        sel = self.items
        new: set = set()
        if self.mode == "vertex":
            if mode == "edge":
                new = {e for e in mesh.edges() if e[0] in sel and e[1] in sel}
            else:
                new = {fi for fi, f in enumerate(mesh.faces) if all(i in sel for i in f)}
        elif self.mode == "edge":
            if mode == "vertex":
                new = {i for e in sel for i in e}
            else:
                new = {fi for fi, f in enumerate(mesh.faces)
                       if all(edge_key(f[k], f[(k + 1) % len(f)]) in sel for k in range(len(f)))}
        else:
            if mode == "vertex":
                new = {i for fi in sel for i in mesh.faces[fi]}
            else:
                new = {edge_key(f[k], f[(k + 1) % len(f)]) for fi in sel for f in [mesh.faces[fi]]
                       for k in range(len(f))}
        self.mode, self.items = mode, new

    def universe(self, mesh) -> set:
        if self.mode == "vertex":
            return set(range(len(mesh.verts)))
        if self.mode == "edge":
            return set(mesh.edges())
        return set(range(len(mesh.faces)))

    def select_all(self, mesh):
        self.items = self.universe(mesh)

    def invert(self, mesh):
        self.items = self.universe(mesh) - self.items

    def centroid_world(self, mesh, xf: Xform):
        ids = self.verts(mesh)
        if not ids:
            return None
        return xf.to_world(mesh.verts[ids]).mean(axis=0)


# =========================================================================== point transforms

def rotate_points(P, pivot, axis, angle):
    """Rodrigues rotation of points P about the line through `pivot` along `axis`."""
    k = np.asarray(axis, dtype=float)
    n = float(np.linalg.norm(k))
    if n < 1e-12:
        return np.asarray(P, dtype=float).copy()
    k = k / n
    p = np.asarray(P, dtype=float) - pivot
    c, s = math.cos(angle), math.sin(angle)
    out = p * c + np.cross(k, p) * s + np.outer(p @ k, k) * (1 - c)
    return out + pivot


def scale_points(P, pivot, factor, axis=None):
    """Scale about `pivot`: uniformly, or only along the direction `axis`."""
    p = np.asarray(P, dtype=float) - pivot
    if axis is None:
        return p * factor + pivot
    k = np.asarray(axis, dtype=float)
    k = k / max(float(np.linalg.norm(k)), 1e-12)
    return p + np.outer(p @ k, k) * (factor - 1.0) + pivot


# =========================================================================== modelling operations

def extrude(mesh: EditMesh, sel: Selection, distance=0.0):
    """Extrude the selected faces (as a region) or edges. The selection becomes the new faces / edges and is
    moved `distance` along its natural direction. Returns a short description. Raises ValueError for vertices."""
    sel.validate(mesh)
    if not sel.items:
        raise ValueError("Nothing selected to extrude")
    if sel.mode == "vertex":
        raise ValueError("Extrude works on edges and faces (switch to edge or face mode)")
    if sel.mode == "face":
        return _extrude_faces(mesh, sel, distance)
    return _extrude_edges(mesh, sel, distance)


def _extrude_faces(mesh, sel, distance):
    chosen = sorted(sel.items)
    chosen_set = set(chosen)
    ef = mesh.edge_faces()
    dup: dict = {}                                          # old vertex -> its copy
    for fi in chosen:
        for i in mesh.faces[fi]:
            if i not in dup:
                dup[i] = len(mesh.verts) + len(dup)
    normals = [mesh.face_normal(fi) for fi in chosen]
    direction = np.mean(normals, axis=0)
    L = float(np.linalg.norm(direction))
    direction = direction / L if L > 1e-9 else normals[0]
    mesh.verts = np.vstack([mesh.verts, mesh.verts[list(dup.keys())]])
    walls, tops = [], []
    for fi in chosen:
        f = mesh.faces[fi]
        tops.append([dup[i] for i in f])
        for k in range(len(f)):
            a, b = f[k], f[(k + 1) % len(f)]
            users = ef[edge_key(a, b)]
            if sum(1 for u in users if u in chosen_set) == 1:        # region boundary
                walls.append([a, b, dup[b], dup[a]])
    keep = [f for fi, f in enumerate(mesh.faces) if fi not in chosen_set]
    mesh.faces = keep + walls + tops
    first_top = len(keep) + len(walls)
    sel.items = set(range(first_top, first_top + len(tops)))
    if distance:
        mesh.verts[list(dup.values())] += direction * distance
    mesh.touch()
    return f"Extruded {len(tops)} face(s)"


def _extrude_edges(mesh, sel, distance):
    chosen = sorted(sel.items)
    ef = mesh.edge_faces()
    dup: dict = {}
    for a, b in chosen:
        for i in (a, b):
            if i not in dup:
                dup[i] = len(mesh.verts) + len(dup)
    dirs: dict = {}
    for a, b in chosen:
        users = ef.get((a, b), [])
        if len(users) >= 2:
            d = np.mean([mesh.face_normal(u) for u in users], axis=0)
        elif users:
            fi = users[0]
            e = mesh.verts[b] - mesh.verts[a]
            n = mesh.face_normal(fi)
            d = np.cross(e, n)                                    # in-plane, pointing away from the face
            if float(d @ (mesh.verts[[a, b]].mean(axis=0) - mesh.face_center(fi))) < 0:
                d = -d
        else:
            d = np.array([0.0, 0.0, 1.0])
        L = float(np.linalg.norm(d))
        d = d / L if L > 1e-9 else np.array([0.0, 0.0, 1.0])
        for i in (a, b):
            dirs.setdefault(i, []).append(d)
    walls = []
    for a, b in chosen:
        users = ef.get((a, b), [])
        ra, rb = a, b                                             # order the wall against the first user's winding
        if users:
            f = mesh.faces[users[0]]
            for k in range(len(f)):
                if f[k] == a and f[(k + 1) % len(f)] == b:
                    break
                if f[k] == b and f[(k + 1) % len(f)] == a:
                    ra, rb = b, a
                    break
        walls.append([rb, ra, dup[ra], dup[rb]])
    mesh.verts = np.vstack([mesh.verts, mesh.verts[list(dup.keys())]])
    start = len(mesh.faces)
    mesh.faces = mesh.faces + walls
    sel.items = {edge_key(dup[a], dup[b]) for a, b in chosen}
    if distance:
        for old, new in dup.items():
            d = np.mean(dirs[old], axis=0)
            L = float(np.linalg.norm(d))
            mesh.verts[new] += (d / L if L > 1e-9 else d) * distance
    mesh.touch()
    return f"Extruded {len(chosen)} edge(s) ({len(mesh.faces) - start} new faces)"


def delete_selected(mesh: EditMesh, sel: Selection):
    """Delete the selected components and every face that used them; unused vertices go too."""
    sel.validate(mesh)
    if not sel.items:
        raise ValueError("Nothing selected to delete")
    if sel.mode == "face":
        dead = set(sel.items)
    elif sel.mode == "vertex":
        dead = {fi for fi, f in enumerate(mesh.faces) if any(i in sel.items for i in f)}
    else:
        dead = {fi for fi, f in enumerate(mesh.faces)
                if any(edge_key(f[k], f[(k + 1) % len(f)]) in sel.items for k in range(len(f)))}
    mesh.faces = [f for fi, f in enumerate(mesh.faces) if fi not in dead]
    mesh.remove_unused_vertices()
    sel.clear()
    return f"Deleted {len(dead)} face(s)"


def flip_normals(mesh: EditMesh):
    mesh.faces = [list(reversed(f)) for f in mesh.faces]
    mesh.touch()


# =========================================================================== picking

def pick_vertex(xy, ok, mx, my, tol=12.0):
    """Index of the projected vertex nearest the mouse (within tol px), else None."""
    if len(xy) == 0:
        return None
    d = np.hypot(xy[:, 0] - mx, xy[:, 1] - my)
    d = np.where(ok, d, np.inf)
    i = int(np.argmin(d))
    return i if d[i] <= tol else None


def _seg_dist(p, a, b):
    ab = b - a
    L2 = float(ab @ ab)
    t = 0.0 if L2 < 1e-12 else max(0.0, min(1.0, float((p - a) @ ab) / L2))
    return float(np.linalg.norm(p - (a + t * ab)))


def pick_edge(mesh: EditMesh, xy, ok, mx, my, tol=8.0):
    p = np.array([mx, my], dtype=float)
    best, best_d = None, tol
    for a, b in mesh.edges():
        if ok[a] and ok[b]:
            d = _seg_dist(p, xy[a], xy[b])
            if d < best_d:
                best, best_d = (a, b), d
    return best


def pick_face(mesh: EditMesh, xf: Xform, ray_o, ray_d):
    """Nearest face under a world-space ray (cast in local space), or None."""
    if not mesh.faces:
        return None
    pts, tris, owner = triangulate(mesh.verts, mesh.faces)
    if len(tris) == 0:
        return None
    o = xf.to_local(ray_o)
    d = (np.asarray(ray_d, dtype=float) @ xf.R) / xf.scale          # direction, not a point: no translation
    t = ray_triangles(o, d, pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]])
    i = int(np.argmin(t))
    return int(owner[i]) if np.isfinite(t[i]) else None


def box_select(mesh: EditMesh, mode, xy, ok, rect) -> set:
    """Components wholly inside the screen rectangle (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = rect
    lo_x, hi_x, lo_y, hi_y = min(x0, x1), max(x0, x1), min(y0, y1), max(y0, y1)
    inside = ok & (xy[:, 0] >= lo_x) & (xy[:, 0] <= hi_x) & (xy[:, 1] >= lo_y) & (xy[:, 1] <= hi_y)
    if mode == "vertex":
        return {int(i) for i in np.nonzero(inside)[0]}
    if mode == "edge":
        return {e for e in mesh.edges() if inside[e[0]] and inside[e[1]]}
    return {fi for fi, f in enumerate(mesh.faces) if all(inside[i] for i in f)}
