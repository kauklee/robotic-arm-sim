"""OpenGL 3.3 core renderer built on pyglet's ShaderProgram (works on Windows/Linux/macOS).

NOT run in the development sandbox (no pyglet / display there): see README "Not verified here".
All matrices are numpy row-major with column vectors; they are uploaded column-major.
"""
from __future__ import annotations

import math

import numpy as np
import pyglet
from pyglet import gl
from pyglet.graphics.shader import Shader, ShaderProgram

from ..core import meshgeom, modifiers, shapes
from ..core.gizmo import AXIS_COLORS
from ..core.mathutil import quat_to_matrix, trs_matrix

VERT = """#version 330 core
in vec3 position;
in vec3 normal;
uniform mat4 mvp;
uniform mat4 nmat;
out vec3 n_world;
void main() {
    n_world = normalize((nmat * vec4(normal, 0.0)).xyz);
    gl_Position = mvp * vec4(position, 1.0);
}
"""

FRAG = """#version 330 core
in vec3 n_world;
uniform vec4 color;
uniform vec3 light_dir;
uniform int lit;
out vec4 frag;
void main() {
    if (lit == 0) { frag = color; return; }
    vec3 n = normalize(n_world);
    if (!gl_FrontFacing) n = -n;
    float d = max(dot(n, normalize(light_dir)), 0.0);
    float hemi = 0.5 + 0.5 * n.z;
    float k = 0.30 + 0.45 * hemi * 0.6 + 0.55 * d;
    frag = vec4(color.rgb * min(k, 1.2), color.a);
}
"""


def _mat4(M: np.ndarray) -> tuple:
    """Flat 16-float tuple, column-major. (pyglet's Mat4 type differs between 2.x versions.)"""
    return tuple(float(x) for x in np.asarray(M, dtype=float).flatten("F"))


class Renderer:
    def __init__(self):
        self.program = ShaderProgram(Shader(VERT, "vertex"), Shader(FRAG, "fragment"))
        self._tri = {}      # mesh key -> indexed vertex list (triangles)
        self._edge = {}     # mesh key -> indexed vertex list (edges)
        self._meshes = {}   # object id -> (signature, triangle list or None, edge list or None): evaluated meshes
        self._seen = set()
        self._line = self._make_line()
        self._grid = self._make_grid()
        self.light_dir = (0.4, -0.5, 0.8)
        self._paint_ver = None       # paint strokes: version of what is uploaded
        self._paint_lists = []       # [(vertex list, colour)]
        self._path_slots = {}        # tool path previews: slot -> (key, [(vertex list, colour)])

    # ---------------------------------------------------------------- meshes
    def _make_line(self):
        pos = (0.0, 0.0, 0.0, 1.0, 0.0, 0.0)
        return self.program.vertex_list_indexed(2, gl.GL_LINES, (0, 1), position=("f", pos),
                                                normal=("f", (0.0, 0.0, 1.0) * 2))

    def _make_grid(self, half=20):
        pos, idx = [], []
        for i in range(-half, half + 1):
            for a, b in (((i, -half), (i, half)), ((-half, i), (half, i))):
                k = len(pos) // 3
                pos += [a[0], a[1], 0.0, b[0], b[1], 0.0]
                idx += [k, k + 1]
        n = len(pos) // 3
        return self.program.vertex_list_indexed(n, gl.GL_LINES, idx, position=("f", pos),
                                                normal=("f", (0.0, 0.0, 1.0) * n))

    def _lists(self, key):
        if key not in self._tri:
            pos, nor, idx, edges = shapes.unit_mesh(*key)
            n = len(pos)
            self._tri[key] = self.program.vertex_list_indexed(
                n, gl.GL_TRIANGLES, idx.tolist(), position=("f", pos.flatten().tolist()),
                normal=("f", nor.flatten().tolist()))
            self._edge[key] = self.program.vertex_list_indexed(
                n, gl.GL_LINES, edges.tolist(), position=("f", pos.flatten().tolist()),
                normal=("f", nor.flatten().tolist()))
        return self._tri[key], self._edge[key]

    def _mesh_lists(self, scene, obj):
        """Flat-shaded triangle list + outline list of an editable / modified mesh, rebuilt only when it changed."""
        sig = modifiers.signature(scene, obj)
        self._seen.add(obj.id)
        hit = self._meshes.get(obj.id)
        if hit is not None and hit[0] == sig:
            return hit[1], hit[2]
        if hit is not None:
            for vl in hit[1:]:
                if vl is not None:
                    vl.delete()
        res = modifiers.evaluate_cached(scene, obj)
        pts, tris = meshgeom.triangles(scene, obj)
        tri_vl = edge_vl = None
        if len(tris):
            A, B, C = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
            n = np.cross(B - A, C - A)
            L = np.linalg.norm(n, axis=1, keepdims=True)
            n = np.where(L > 1e-12, n / np.where(L > 1e-12, L, 1.0), np.array([0.0, 0.0, 1.0]))
            pos = np.stack([A, B, C], axis=1).reshape(-1, 3)
            nor = np.repeat(n, 3, axis=0)
            tri_vl = self.program.vertex_list(len(pos), gl.GL_TRIANGLES, position=("f", pos.flatten().tolist()),
                                              normal=("f", nor.flatten().tolist()))
        edges = set()
        for f in res.faces:
            for k in range(len(f)):
                a, b = f[k], f[(k + 1) % len(f)]
                edges.add((a, b) if a < b else (b, a))
        if edges:
            e = np.array(sorted(edges))
            pos = res.verts[e.reshape(-1)]
            edge_vl = self.program.vertex_list(len(pos), gl.GL_LINES, position=("f", pos.flatten().tolist()),
                                               normal=("f", (0.0, 0.0, 1.0) * len(pos)))
        self._meshes[obj.id] = (sig, tri_vl, edge_vl)
        return tri_vl, edge_vl

    def _purge_meshes(self):
        for oid in [k for k in self._meshes if k not in self._seen]:
            for vl in self._meshes.pop(oid)[1:]:
                if vl is not None:
                    vl.delete()

    # ----------------------------------------------------------------- frame
    def begin(self, camera, width, height):
        self._seen = set()
        gl.glViewport(0, 0, int(width), int(height))
        gl.glClearColor(0.12, 0.13, 0.16, 1.0)
        gl.glClear(gl.GL_COLOR_BUFFER_BIT | gl.GL_DEPTH_BUFFER_BIT)
        gl.glEnable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_CULL_FACE)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA, gl.GL_ONE_MINUS_SRC_ALPHA)
        self.vp = camera.proj(width / max(height, 1)) @ camera.view()
        self.program.use()
        self.program["light_dir"] = self.light_dir

    def end(self):
        self._purge_meshes()
        self.program.stop()
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glDisable(gl.GL_BLEND)

    def _set(self, model, color, lit):
        self.program["mvp"] = _mat4(self.vp @ model)
        nm = np.eye(4)
        if lit:                              # normals only matter for lit meshes
            nm[:3, :3] = np.linalg.pinv(model[:3, :3]).T   # pinv: never raises on degenerate scale
        self.program["nmat"] = _mat4(nm)
        self.program["color"] = tuple(float(c) for c in color)
        self.program["lit"] = 1 if lit else 0

    # ---------------------------------------------------------------- drawing
    def draw_grid(self, ground_z=0.0):
        M = np.eye(4)
        M[2, 3] = ground_z
        self._set(M, (0.30, 0.32, 0.38, 1.0), False)
        self._grid.draw(gl.GL_LINES)

    def draw_segment(self, a, b, color, width=1.0):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            return
        # The unit line runs along local +X, so column 0 is the segment itself; the other two
        # columns just complete an orthonormal basis (keeps the matrix invertible for any direction).
        ex = d / L
        helper = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        ey = np.cross(helper, ex)
        ey /= np.linalg.norm(ey)
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = d, ey, np.cross(ex, ey), a
        self._set(M, color, False)
        self._line.draw(gl.GL_LINES)     # width is always 1 px: wider lines are invalid in core profiles

    def draw_axes(self, pos, R, size, alpha=1.0):
        for i, col in enumerate(((1, 0.25, 0.25), (0.3, 0.9, 0.3), (0.35, 0.5, 1.0))):
            self.draw_segment(pos, pos + R[:, i] * size, (*col, alpha), 2.0)

    # ------------------------------------------------------------ thick gizmo parts
    def draw_rod(self, a, b, color, thick):
        """A thin box from a to b (constant world thickness): a line you can actually see."""
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        d = b - a
        L = float(np.linalg.norm(d))
        if L < 1e-9:
            return
        ex = d / L
        helper = np.array([0.0, 0.0, 1.0]) if abs(ex[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
        ey = np.cross(helper, ex)
        ey /= np.linalg.norm(ey)
        M = np.eye(4)
        M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = d, ey * thick, np.cross(ex, ey) * thick, (a + b) / 2
        tri, _ = self._lists(("cube", 0.0))
        self._set(M, color, False)
        tri.draw(gl.GL_TRIANGLES)

    # ------------------------------------------------------------------ painting
    def _flat_list(self, pos):
        n = len(pos) // 3
        return self.program.vertex_list(n, gl.GL_TRIANGLES, position=("f", pos), normal=("f", (0.0, 0.0, 1.0) * n))

    def update_paint(self, version, strokes):
        """Upload the paint strokes (flat quads on the canvas) when they changed. One vertex list per colour."""
        if version == self._paint_ver:
            return
        self._paint_ver = version
        for vl, _ in self._paint_lists:
            vl.delete()
        self._paint_lists = []
        by_color = {}
        for st in strokes:
            if st.points:
                by_color.setdefault(tuple(st.color), []).append(st)
        for color, group in by_color.items():
            pos = []

            def quad(a, b, c, d):
                for v in (a, b, c, a, c, d):
                    pos.extend(v)

            for st in group:
                hw = st.width / 2.0
                pts = st.points
                for p in pts:                                   # a square dab at every point fills the joints
                    quad((p[0] - hw, p[1] - hw, p[2]), (p[0] + hw, p[1] - hw, p[2]),
                         (p[0] + hw, p[1] + hw, p[2]), (p[0] - hw, p[1] + hw, p[2]))
                for a, b in zip(pts, pts[1:]):                  # and a quad along each piece
                    dx, dy = b[0] - a[0], b[1] - a[1]
                    L = math.hypot(dx, dy)
                    if L < 1e-9:
                        continue
                    nx, ny = -dy / L * hw, dx / L * hw
                    quad((a[0] + nx, a[1] + ny, a[2]), (b[0] + nx, b[1] + ny, b[2]),
                         (b[0] - nx, b[1] - ny, b[2]), (a[0] - nx, a[1] - ny, a[2]))
            if pos:
                self._paint_lists.append((self._flat_list(pos), color))

    def draw_paint(self):
        for vl, color in self._paint_lists:
            self._set(np.eye(4), color, False)
            vl.draw(gl.GL_TRIANGLES)

    PATH_COLORS = {"path": ((0.65, 0.68, 0.8, 0.55), (1.0, 0.85, 0.2, 1.0)),      # (travel, painted)
                   "draft": ((0.45, 0.8, 0.8, 0.45), (0.3, 1.0, 0.9, 1.0))}

    def set_path(self, key, path, slot="path"):
        """Upload a tool path preview (painted pieces and travel pieces as lines) when `key` changed.
        `path` may be a ToolPath or a function returning one (only called when the key changed).
        Slots keep several previews apart: "path" = the selected path, "draft" = the drawing being made."""
        cur = self._path_slots.get(slot)
        if cur is not None and cur[0] == key:
            return
        if cur is not None:
            for vl, _ in cur[1]:
                vl.delete()
        lists = []
        self._path_slots[slot] = (key, lists)
        path = path() if callable(path) else path
        if path is None or len(path.points) < 2:
            return
        painted, travel = [], []
        for a, b, on in zip(path.points, path.points[1:], path.paint[1:]):
            (painted if on else travel).extend([*a, *b])
        travel_col, painted_col = self.PATH_COLORS.get(slot, self.PATH_COLORS["path"])
        for pos, color in ((travel, travel_col), (painted, painted_col)):
            if pos:
                n = len(pos) // 3
                vl = self.program.vertex_list(n, gl.GL_LINES, position=("f", pos),
                                              normal=("f", (0.0, 0.0, 1.0) * n))
                lists.append((vl, color))

    def draw_path(self, slot="path"):
        for vl, color in self._path_slots.get(slot, (None, []))[1]:
            self._set(np.eye(4), color, False)
            vl.draw(gl.GL_LINES)

    def draw_loop(self, points, color):
        """A closed outline through 3D points (e.g. the edge of the 2D drawing canvas)."""
        for i, p in enumerate(points):
            self.draw_segment(p, points[(i + 1) % len(points)], color)

    def draw_tool_tip(self, tip, canvas_z, painting, color):
        """Crosshair at the nozzle tip; while painting also the spray line down to the canvas."""
        col = tuple(color) if painting else (1.0, 0.95, 0.3, 1.0)
        for axis in np.eye(3):
            self.draw_segment(tip - axis * 0.06, tip + axis * 0.06, col)
        if painting and canvas_z is not None and tip[2] > canvas_z:
            self.draw_segment(tip, np.array([tip[0], tip[1], canvas_z]), (*col[:3], 0.7))

    def draw_world_axes(self, length=2.0):
        gl.glDisable(gl.GL_DEPTH_TEST)
        for i, col in enumerate(AXIS_COLORS):
            tip = np.zeros(3)
            tip[i] = length
            self.draw_rod(np.zeros(3), tip, (*col, 0.9), length * 0.006)
        gl.glEnable(gl.GL_DEPTH_TEST)

    def draw_gizmo(self, origin, R, length, active=True, hover=None, parts=("move", "ring")):
        """Three move arrows + three rotation rings in the frame R (columns = axis directions).

        Drawn on top of the scene. `hover` is ("move"|"ring", axis) to highlight. Inactive gizmos are dimmed.
        """
        gl.glDisable(gl.GL_DEPTH_TEST)
        alpha = 1.0 if active else 0.4
        origin = np.asarray(origin, dtype=float)
        for i, base in enumerate(AXIS_COLORS):
            axis = R[:, i]
            for kind in parts:
                hot = active and hover == (kind, i)
                col = tuple(c + (1.0 - c) * 0.65 for c in base) if hot else base
                if kind == "move":
                    tip = origin + axis * length
                    head = length * 0.16
                    self.draw_rod(origin, tip - axis * head, (*col, alpha), length * (0.022 if hot else 0.012))
                    r = length * (0.07 if hot else 0.055)
                    M = np.eye(4)             # cone: local +Z = apex direction, base at -Z
                    M[:3, 0], M[:3, 1] = R[:, (i + 1) % 3] * r, R[:, (i + 2) % 3] * r
                    M[:3, 2], M[:3, 3] = axis * head, tip - axis * head / 2
                    self._set(M, (*col, alpha), False)
                    self._lists(("cone", 0.0))[0].draw(gl.GL_TRIANGLES)
                else:
                    rad = length * 0.75
                    M = np.eye(4)             # torus mesh lies in local XY; its normal (+Z) is the axis
                    M[:3, 0], M[:3, 1] = R[:, (i + 1) % 3] * rad, R[:, (i + 2) % 3] * rad
                    M[:3, 2], M[:3, 3] = axis * rad, origin
                    self._set(M, (*col, alpha * (0.95 if hot else 0.8)), False)
                    self._lists(("torus", 0.04 if hot else 0.02))[0].draw(gl.GL_TRIANGLES)
        gl.glEnable(gl.GL_DEPTH_TEST)

    def draw_shape(self, scene, obj, selected=False, show_hidden=False, wire_only=False):
        """wire_only draws just the outline (a Boolean operand that is hidden)."""
        pos, q, s = scene.world(obj)
        if meshgeom.uses_mesh(obj):
            tri, edge = self._mesh_lists(scene, obj)
            M = trs_matrix(pos, q, s)
        else:
            d = shapes.dims(obj.kind, obj.params, s)
            key, size = shapes.mesh_key_and_scale(obj.kind, d)
            tri, edge = self._lists(key)
            M = trs_matrix(pos, q, size)
        mode = obj.display
        col = list(obj.color)
        if wire_only:
            if edge is not None:
                self._set(M, (1.0, 0.85, 0.2, 1.0) if selected else (0.75, 0.78, 0.85, 0.8), False)
                edge.draw(gl.GL_LINES)
            return
        if not obj.render:
            if not show_hidden or edge is None:
                return
            self._set(M, (0.6, 0.6, 0.6, 0.5), False)
            edge.draw(gl.GL_LINES)
            return
        if mode in ("solid", "solid+wire") and tri is not None:
            self._set(M, (*col, 1.0), True)
            tri.draw(gl.GL_TRIANGLES)
        if (mode in ("wire", "solid+wire") or selected) and edge is not None:
            wc = (1.0, 0.85, 0.2, 1.0) if selected else (0.05, 0.05, 0.08, 1.0)
            self._set(M, wc, False)
            edge.draw(gl.GL_LINES)

    def draw_empty(self, scene, obj, selected=False):
        pos, q, _ = scene.world(obj)
        R = quat_to_matrix(q)
        self.draw_axes(pos, R, 0.7 if selected else 0.5)
