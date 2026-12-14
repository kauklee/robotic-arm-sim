"""pyglet window + Dear ImGui Bundle frame loop + mouse / keyboard handling.

NOT run in the development sandbox (pyglet / imgui_bundle / a display are missing there).
If the first launch fails, check: create_renderer(), process_inputs(), the GL 3.3 core request.
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np

from ..core import gizmo, meshgeom, modifiers
from ..core import mesh as meshlib
from ..core.arm_paint import PAINT_COLORS
from ..core.mathutil import quat_to_matrix

# gizmo handles each edit tool shows: "move" = arrows (scale handles for the Scale tool), "ring" = rotation rings
TOOL_PARTS = {"select": (), "move": ("move",), "rotate": ("ring",), "scale": ("move",),
              "transform": ("move", "ring")}
TOOL_HINTS = {
    "select": "click = select | Ctrl+click = add | drag (vertex / edge / face) = box select",
    "move": "drag object or arrow = move | Shift+drag = vertical",
    "rotate": "ring = rotate about axis | drag object = free rotate",
    "scale": "arrow = scale along axis | drag object / wheel = uniform scale",
    "transform": "drag = move | wheel = resize | wheel-press = rotate | arrows / rings = per axis",
}

SETUP_HELP = """Physics Sandbox needs pyglet and imgui-bundle:

    pip install -r requirements.txt
"""


def _imports():
    try:
        import pyglet
        from imgui_bundle import imgui
    except ImportError as e:                       # pragma: no cover
        raise SystemExit(f"{SETUP_HELP}\n({e})")
    return pyglet, imgui


class App:
    def __init__(self, scene_path=None):
        pyglet, imgui = _imports()
        self.pyglet, self.imgui = pyglet, imgui
        from ..session import Session
        from .panels import Panels
        from .renderer import Renderer

        self.session = Session()
        s = self.session
        if scene_path and os.path.exists(scene_path):
            s.load(scene_path)
        else:
            s.load_demo("Universal joint (gimbal)")

        config = pyglet.gl.Config(major_version=3, minor_version=3, forward_compatible=True,
                                  depth_size=24, double_buffer=True, sample_buffers=1, samples=4)
        try:
            self.window = pyglet.window.Window(1400, 850, "Physics Sandbox", resizable=True,
                                               config=config, vsync=True)
        except pyglet.window.NoSuchConfigException:
            config = pyglet.gl.Config(major_version=3, minor_version=3, forward_compatible=True,
                                      depth_size=24, double_buffer=True)
            self.window = pyglet.window.Window(1400, 850, "Physics Sandbox", resizable=True,
                                               config=config, vsync=True)
        imgui.create_context()
        imgui.get_io().config_flags |= imgui.ConfigFlags_.docking_enable
        from imgui_bundle.python_backends.pyglet_backend import create_renderer
        self.impl = create_renderer(self.window)
        self.renderer = Renderer()
        self.panels = Panels(s)
        from .filedialog_ui import FileDialogUI
        self.file_dialog = FileDialogUI()
        self._caption = ""
        self.drag = None           # free move on the ground plane
        self.axmove = None          # move along a gizmo arrow
        self.rot = None             # rotate (ring / wheel-press)
        self.hover = None           # gizmo handle under the mouse
        self.press = None
        self.cdrag = None           # drag of selected vertices / edges / faces (edit mode)
        self.band = None            # rubber-band box select in a component mode
        self.uscale = None          # drag-to-scale of the Scale tool
        self.keys = pyglet.window.key.KeyStateHandler()
        self.window.push_handlers(self.keys)
        self.window.push_handlers(self)
        pyglet.clock.schedule_interval(self._tick, 1 / 120.0)

    # ------------------------------------------------------------ commands
    def request_close(self):
        self.window.close()

    def open_dialog(self):
        """File > Open...: browse for a scene file (warns first if the current scene has unsaved edits)."""
        s = self.session
        self.file_dialog.open("open", s.last_dir, "", on_accept=s.load, warn_unsaved=s.dirty)

    def save_as_dialog(self):
        """File > Save As...: pick a folder and a (new) file name."""
        s = self.session
        self.file_dialog.open("save", s.last_dir, s.file_name, on_accept=s.save)

    def save_dialog(self):
        """File > Save: write to the current file, or ask for a name if the scene has none yet."""
        s = self.session
        if s.has_path:
            try:
                s.save()
            except Exception as e:                        # noqa: BLE001 - show any I/O error
                s.log(f"Save failed: {e}")
                self.save_as_dialog()                     # let the user pick another place
        else:
            self.save_as_dialog()

    # --------------------------------------------------------------- frame
    def _tick(self, dt):
        self.session.update(dt)

    def on_draw(self):
        imgui, s = self.imgui, self.session
        w, h = self.window.get_size()
        fw, fh = self.window.get_framebuffer_size()
        self._draw_scene(fw, fh, w, h)
        if hasattr(self.impl, "process_inputs"):
            self.impl.process_inputs()
        imgui.new_frame()
        self.panels.draw(self)
        # one undo step per finished gesture: wait while the mouse is down or a widget is being edited
        s.commit_history(self.press is not None or imgui.is_any_item_active()
                         or any(imgui.is_mouse_down(i) for i in range(3)))
        self._draw_labels(w, h)
        self.file_dialog.draw((w, h))
        self._overlay(w, h)
        title = s.window_title()
        if title != self._caption:
            self._caption = title
            self.window.set_caption(title)
        imgui.render()
        self.impl.render(imgui.get_draw_data())

    def _draw_scene(self, fw, fh, w, h):
        s, r = self.session, self.renderer
        r.begin(s.camera, fw, fh)
        sc = s.scene
        r.draw_grid(sc.ground_z if sc.ground_enabled else 0.0)
        sel = set(s.selection)
        hidden_ops = modifiers.hidden_operands(sc)          # Boolean operands are drawn as outlines only
        for o in sc.all_objects():
            if o.is_shape:
                r.draw_shape(sc, o, o in sel, self.panels.show_hidden, o.id in hidden_ops)
            elif o.kind == "empty":
                r.draw_empty(sc, o, o in sel)
            elif o.kind == "group" and o in sel:
                r.draw_empty(sc, o, True)
        self._draw_constraints(r)
        self._draw_painting(r)
        if s.show_world_axes:
            r.draw_world_axes(2.0)
        gs = self._gizmo_state()
        if gs is not None:
            origin, R, parts, interactive = gs
            L = gizmo.screen_length(s.camera, origin, h)
            if parts:
                r.draw_gizmo(origin, R, L, True, self.active_handle, parts)
            else:                                           # Simulation mode / Select tool: just the local axes
                r.draw_axes(origin, R, L, 1.0 if interactive else 0.5)
        r.end()

    def _draw_painting(self, r):
        """Paint on the canvas, the selected tool path, and the nozzle tip marker (painting example only)."""
        s, pt = self.session, self.session.painter
        if pt is None:
            return
        r.update_paint(pt.strokes_version, pt.strokes)
        r.draw_paint()
        lib = pt.library
        if self.panels.painter_panel.show_path:
            r.set_path((lib.version, lib.selected), lib.current)
            r.draw_path()
        panel = self.panels.painter_panel
        if panel.create_open:                       # Create Path dialog: where the 2D canvas sits in 3D, and the draft
            pd = pt.get_drawing(s.scene)
            pl = pd.placement
            r.draw_loop(pl.corners(), (0.3, 0.9, 0.9, 1.0))
            r.draw_loop(pl.corners(pl.z + pl.lift), (0.3, 0.9, 0.9, 0.35))
            r.set_path(("draft", pd.version, pl.key()), pd.preview_path, slot="draft")
            r.draw_path("draft")
        if pt.tip is not None:
            r.draw_tool_tip(pt.tip, pt.canvas_top(s.scene), pt.paint_on, PAINT_COLORS.get(pt.color_name, PAINT_COLORS["Red"]))

    def _draw_constraints(self, r):
        """Link lines from each constraint empty to its two objects."""
        sc = self.session.scene
        for o in sc.all_objects():
            c = o.constraint
            if c is None:
                continue
            p = sc.world(o)[0]
            for oid in (c.object1, c.object2):
                t = sc.get(oid) if oid is not None else None
                if t is not None:
                    r.draw_segment(p, sc.world(t)[0], (1.0, 0.5, 0.8, 0.8), 1.0)

    def _overlay(self, w, h):
        imgui, s = self.imgui, self.session
        imgui.set_next_window_pos((10, h - 28))
        imgui.begin("##hint", None, imgui.WindowFlags_.no_decoration | imgui.WindowFlags_.no_background
                    | imgui.WindowFlags_.no_inputs | imgui.WindowFlags_.always_auto_resize)
        if s.can_edit:
            imgui.text_disabled(f"EDIT MODE | {TOOL_HINTS[s.edit_tool]} | RMB orbit | Ctrl+wheel zoom | "
                                "Ctrl+Z undo | Tab = simulation")
        else:
            imgui.text_disabled("SIMULATION MODE | Space play / pause | R reset | RMB orbit | Ctrl+wheel zoom | "
                                "Tab = edit mode")
        imgui.end()
        self._draw_band()

    def _screen_pt(self, p):
        return self.imgui.ImVec2(float(p[0]), float(p[1]))

    def _draw_band(self):
        """The rubber-band rectangle of a box select."""
        b = self.band
        if b is None or not b.get("moved"):
            return
        imgui = self.imgui
        h = self.window.get_size()[1]
        dl = imgui.get_foreground_draw_list()
        a, c = self._screen_pt((b["x0"], h - b["y0"])), self._screen_pt((b["x1"], h - b["y1"]))
        dl.add_rect_filled(a, c, imgui.get_color_u32(imgui.ImVec4(1.0, 0.8, 0.2, 0.12)))
        dl.add_rect(a, c, imgui.get_color_u32(imgui.ImVec4(1.0, 0.8, 0.2, 0.9)))

    def _draw_component_overlay(self, w, h):
        """Vertices / edges / faces of the mesh being edited, drawn over the scene (selected ones in orange)."""
        s = self.session
        o = s.comp_object() if (s.can_edit and s.select_mode != "object") else None
        if o is None:
            return
        imgui = self.imgui
        mesh, mode, sel = o.mesh, s.select_mode, s.comp.items
        xy, ok = self._project_mesh(o, w, h)
        dl = imgui.get_background_draw_list()

        def col(r, g, b, a=1.0):
            return imgui.get_color_u32(imgui.ImVec4(r, g, b, a))

        face_edges = set()
        if mode == "face":
            for fi in sel:
                f = mesh.faces[fi]
                if not all(ok[i] for i in f):
                    continue
                c = np.mean(xy[f], axis=0)
                for k in range(len(f)):
                    dl.add_triangle_filled(self._screen_pt(xy[f[k]]), self._screen_pt(xy[f[(k + 1) % len(f)]]),
                                           self._screen_pt(c), col(1.0, 0.6, 0.1, 0.35))
                    face_edges.add(meshlib.edge_key(f[k], f[(k + 1) % len(f)]))
        for e in mesh.edges():
            a, b = e
            if not (ok[a] and ok[b]):
                continue
            hot = ((mode == "edge" and e in sel) or (mode == "vertex" and a in sel and b in sel)
                   or (mode == "face" and e in face_edges))
            dl.add_line(self._screen_pt(xy[a]), self._screen_pt(xy[b]),
                        col(1.0, 0.6, 0.1) if hot else col(0.55, 0.8, 1.0, 0.85), 2.5 if hot else 1.0)
        if mode == "vertex":
            for i in range(len(mesh.verts)):
                if ok[i]:
                    dl.add_circle_filled(self._screen_pt(xy[i]), 4.5 if i in sel else 3.0,
                                         col(1.0, 0.6, 0.1) if i in sel else col(0.9, 0.95, 1.0, 0.9))

    def _draw_labels(self, w, h):
        """X / Y / Z letters at the axis tips: the world axes, then the selected object's own (x y z) gizmo."""
        imgui, s = self.imgui, self.session
        dl = imgui.get_background_draw_list()

        def put(p, text, col, alpha):
            sx, sy, ok = s.camera.project(p, w, h)
            if ok:
                dl.add_text(imgui.ImVec2(sx + 5, sy - 8),
                            imgui.get_color_u32(imgui.ImVec4(col[0], col[1], col[2], alpha)), text)

        if s.show_world_axes:
            for i, col in enumerate(gizmo.AXIS_COLORS):
                p = np.zeros(3)
                p[i] = 2.15
                put(p, "XYZ"[i], col, 0.9)
        self._draw_component_overlay(w, h)
        gs = self._gizmo_state()
        if gs is None:
            return
        origin, R, parts, interactive = gs
        L = gizmo.screen_length(s.camera, origin, h)
        alpha = 1.0 if interactive else 0.5
        for i, col in enumerate(gizmo.AXIS_COLORS):
            put(origin + R[:, i] * L * 1.12, "xyz"[i], col, alpha)

    # --------------------------------------------------------------- input
    def _mouse_free(self):
        return not (self.file_dialog.is_open or self.imgui.get_io().want_capture_mouse)

    def _editable(self):
        """Mouse editing needs Edit mode, a selection and a stopped (reset) simulation."""
        s = self.session
        return s.can_edit and s.world is None and s.primary is not None

    def _component_mode(self):
        """True while vertices / edges / faces of the primary mesh are being edited."""
        s = self.session
        return s.can_edit and s.select_mode != "object" and s.comp_object() is not None

    def _frame(self):
        s = self.session
        if self._component_mode():
            c = s.comp_centroid()
            if c is not None:
                return c, quat_to_matrix(s.scene.world(s.comp_object())[1])
        return gizmo.frame(s.scene, s.primary, s.gizmo_space)

    def _gizmo_state(self):
        """(origin, R, handle parts, interactive) of what the gizmo shows now, or None."""
        s = self.session
        if s.primary is None or not s.show_local_gizmo:
            return None
        if self._component_mode() and s.comp_centroid() is None:
            return None
        origin, R = self._frame()
        if not s.can_edit or s.world is not None:            # Simulation mode: look, don't touch
            return origin, R, (), False
        parts = TOOL_PARTS[s.edit_tool]
        return origin, R, parts, bool(parts)

    def _handle_at(self, x, y):
        """Gizmo handle under the mouse: ("move"|"ring", axis_index) or None."""
        if not self._editable():
            return None
        gs = self._gizmo_state()
        if gs is None or not gs[2]:
            return None
        origin, R, parts, _ = gs
        w, h = self.window.get_size()
        L = gizmo.screen_length(self.session.camera, origin, h)
        return gizmo.pick_handle(self.session.camera, origin, R, L, x, h - y, w, h, parts=parts)

    def _over_selection(self, x, y):
        if self._component_mode():
            c = self.session.comp_centroid()
            if c is None:
                return False
            w, h = self.window.get_size()
            cx, cy, ok = self.session.camera.project(c, w, h)
            return ok and math.hypot(x - cx, (h - y) - cy) < 40
        o = self._pick(x, y)
        return o is not None and any(o is a or a in o.ancestors() for a in self.session.selection)

    @property
    def active_handle(self):
        """Handle to highlight: the one being dragged, else the one under the mouse."""
        if self.axmove is not None:
            return ("move", self.axmove["axis_i"])
        if self.cdrag is not None:
            return ("ring" if self.cdrag["mode"] == "rotate" else "move", self.cdrag["i"])
        if self.rot is not None and self.rot["axis_i"] is not None:
            return ("ring", self.rot["axis_i"])
        return self.hover

    def on_mouse_motion(self, x, y, dx, dy):
        self.hover = self._handle_at(x, y) if self._mouse_free() else None

    def on_mouse_press(self, x, y, button, modifiers):
        if not self._mouse_free():
            return
        mouse, key = self.pyglet.window.mouse, self.pyglet.window.key
        s = self.session
        self.press = (x, y, button, modifiers)
        self.drag = self.axmove = self.rot = self.cdrag = self.band = self.uscale = None
        ctrl = bool(modifiers & key.MOD_CTRL)
        if button == mouse.LEFT:
            if not s.can_edit:                      # Simulation mode: clicking only selects (on release)
                return
            comp = self._component_mode()
            hd = self._handle_at(x, y)
            if hd is not None:                      # grabbed an arrow (move / scale) or a ring (rotate)
                if comp:
                    self._begin_comp_drag(x, y, hd)
                elif hd[0] == "move":
                    self._begin_axis_move(x, y, hd[1])
                else:
                    self._begin_rotate(x, y, hd[1])
                return
            if comp:                                # vertex / edge / face editing: click or rubber-band select
                self.band = {"x0": x, "y0": y, "x1": x, "y1": y, "moved": False}
                return
            o = self._pick(x, y)
            if o is None or s.world is not None:
                return
            tool = s.edit_tool
            if tool == "select":
                return                              # the click is handled on release
            if o not in s.selection and not ctrl:
                s.select(o)
            if tool in ("move", "transform"):
                self._begin_plane_move(x, y, o)
            elif tool == "rotate":
                self._begin_rotate(x, y, None)
            elif tool == "scale":
                self.uscale = {"y": y}
        elif button == mouse.MIDDLE and self._editable() and not self._component_mode() \
                and s.edit_tool in ("rotate", "transform"):
            hd = self._handle_at(x, y)
            if hd is not None:                      # wheel-press on a handle: rotate about that axis
                self._begin_rotate(x, y, hd[1])
            elif self._over_selection(x, y):        # wheel-press on the object: free rotate
                self._begin_rotate(x, y, None)      # (anywhere else the wheel-press pans the camera)

    def on_mouse_release(self, x, y, button, modifiers):
        mouse, key = self.pyglet.window.mouse, self.pyglet.window.key
        ctrl = bool(modifiers & key.MOD_CTRL)
        busy = any(v is not None for v in (self.axmove, self.rot, self.cdrag, self.uscale))
        moved = self.drag is not None and self.drag["moved"]
        if self.band is not None and button == mouse.LEFT:
            self._finish_band(x, y, ctrl)
        elif self.press and button == mouse.LEFT and self._mouse_free() and not busy and not moved:
            if abs(x - self.press[0]) + abs(y - self.press[1]) < 4:
                self.session.select(self._pick(x, y), additive=ctrl)
        self.drag = self.axmove = self.rot = self.cdrag = self.band = self.uscale = None
        self.press = None

    def on_mouse_drag(self, x, y, dx, dy, buttons, modifiers):
        if self.press is None:
            return
        mouse, key = self.pyglet.window.mouse, self.pyglet.window.key
        cam = self.session.camera
        shift = bool(modifiers & key.MOD_SHIFT)
        if self.band is not None:
            b = self.band
            b["x1"], b["y1"] = x, y
            if abs(x - b["x0"]) + abs(y - b["y0"]) >= 4:
                b["moved"] = True
        elif self.cdrag is not None:
            self._do_comp_drag(x, y)
        elif self.uscale is not None:
            self._resize(math.exp(dy * 0.01), None)
        elif self.rot is not None:
            self._do_rotate(x, y, dx, dy)
        elif self.axmove is not None:
            self._do_axis_move(x, y)
        elif buttons & mouse.RIGHT and not shift:
            cam.orbit(dx, -dy)
        elif (buttons & mouse.MIDDLE) or (buttons & mouse.RIGHT and shift):
            cam.pan(dx, -dy, self.window.get_size()[1])
        elif buttons & mouse.LEFT:
            if self.drag is not None:
                self._do_plane_move(x, y, dy, shift)
            else:
                cam.orbit(dx, -dy)

    def on_mouse_scroll(self, x, y, sx, sy):
        """Wheel over the selected object (or one of its handles) resizes it (Scale / Transform tools);
        elsewhere it zooms. Over a handle the object is resized along that axis only.
        Ctrl + wheel always zooms the camera."""
        if not self._mouse_free():
            return
        key = self.pyglet.window.key
        if (self._editable() and self.session.edit_tool in ("scale", "transform")
                and not (self.keys[key.LCTRL] or self.keys[key.RCTRL])):
            hd = self._handle_at(x, y)
            if hd is not None or self._over_selection(x, y):
                axis = None if hd is None else hd[1]
                if self._component_mode():
                    self._comp_scale(1.08 ** sy, axis)
                else:
                    self._resize(1.08 ** sy, axis)
                return
        self.session.camera.zoom(sy)

    # ---- move on the ground plane (free move) --------------------------------------------
    def _begin_plane_move(self, x, y, o):
        s = self.session
        pos = np.array(s.scene.world(o)[0])
        hit = self._ground_hit(x, y, float(pos[2]))
        self.drag = {"start": pos, "cur": pos.copy(), "moved": False,
                     "off": None if hit is None else pos - hit,
                     "starts": [(t, np.array(s.scene.world(t)[0])) for t in (s.selection_tops() or [o])]}

    def _do_plane_move(self, x, y, dy, shift):
        d, cam, s = self.drag, self.session.camera, self.session
        s.note("Move")
        if shift:                                       # Shift = vertical only
            d["cur"][2] += dy * cam.distance * 0.0015
        elif d["off"] is not None:
            hit = self._ground_hit(x, y, float(d["cur"][2]))
            if hit is None:
                return
            d["cur"] = hit + d["off"]
        d["moved"] = True
        delta = d["cur"] - d["start"]
        for obj, p0 in d["starts"]:
            s.scene.set_world_position(obj, p0 + delta)
        s.dirty = True

    # ---- move along one axis (arrow handle) -----------------------------------------------
    def _begin_axis_move(self, x, y, i):
        s = self.session
        w, h = self.window.get_size()
        origin, R = self._frame()
        axis = np.array(R[:, i])
        ro, rd = s.camera.ray(x, h - y, w, h)
        t0 = gizmo.axis_param(origin, axis, ro, rd)
        if t0 is not None:
            self.axmove = {"axis_i": i, "axis": axis, "origin": origin, "t0": t0,
                           "scale": s.edit_tool == "scale", "L": gizmo.screen_length(s.camera, origin, h),
                           "starts": [(t, np.array(s.scene.world(t)[0]), np.array(t.scale, dtype=float))
                                      for t in s.selection_tops()]}

    def _do_axis_move(self, x, y):
        s, m = self.session, self.axmove
        w, h = self.window.get_size()
        ro, rd = s.camera.ray(x, h - y, w, h)
        t = gizmo.axis_param(m["origin"], m["axis"], ro, rd)
        if t is None:
            return
        if m["scale"]:                                  # Scale tool: the arrow stretches the object along its axis
            s.note("Scale")
            factor = max(0.02, 1.0 + (t - m["t0"]) / m["L"])
            for obj, _p0, s0 in m["starts"]:
                obj.scale = s0
                gizmo.scale_object(obj, factor, m["axis_i"])
        else:
            s.note("Move")
            for obj, p0, _s0 in m["starts"]:
                s.scene.set_world_position(obj, p0 + m["axis"] * (t - m["t0"]))
        s.dirty = True

    # ---- rotate (ring handle, wheel-press drag on a handle, or free wheel-press drag) -----
    def _begin_rotate(self, x, y, axis_i):
        w, h = self.window.get_size()
        origin, _ = self._frame()
        cx, cy, _ok = self.session.camera.project(origin, w, h)
        self.rot = {"axis_i": axis_i, "last": math.atan2((h - y) - cy, x - cx)}

    def _do_rotate(self, x, y, dx, dy):
        s, cam = self.session, self.session.camera
        s.note("Rotate")
        w, h = self.window.get_size()
        origin, R = self._frame()
        if self.rot["axis_i"] is not None:
            # angle swept by the mouse around the object's on-screen centre
            axis = R[:, self.rot["axis_i"]]
            cx, cy, _ok = cam.project(origin, w, h)
            a = math.atan2((h - y) - cy, x - cx)
            d = (a - self.rot["last"] + math.pi) % (2 * math.pi) - math.pi
            self.rot["last"] = a
            toward_camera = float(axis @ (cam.eye() - origin)) > 0
            steps = [(axis, -d if toward_camera else d)]      # screen y is down
        else:
            # free rotate: horizontal = turntable about "up", vertical = tilt about "right"
            up, right = np.array([0.0, 0.0, 1.0]), gizmo.camera_right(cam)
            if s.gizmo_space == "local":
                up = R[:, 2] if R[2, 2] >= 0 else -R[:, 2]
                right = R[:, 0] if float(R[:, 0] @ right) >= 0 else -R[:, 0]
            steps = [(up, dx * 0.01), (right, -dy * 0.01)]
        for t in s.selection_tops():
            for axis, ang in steps:
                gizmo.rotate_world(s.scene, t, axis, ang)
        s.dirty = True

    # ---- resize ---------------------------------------------------------------------------
    def _resize(self, factor, axis_i):
        s = self.session
        s.note("Resize", coalesce=True)          # a burst of wheel notches is one undo step
        for t in s.selection_tops():
            local = None if axis_i is None else gizmo.local_axis_for(s.scene, t, s.gizmo_space, axis_i)
            gizmo.scale_object(t, factor, local)
        s.dirty = True

    # ---- vertices / edges / faces ---------------------------------------------------------
    def _project_mesh(self, o, w, h):
        """Screen positions (origin top-left) and visibility of every vertex of mesh object o."""
        xf = self.session.mesh_xform(o)
        return self.session.camera.project_many(xf.to_world(o.mesh.verts), w, h)

    def _begin_comp_drag(self, x, y, hd):
        s = self.session
        o = s.comp_object()
        ids = s.comp.verts(o.mesh)
        if not ids:
            return
        w, h = self.window.get_size()
        xf = s.mesh_xform(o)
        origin, R = self._frame()
        kind, i = hd
        axis = np.array(R[:, i])
        mode = "rotate" if kind == "ring" else ("scale" if s.edit_tool == "scale" else "move")
        d = {"mode": mode, "i": i, "axis": axis, "origin": np.array(origin), "ids": ids, "xf": xf, "obj": o.id,
             "start": xf.to_world(o.mesh.verts[ids]).copy(), "L": gizmo.screen_length(s.camera, origin, h),
             "total": 0.0}
        if mode == "rotate":
            cx, cy, _ok = s.camera.project(origin, w, h)
            d["last"] = math.atan2((h - y) - cy, x - cx)
        else:
            ro, rd = s.camera.ray(x, h - y, w, h)
            d["t0"] = gizmo.axis_param(origin, axis, ro, rd)
            if d["t0"] is None:
                return
        self.cdrag = d

    def _do_comp_drag(self, x, y):
        s, d, cam = self.session, self.cdrag, self.session.camera
        o = s.scene.get(d["obj"])
        if o is None or o.mesh is None:
            return
        w, h = self.window.get_size()
        if d["mode"] == "rotate":
            cx, cy, _ok = cam.project(d["origin"], w, h)
            a = math.atan2((h - y) - cy, x - cx)
            delta = (a - d["last"] + math.pi) % (2 * math.pi) - math.pi
            d["last"] = a
            toward_camera = float(d["axis"] @ (cam.eye() - d["origin"])) > 0
            d["total"] += -delta if toward_camera else delta
            new = meshlib.rotate_points(d["start"], d["origin"], d["axis"], d["total"])
            s.note("Rotate components")
        else:
            ro, rd = cam.ray(x, h - y, w, h)
            t = gizmo.axis_param(d["origin"], d["axis"], ro, rd)
            if t is None:
                return
            if d["mode"] == "move":
                new = d["start"] + d["axis"] * (t - d["t0"])
                s.note("Move components")
            else:
                factor = max(0.02, 1.0 + (t - d["t0"]) / d["L"])
                new = meshlib.scale_points(d["start"], d["origin"], factor, d["axis"])
                s.note("Scale components")
        o.mesh.set_world(d["ids"], d["xf"], new)
        s.dirty = True

    def _comp_scale(self, factor, axis_i=None):
        """Wheel: scale the selected components about their centre (uniformly, or along one gizmo axis)."""
        s = self.session
        o = s.comp_object()
        ids = s.comp.verts(o.mesh) if o is not None else []
        if not ids:
            return
        s.note("Scale components", coalesce=True)
        xf = s.mesh_xform(o)
        W = xf.to_world(o.mesh.verts[ids])
        axis = None if axis_i is None else quat_to_matrix(s.scene.world(o)[1])[:, axis_i]
        o.mesh.set_world(ids, xf, meshlib.scale_points(W, W.mean(axis=0), factor, axis))
        s.dirty = True

    def _comp_click(self, x, y, additive):
        s = self.session
        o = s.comp_object()
        w, h = self.window.get_size()
        mode = s.select_mode
        if mode == "face":
            ro, rd = s.camera.ray(x, h - y, w, h)
            hit = meshlib.pick_face(o.mesh, s.mesh_xform(o), ro, rd)
        else:
            xy, ok = self._project_mesh(o, w, h)
            hit = (meshlib.pick_vertex(xy, ok, x, h - y) if mode == "vertex"
                   else meshlib.pick_edge(o.mesh, xy, ok, x, h - y))
        if hit is None:
            if not additive:
                s.comp.clear()
        elif additive:
            s.comp.items ^= {hit}
        else:
            s.comp.items = {hit}

    def _finish_band(self, x, y, additive):
        b, s = self.band, self.session
        self.band = None
        o = s.comp_object()
        if o is None:
            return
        if b["moved"]:
            w, h = self.window.get_size()
            xy, ok = self._project_mesh(o, w, h)
            found = meshlib.box_select(o.mesh, s.select_mode, xy, ok, (b["x0"], h - b["y0"], x, h - y))
            s.comp.items = (s.comp.items | found) if additive else found
        else:
            self._comp_click(x, y, additive)

    # ---- keyboard -------------------------------------------------------------------------
    def on_key_press(self, symbol, modifiers):
        pyglet = self.pyglet
        key = pyglet.window.key
        if symbol == key.ESCAPE:
            self.file_dialog.escape()                  # Esc cancels the file dialog (if open) ...
            return pyglet.event.EVENT_HANDLED          # ... and never closes the window
        io = self.imgui.get_io()
        if io.want_text_input or self.file_dialog.is_open:     # typing, or a modal dialog is up
            return
        s = self.session
        ctrl = bool(modifiers & key.MOD_CTRL)
        shift = bool(modifiers & key.MOD_SHIFT)
        if symbol == key.S and ctrl:
            self.save_as_dialog() if shift else self.save_dialog()      # Ctrl+Shift+S = Save As
        elif symbol == key.O and ctrl:
            self.open_dialog()
        elif symbol == key.N and ctrl:
            s.new_scene()
        elif symbol == key.F:
            s.frame_selection()
        elif symbol == getattr(key, "TAB", None):                      # Tab flips between the two modes
            s.set_mode("simulate" if s.can_edit else "edit")
        elif s.can_edit:
            self._edit_key(symbol, modifiers)
        elif symbol == key.SPACE:                                       # simulation keys
            s.toggle()
        elif symbol == key.R and not ctrl:
            s.reset()

    def _edit_key(self, symbol, modifiers):
        key = self.pyglet.window.key
        K = lambda name: getattr(key, name, None)       # noqa: E731 - new keys may be missing in test doubles
        s = self.session
        ctrl = bool(modifiers & key.MOD_CTRL)
        shift = bool(modifiers & key.MOD_SHIFT)
        alt = bool(modifiers & getattr(key, "MOD_ALT", 0))
        if symbol == key.Z and ctrl and self.press is None:      # Ctrl+Z undo, Ctrl+Shift+Z redo
            s.redo() if shift else s.undo()
        elif symbol == key.Y and ctrl and self.press is None:
            s.redo()
        elif symbol in (key.X, key.DELETE):
            s.delete_components() if self._component_mode() else s.delete_selected()
        elif symbol == key.G and ctrl:
            s.group_selected()
        elif symbol == key.D and shift:
            s.duplicate_selected()
        elif symbol == K("E") and ctrl:
            s.extrude_selected()
        elif symbol == K("I") and ctrl:
            s.select_invert()
        elif symbol == K("A"):
            s.select_none() if alt else s.select_all()
        elif not ctrl:
            tools = {K("Q"): "select", K("W"): "move", K("E"): "rotate", K("R"): "scale", K("T"): "transform"}
            modes = {K("_0"): "object", K("_1"): "vertex", K("_2"): "edge", K("_3"): "face"}
            if symbol in tools and symbol is not None:
                s.set_tool(tools[symbol])
            elif symbol in modes and symbol is not None:
                s.set_select_mode(modes[symbol])

    # ------------------------------------------------------------- picking
    def _pick(self, x, y):
        from ..core.picking import pick
        w, h = self.window.get_size()
        o, d = self.session.camera.ray(x, h - y, w, h)
        return pick(self.session.scene, o, d)

    def _ground_hit(self, x, y, z):
        from ..core.camera import ray_plane
        w, h = self.window.get_size()
        o, d = self.session.camera.ray(x, h - y, w, h)
        return ray_plane(o, d, z)

    def run(self):
        self.pyglet.app.run()


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    App(argv[0] if argv else None).run()
    return 0
