"""Painting UI: the small "Painting" window (paint switch, colour, play a path) and the separate
"Path Manager" window, opened from the Paths menu, where paths are created, listed, named, recorded and
saved to / loaded from path files (one path per file). Logic lives in core/arm_paint.py.

NOT run in the development sandbox (imgui_bundle missing there): see README "Not verified here".
"""
from __future__ import annotations

import os

from imgui_bundle import imgui

from ..core.arm_paint import PATH_EXT, PAINT_COLORS, file_name_for
from ..core.path_draw import SNAPS, TOOLS, TOOL_LABELS

PATH_FILTERS = [("All files (*)", ("*",)), ("Path files (*.path.json)", ("*" + PATH_EXT,))]
RED = (1.0, 0.45, 0.45, 1.0)
GREEN = (0.55, 0.9, 0.55, 1.0)
# colours of the 2D drawing canvas
C_UNREACH = (0.32, 0.12, 0.13, 1.0)
C_REACH = (0.17, 0.22, 0.28, 1.0)
C_GRID = (1.0, 1.0, 1.0, 0.07)
C_AXIS = (1.0, 1.0, 1.0, 0.25)
C_SHAPE = (0.95, 0.95, 0.95, 1.0)
C_DRY = (0.55, 0.75, 1.0, 1.0)            # a shape drawn with paint OFF
C_BAD = (1.0, 0.35, 0.3, 1.0)
C_OK = (0.45, 1.0, 0.55, 1.0)
C_SELECTED = (1.0, 0.85, 0.2, 1.0)
C_BASE = (1.0, 0.6, 0.15, 1.0)
BAD_WORDS = ("Cannot", "Choose", "not found", "out of reach", "discarded", "Select a path", "fewer than")


def _v4(c):
    return imgui.ImVec4(*c)


def _status(pt):
    if pt.status:
        ok = not any(w in pt.status for w in BAD_WORDS)
        imgui.text_colored(_v4(GREEN if ok else RED), pt.status)


class PainterPanel:
    def __init__(self, session):
        self.s = session
        self.show_path = True               # draw the selected path in the 3D view
        self.manager_open = False           # the Path Manager window
        self._focus_manager = False
        self.create_open = False            # the Create Path dialog (2D drawing canvas)
        self._focus_create = False
        self._mouse_down = False            # a drag started on the 2D canvas
        self._name_for = None               # which path the name box is editing
        self.name_buf = ""
        self.new_name = ""                  # name for the next square (blank = automatic)
        self.last_dir = ""                  # where the last path file was saved / loaded

    # ------------------------------------------------------------------- menu API
    def open_manager(self):
        self.manager_open = True
        self._focus_manager = True

    def open_create(self):
        self.create_open = True
        self._focus_create = True

    def save_dialog(self, app):
        """Paths > Save selected path...: one path -> one file."""
        pt = self.s.painter
        cur = None if pt is None else pt.library.current
        if cur is None:
            if pt is not None:
                pt.status = "Select a path first."
            return
        idx = pt.library.selected
        app.file_dialog.open("save", self._start_dir(), file_name_for(cur.name),
                             on_accept=lambda p, i=idx: self._save(pt, p, i),
                             title="Save Path As", filters=PATH_FILTERS, default_ext=PATH_EXT)

    def load_dialog(self, app):
        """Paths > Load path...: the path in the file is added to the list."""
        pt = self.s.painter
        if pt is not None:
            app.file_dialog.open("open", self._start_dir(), "", on_accept=lambda p: self._load(pt, p),
                                 title="Load Path File", filters=PATH_FILTERS)

    def _start_dir(self):
        d = self.last_dir
        return d if d and os.path.isdir(d) else self.s.last_dir

    def _save(self, pt, filename, index):
        path = pt.library.save_file(filename, index)         # raises on I/O problems -> shown in the file dialog
        self.last_dir = os.path.dirname(os.path.abspath(filename))
        pt.status = f"Saved path '{path.name}' to {os.path.basename(filename)}"
        self.s.log(pt.status)

    def _load(self, pt, filename):
        path = pt.library.load_file(filename)                # raises ValueError for a bad file -> shown in the dialog
        self.last_dir = os.path.dirname(os.path.abspath(filename))
        pt.status = f"Loaded path '{path.name}' from {os.path.basename(filename)}"
        self.s.log(pt.status)

    # ----------------------------------------------------------------- windows
    def draw(self, app):
        pt = self.s.painter
        if pt is None:
            return
        self._painting_window(pt)
        if self.manager_open:
            self._manager_window(app, pt)
        if self.create_open:
            self._create_window(pt)

    # ---- "Painting": what you need while the arm works
    def _painting_window(self, pt):
        imgui.set_next_window_pos((1060, 30), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((330, 440), imgui.Cond_.first_use_ever)
        imgui.begin("Painting")
        imgui.text("Paint")
        _, pt.paint_on = imgui.checkbox("Paint ON (spray)", pt.paint_on)
        imgui.same_line()
        if imgui.button("Clear paint"):
            pt.clear_paint()
        names = list(PAINT_COLORS)
        idx = names.index(pt.color_name) if pt.color_name in names else 0
        imgui.set_next_item_width(140)
        changed, idx = imgui.combo("Colour", idx, names)
        if changed:
            pt.color_name = names[idx]
        imgui.set_next_item_width(140)
        _, pt.brush = imgui.slider_float("Brush width (m)", pt.brush, 0.005, 0.10, "%.3f")
        imgui.set_next_item_width(140)
        _, pt.spray_height = imgui.slider_float("Spray reach (m)", pt.spray_height, 0.02, 0.40, "%.2f")
        imgui.text_disabled(f"{pt.stroke_count()} stroke(s), {sum(len(x.points) for x in pt.strokes)} paint points")
        if pt.tip is not None:
            imgui.text_disabled(f"Nozzle tip  x {pt.tip[0]:.2f}  y {pt.tip[1]:.2f}  z {pt.tip[2]:.2f} m")
        imgui.separator()

        lib = pt.library
        imgui.text("Play a path")
        if lib.paths:
            imgui.set_next_item_width(190)
            changed, i = imgui.combo("Path##playpath", max(lib.selected, 0), lib.names())
            if changed:
                lib.selected = i
                lib.version += 1                       # redraw the preview of the newly chosen path
        else:
            imgui.text_disabled("No path yet - create or load one in the Path Manager.")
        busy = pt.player is not None
        imgui.begin_disabled(lib.current is None)
        if imgui.button("Play path"):
            self.s.paint_play()
        imgui.end_disabled()
        imgui.same_line()
        imgui.begin_disabled(not busy)
        if imgui.button("Stop"):
            pt.stop()
        imgui.end_disabled()
        imgui.same_line()
        if imgui.button("Path Manager..."):
            self.open_manager()
        imgui.set_next_item_width(140)
        _, pt.speed = imgui.slider_float("Tool speed (m/s)", pt.speed, 0.05, 1.0, "%.2f")
        _, self.show_path = imgui.checkbox("Show path in 3D view", self.show_path)
        if busy:
            frac = pt.player.progress
            imgui.progress_bar(frac, imgui.ImVec2(-1, 0), f"{pt.player.name}: {frac * 100:.0f}%")
        if pt.recording:
            imgui.text_colored(_v4(RED), f"REC {pt.recorded_points} pts (see Path Manager)")
        _status(pt)
        imgui.end()

    # ---- "Path Manager": create, list, name, record, save and load paths
    def _manager_window(self, app, pt):
        lib = pt.library
        imgui.set_next_window_pos((300, 90), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((430, 620), imgui.Cond_.first_use_ever)
        if self._focus_manager:
            imgui.set_next_window_focus()
            self._focus_manager = False
        expanded, self.manager_open = imgui.begin("Path Manager", True)
        if not expanded:
            imgui.end()
            return

        # -- the list
        imgui.text(f"Paths ({len(lib.paths)})")
        if not lib.paths:
            imgui.text_disabled("No paths yet. Create one below, or load a path file.")
        for i, p in enumerate(lib.paths):
            if imgui.selectable(f"{p.name}  -  {len(p)} pts, {p.length():.2f} m##mpath{i}", lib.selected == i)[0]:
                lib.selected = i
                lib.version += 1
        imgui.separator()

        # -- create: draw
        imgui.text("Create a path")
        if imgui.button("Create Path..."):
            self.open_create()
        imgui.same_line()
        imgui.text_disabled("draw shapes on a 2D canvas")
        imgui.separator()

        # -- create: record
        imgui.text("Or record the end-effector path")
        imgui.begin_disabled(pt.recording)
        imgui.set_next_item_width(190)
        _, pt.record_name = imgui.input_text("Name##recname", pt.record_name)
        imgui.end_disabled()
        if not pt.recording:
            if imgui.button("Start recording"):
                pt.start_recording()
        else:
            if imgui.button("Stop and keep"):
                pt.stop_recording()
            imgui.same_line()
            imgui.text_colored(_v4(RED), f"REC {pt.recorded_points} pts")
        imgui.text_disabled("Records while the simulation runs: play a path or\nmove the Joint drives. Paint ON/OFF is recorded too.")
        imgui.separator()

        # -- the selected path: name, info, delete
        cur = lib.current
        imgui.text("Selected path")
        if cur is None:
            imgui.text_disabled("(none)")
        else:
            if self._name_for is not cur:                 # selection changed: show its name in the box
                self._name_for, self.name_buf = cur, cur.name
            imgui.set_next_item_width(220)
            entered, self.name_buf = imgui.input_text("##pathname", self.name_buf,
                                                      imgui.InputTextFlags_.enter_returns_true)
            imgui.same_line()
            if imgui.button("Rename") or entered:
                ok, msg = lib.rename(lib.selected, self.name_buf)
                pt.status = msg if ok else "Cannot rename: " + msg
                if not ok:
                    self.name_buf = cur.name
            imgui.text_disabled(f"{len(cur)} points, {cur.length():.2f} m, painted {cur.painted_length():.2f} m"
                                + (f"\n{cur.note}" if cur.note else ""))
            if imgui.button("Delete path"):
                self._name_for = None
                lib.remove(lib.selected)
        imgui.separator()

        # -- files: one path per file
        imgui.text("Path file (one path per file)")
        imgui.begin_disabled(lib.current is None)
        if imgui.button("Save selected path..."):
            self.save_dialog(app)
        imgui.end_disabled()
        imgui.same_line()
        if imgui.button("Load path..."):
            self.load_dialog(app)
        _status(pt)
        imgui.end()

    # ---- "Create Path": a 2D canvas placed in the arm's 3D space
    def _create_window(self, pt):
        scene = self.s.scene
        pd = pt.get_drawing(scene)
        pd.placement.base_z = pt.canvas_top(scene) or 0.0         # follows the real canvas box
        imgui.set_next_window_pos((230, 50), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((900, 660), imgui.Cond_.first_use_ever)
        if self._focus_create:
            imgui.set_next_window_focus()
            self._focus_create = False
        expanded, self.create_open = imgui.begin("Create Path", True)
        if not expanded:
            imgui.end()
            return
        avail = imgui.get_content_region_avail()
        ctl_w = 310.0
        cw, chh = max(240.0, avail.x - ctl_w - 10.0), max(240.0, avail.y)
        imgui.begin_child("##cp_canvas", imgui.ImVec2(cw, chh))
        self._canvas(pt, pd, cw, chh)
        imgui.end_child()
        imgui.same_line()
        imgui.begin_child("##cp_controls", imgui.ImVec2(ctl_w, chh))
        self._controls(pt, pd)
        imgui.end_child()
        imgui.end()

    def _canvas(self, pt, pd, cw, chh):
        pl = pd.placement
        line_h = imgui.get_text_line_height_with_spacing()
        scale = max(20.0, min((cw - 6.0) / pl.width, (chh - 3.5 * line_h) / pl.height))   # pixels per metre
        w_px, h_px = pl.width * scale, pl.height * scale
        origin = imgui.get_cursor_screen_pos()
        x0, y0 = origin.x, origin.y

        def sp(u, v):
            return imgui.ImVec2(x0 + (u + pl.width / 2) * scale, y0 + (pl.height / 2 - v) * scale)

        def col(c):
            return imgui.get_color_u32(imgui.ImVec4(*c))

        imgui.invisible_button("##drawing", imgui.ImVec2(w_px, h_px))
        hovered = imgui.is_item_hovered()
        mouse = imgui.get_io().mouse_pos
        u = -pl.width / 2 + (mouse.x - x0) / scale
        v = pl.height / 2 - (mouse.y - y0) / scale

        # ---- mouse -> drawing
        if hovered and imgui.is_mouse_clicked(0):
            self._mouse_down = True
            pd.press(u, v)
        elif hovered and imgui.is_mouse_clicked(1):
            pd.finish_polyline() if pd.tool == "polyline" else pd.cancel()
        if self._mouse_down:
            if imgui.is_mouse_down(0):
                pd.move(u, v)
            else:
                self._mouse_down = False
                pd.release(u, v)
        if hovered and pd.tool == "polyline" and imgui.is_mouse_double_clicked(0):
            pd.finish_polyline()

        # ---- paint the canvas
        dl = imgui.get_window_draw_list()
        dl.push_clip_rect(imgui.ImVec2(x0, y0), imgui.ImVec2(x0 + w_px, y0 + h_px), True)
        dl.add_rect_filled(imgui.ImVec2(x0, y0), imgui.ImVec2(x0 + w_px, y0 + h_px), col(C_UNREACH))
        nu, nv, runs, frac = pd.region()
        du, dv = pl.width / nu, pl.height / nv
        for iv, a, b in runs:                                       # the part the arm can reach
            dl.add_rect_filled(sp(-pl.width / 2 + a * du, -pl.height / 2 + (iv + 1) * dv),
                               sp(-pl.width / 2 + b * du, -pl.height / 2 + iv * dv), col(C_REACH))
        k = 0.1                                                      # 10 cm grid, centred
        n = int(pl.width / 2 / k)
        for i in range(-n, n + 1):
            dl.add_line(sp(i * k, -pl.height / 2), sp(i * k, pl.height / 2), col(C_AXIS if i == 0 else C_GRID), 1.0)
        n = int(pl.height / 2 / k)
        for i in range(-n, n + 1):
            dl.add_line(sp(-pl.width / 2, i * k), sp(pl.width / 2, i * k), col(C_AXIS if i == 0 else C_GRID), 1.0)
        # robot base, clamped to the canvas edge when it lies outside
        bu, bv = pl.to_local(0.0, 0.0)
        inside = pl.contains(bu, bv)
        cu, cv = max(-pl.width / 2, min(pl.width / 2, bu)), max(-pl.height / 2, min(pl.height / 2, bv))
        dl.add_circle_filled(sp(cu, cv), 5.0, col(C_BASE), 16)
        dl.add_text(imgui.ImVec2(sp(cu, cv).x + 8, sp(cu, cv).y - 7), col(C_BASE), "Robot base" if inside else "<- Robot base")
        # finished shapes
        for i, st in enumerate(pd.strokes):
            ok = pd.stroke_ok(i)
            c = C_SELECTED if i == pd.selected else (C_BAD if not ok else (C_SHAPE if st.paint else C_DRY))
            for a, b in zip(st.points, st.points[1:]):
                dl.add_line(sp(*a), sp(*b), col(c), 3.0 if i == pd.selected else 2.0)
            p0 = sp(*st.points[0])
            dl.add_circle_filled(p0, 4.0, col(c), 12)
            dl.add_text(imgui.ImVec2(p0.x + 6, p0.y - 16), col(c), str(i + 1))
        # the shape being drawn: green while the arm can reach all of it, red otherwise
        pv = pd.preview()
        if pv is not None:
            pts, valid = pv
            c = C_OK if valid else C_BAD
            for a, b in zip(pts, pts[1:]):
                dl.add_line(sp(*a), sp(*b), col(c), 2.0)
        dl.pop_clip_rect()
        dl.add_line(imgui.ImVec2(x0, y0), imgui.ImVec2(x0 + w_px, y0), col((1, 1, 1, 0.6)), 2.0)
        dl.add_line(imgui.ImVec2(x0 + w_px, y0), imgui.ImVec2(x0 + w_px, y0 + h_px), col((1, 1, 1, 0.6)), 2.0)
        dl.add_line(imgui.ImVec2(x0 + w_px, y0 + h_px), imgui.ImVec2(x0, y0 + h_px), col((1, 1, 1, 0.6)), 2.0)
        dl.add_line(imgui.ImVec2(x0, y0 + h_px), imgui.ImVec2(x0, y0), col((1, 1, 1, 0.6)), 2.0)

        # ---- readout
        if hovered and pl.contains(u, v):
            x, y, _ = pl.to_world(u, v)
            can = pd.reach.ok(u, v)
            imgui.text(f"u {u:+.2f}  v {v:+.2f} m   |   world x {x:.2f}  y {y:.2f}   |   "
                       + ("reachable" if can else "OUT OF REACH"))
        else:
            imgui.text_disabled("Dark red = the arm cannot reach there (or the canvas ends).")
        imgui.text_disabled(f"Reachable: {frac * 100:.0f}% of the canvas.  Orange dot = robot base.")
        if frac < 0.02:
            imgui.text_colored(_v4(RED), "No part of this canvas is reachable: move it closer to the arm.")

    def _controls(self, pt, pd):
        pl = pd.placement
        imgui.text("Shape tool")
        for i, (key, label) in enumerate(TOOLS):
            if imgui.radio_button(label, pd.tool == key):
                pd.set_tool(key)
            if i % 2 == 0 and i < len(TOOLS) - 1:
                imgui.same_line(130)
        if pd.tool in ("polygon", "star"):
            imgui.set_next_item_width(140)
            changed, sides = imgui.slider_int("Sides" if pd.tool == "polygon" else "Points", pd.sides, 3, 12)
            if changed:
                pd.sides = sides
        if pd.tool == "polyline":
            _, pd.close_polyline = imgui.checkbox("Close the shape", pd.close_polyline)
            if imgui.button("Finish polyline"):
                pd.finish_polyline()
            imgui.same_line()
            if imgui.button("Cancel##poly"):
                pd.cancel()
        hints = {"freehand": "Drag to draw.", "line": "Drag from start to end.",
                 "polyline": "Click vertices. Double-click or right-click\nto finish.",
                 "rectangle": "Drag from one corner to the opposite one.",
                 "circle": "Drag from the centre to the rim.",
                 "ellipse": "Drag the corners of its bounding box.",
                 "polygon": "Drag from the centre to the first corner.",
                 "star": "Drag from the centre to the first tip."}
        imgui.text_disabled(hints[pd.tool])
        snaps = [n for n, _ in SNAPS]
        cur = min(range(len(SNAPS)), key=lambda i: abs(SNAPS[i][1] - pd.snap))
        imgui.set_next_item_width(100)
        changed, i = imgui.combo("Snap to grid", cur, snaps)
        if changed:
            pd.snap = SNAPS[i][1]
        _, pd.paint = imgui.checkbox("Paint ON for the next shapes", pd.paint)
        imgui.separator()

        imgui.text("Where the 2D canvas sits in 3D")
        rows = (("cx", "Centre X (m)", 0.01, "%.2f"), ("cy", "Centre Y (m)", 0.01, "%.2f"),
                ("hover", "Height above canvas", 0.005, "%.3f"), ("angle", "Rotation about Z (deg)", 1.0, "%.0f"),
                ("width", "Width (m)", 0.01, "%.2f"), ("height", "Height (m)", 0.01, "%.2f"),
                ("lift", "Approach lift (m)", 0.005, "%.3f"))
        for key, label, speed, fmt in rows:
            lo, hi = pl.LIMITS[key]
            imgui.set_next_item_width(120)
            changed, val = imgui.drag_float(f"{label}##pl_{key}", float(getattr(pl, key)), speed, lo, hi, fmt)
            if changed:
                setattr(pl, key, val)
        pl.clamp()
        if imgui.button("Reset placement"):
            pd.reset_placement(self.s.scene)
        imgui.text_disabled(f"Drawing plane z = {pl.z:.2f} m, nozzle pointing down.\n"
                            "Only the part of the canvas the arm can reach\nat this height is drawable.")
        imgui.separator()

        imgui.text(f"Shapes ({len(pd.strokes)})")
        for i, st in enumerate(pd.strokes):
            label = f"{i + 1}. {TOOL_LABELS.get(st.kind, st.kind)}, {len(st.points)} pts, {st.length():.2f} m"
            label += "" if st.paint else "  (no paint)"
            if imgui.selectable(f"{label}##shape{i}", pd.selected == i)[0]:
                pd.selected = i
        imgui.begin_disabled(not pd.strokes)
        if imgui.button("Delete selected"):
            pd.delete_selected()
        imgui.same_line()
        if imgui.button("Undo last"):
            pd.undo_last()
        imgui.same_line()
        if imgui.button("Clear"):
            pd.clear()
        imgui.end_disabled()
        imgui.separator()

        imgui.set_next_item_width(190)
        _, pd.name = imgui.input_text("Name##drawname", pd.name)
        imgui.begin_disabled(not pd.strokes)
        if imgui.button("Create path"):
            pd.create(pd.name)
        imgui.end_disabled()
        imgui.same_line()
        if imgui.button("Close"):
            self.create_open = False
        if pd.message:
            imgui.text_colored(_v4(RED), pd.message)
        _status(pt)
