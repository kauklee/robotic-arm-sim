"""Dear ImGui panels. Imports imgui_bundle lazily-friendly: only this module and app.py need it.

NOT run in the development sandbox (imgui_bundle missing there): see README "Not verified here".
"""
from __future__ import annotations

import json

import numpy as np
from imgui_bundle import imgui

from ..core import modifiers, presets, shapes
from ..core.scene import BODY_TYPES, CONSTRAINT_TYPES, DISPLAY_MODES, SceneObject
from .painter_ui import PainterPanel

AXES = "XYZ"


def _vec3(label, v, speed=0.05, lo=0.0, hi=0.0):
    changed, nv = imgui.drag_float3(label, [float(x) for x in v], speed, lo, hi)
    return changed, np.array(nv, dtype=float)


def _combo(label, items, current):
    idx = items.index(current) if current in items else 0
    changed, idx = imgui.combo(label, idx, list(items))
    return changed, items[idx]


class Panels:
    def __init__(self, session):
        self.s = session
        self.show_hidden = True
        self.show_log = True
        self.rename_buf = ""
        self.painter_panel = PainterPanel(session)
        self.mv = [0.0, 0.0, 0.0]            # Edit Tools: typed-in transform values
        self.rot_axis = 2
        self.rot_deg = 15.0
        self.scale_f = 1.1

    # ------------------------------------------------------------ main menu
    def menu_bar(self, app):
        s = self.s
        if imgui.begin_main_menu_bar():
            if imgui.begin_menu("File"):
                if imgui.menu_item("New", "Ctrl+N", False)[0]:
                    s.new_scene()
                if imgui.menu_item("Open...", "Ctrl+O", False)[0]:
                    app.open_dialog()
                if imgui.menu_item("Save", "Ctrl+S", False)[0]:
                    app.save_dialog()
                if imgui.menu_item("Save As...", "Ctrl+Shift+S", False)[0]:
                    app.save_as_dialog()
                imgui.separator()
                if imgui.begin_menu("Examples"):
                    for name in presets.DEMOS:
                        if imgui.menu_item(name, "", False)[0]:
                            s.load_demo(name)
                    imgui.end_menu()
                imgui.separator()
                if imgui.menu_item("Exit", "", False)[0]:
                    app.request_close()
                imgui.end_menu()
            if imgui.begin_menu("Mode"):
                if imgui.menu_item("Simulation", "Tab", s.mode == "simulate")[0]:
                    s.set_mode("simulate")
                if imgui.menu_item("Edit", "Tab", s.mode == "edit")[0]:
                    s.set_mode("edit")
                imgui.end_menu()
            if imgui.begin_menu("Add", s.can_edit):
                for kind in shapes.KINDS:
                    if imgui.menu_item(shapes.LABELS[kind], "", False)[0]:
                        s.add(kind)
                imgui.separator()
                if imgui.menu_item("Editable mesh (box)", "", False)[0]:
                    s.add("mesh")
                if imgui.menu_item("Group", "", False)[0]:
                    s.add("group")
                if imgui.menu_item("Empty (plain axes)", "", False)[0]:
                    s.add("empty")
                if imgui.menu_item("Pivot constraint from selection", "", False)[0]:
                    s.add_pivot_constraint()
                imgui.end_menu()
            if imgui.begin_menu("Edit", s.can_edit):
                if imgui.menu_item(f"Undo {s.undo_label() or ''}".strip(), "Ctrl+Z", False, s.can_undo())[0]:
                    s.undo()
                if imgui.menu_item(f"Redo {s.redo_label() or ''}".strip(), "Ctrl+Y", False, s.can_redo())[0]:
                    s.redo()
                imgui.separator()
                if imgui.menu_item("Group selected", "Ctrl+G", False)[0]:
                    s.group_selected()
                if imgui.menu_item("Ungroup", "", False)[0]:
                    s.ungroup_selected()
                if imgui.menu_item("Duplicate", "Shift+D", False)[0]:
                    s.duplicate_selected()
                if imgui.menu_item("Delete", "X", False)[0]:
                    s.delete_selected()
                imgui.end_menu()
            if imgui.begin_menu("Paths"):
                pp, has = self.painter_panel, s.painter is not None
                if imgui.menu_item("Path Manager...", "", pp.manager_open, has)[0]:
                    pp.open_manager()
                if imgui.menu_item("Create Path...", "", pp.create_open, has)[0]:
                    pp.open_create()
                imgui.separator()
                if imgui.menu_item("Load path...", "", False, has)[0]:
                    pp.load_dialog(app)
                can_save = has and s.painter.library.current is not None
                if imgui.menu_item("Save selected path...", "", False, can_save)[0]:
                    pp.save_dialog(app)
                if not has:
                    imgui.separator()
                    imgui.text_disabled("Open File > Examples >\n6-axis robot arm drawing a square")
                imgui.end_menu()
            if imgui.begin_menu("View"):
                self.show_hidden =imgui.menu_item("Show non-rendering objects", "", self.show_hidden)[1]
                self.show_log = imgui.menu_item("Show log", "", self.show_log)[1]
                if imgui.menu_item("Frame selection", "F", False)[0]:
                    s.frame_selection()
                imgui.end_menu()
            imgui.end_main_menu_bar()

    # -------------------------------------------------------------- toolbar
    def toolbar(self):
        s = self.s
        imgui.set_next_window_pos((10, 30), imgui.Cond_.first_use_ever)
        imgui.begin("Simulation", None, imgui.WindowFlags_.always_auto_resize)
        imgui.text("Mode:")
        imgui.same_line()
        if imgui.radio_button("Simulation", s.mode == "simulate"):
            s.set_mode("simulate")
        imgui.same_line()
        if imgui.radio_button("Edit", s.mode == "edit"):
            s.set_mode("edit")
        imgui.same_line()
        imgui.text_disabled("(Tab)")
        imgui.separator()
        imgui.begin_disabled(not s.can_play)              # no simulation while editing
        label = "Pause" if s.running else ("Resume" if s.has_world else "Play")
        if imgui.button(label + " (Space)"):
            s.toggle()
        imgui.same_line()
        if imgui.button("Step"):
            s.step_once()
        imgui.same_line()
        if imgui.button("Reset (R)"):
            s.reset()
        imgui.end_disabled()
        imgui.begin_disabled(not (s.can_edit and s.can_undo()))
        if imgui.button("Undo"):
            s.undo()
        imgui.end_disabled()
        imgui.same_line()
        imgui.begin_disabled(not (s.can_edit and s.can_redo()))
        if imgui.button("Redo"):
            s.redo()
        imgui.end_disabled()
        if s.world is not None:
            imgui.text(f"t = {s.world.time:6.2f} s   KE = {s.world.kinetic_energy():8.2f} J")
        elif s.can_edit:
            imgui.text_colored((0.4, 0.8, 1.0, 1.0), "EDIT MODE - simulation stopped, Play disabled")
        else:
            imgui.text_disabled("stopped - press Play (editing is disabled in Simulation mode)")
        sc = s.scene
        _, sc.gravity = _vec3("Gravity", sc.gravity, 0.1)
        _, sc.ground_enabled = imgui.checkbox("Ground plane", sc.ground_enabled)
        if sc.ground_enabled:
            _, sc.ground_z = imgui.drag_float("Ground height", sc.ground_z, 0.05)
            _, sc.ground_friction = imgui.slider_float("Ground friction", sc.ground_friction, 0, 2)
            _, sc.ground_restitution = imgui.slider_float("Ground bounce", sc.ground_restitution, 0, 1)
        imgui.separator_text("Transform gizmo")
        _, s.show_local_gizmo = imgui.checkbox("Show local axes + rings", s.show_local_gizmo)
        _, s.show_world_axes = imgui.checkbox("Show world XYZ axes", s.show_world_axes)
        imgui.text_disabled("Pick tools in the Edit Tools window (Edit mode).\nCtrl + wheel = zoom camera.")
        imgui.separator()
        _, s.time_scale = imgui.slider_float("Speed", s.time_scale, 0.1, 3.0)
        _, s.substeps = imgui.slider_int("Substeps", s.substeps, 1, 20)
        _, s.iterations = imgui.slider_int("Solver iterations", s.iterations, 1, 40)
        imgui.end()

    # ------------------------------------------------------------- outliner
    def outliner(self):
        s = self.s
        imgui.set_next_window_pos((10, 330), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((260, 360), imgui.Cond_.first_use_ever)
        imgui.begin("Objects")
        imgui.begin_disabled(not s.can_edit)             # adding / grouping / deleting is editing
        for kind in shapes.KINDS:
            if imgui.small_button(kind.capitalize()):
                s.add(kind)
            imgui.same_line()
        imgui.new_line()
        if imgui.small_button("Group"):
            s.group_selected()
        imgui.same_line()
        if imgui.small_button("Ungroup"):
            s.ungroup_selected()
        imgui.same_line()
        if imgui.small_button("Empty"):
            s.add("empty")
        imgui.same_line()
        if imgui.small_button("Duplicate"):
            s.duplicate_selected()
        imgui.same_line()
        if imgui.small_button("Delete"):
            s.delete_selected()
        if imgui.button("Pivot constraint from selection"):
            s.add_pivot_constraint()
        if imgui.is_item_hovered():
            imgui.set_tooltip("Select the anchor, then Ctrl+click the swinging object.\n"
                              "Adds an Empty with a Generic constraint (First=anchor, Second=swinging).")
        imgui.end_disabled()
        if not s.can_edit:
            imgui.text_disabled("Switch to Edit mode (Tab) to add or change objects.")
        imgui.separator()
        imgui.begin_child("tree")
        for r in list(s.scene.roots):
            self._node(r)
        imgui.end_child()
        imgui.end()

    def _node(self, o: SceneObject):
        s = self.s
        flags = imgui.TreeNodeFlags_.open_on_arrow | imgui.TreeNodeFlags_.default_open
        if not o.children:
            flags |= imgui.TreeNodeFlags_.leaf
        if o in s.selection:
            flags |= imgui.TreeNodeFlags_.selected
        tag = {"group": "[G] ", "empty": "[E] ", "mesh": "[M] "}.get(o.kind, "")
        phys = ""
        if o.rigid_body:
            phys = " (A)" if o.body_type == "active" else " (P)"
        if o.constraint is not None:
            phys += " (C)"
        if o.modifiers:
            phys += " +mod"
        open_ = imgui.tree_node_ex(f"{tag}{o.name}{phys}###obj{o.id}", flags)
        if imgui.is_item_clicked():
            s.select(o, additive=imgui.get_io().key_ctrl)
        if s.can_edit and imgui.begin_popup_context_item(f"ctx{o.id}"):
            if imgui.menu_item("Parent selected to this", "", False)[0]:
                for sel in list(s.selection):
                    if sel is not o:
                        s.reparent(sel, o)
            if o.parent is not None and imgui.menu_item("Unparent", "", False)[0]:
                s.reparent(o, None)
            if imgui.menu_item("Duplicate", "", False)[0]:
                s.selection = [o]
                s.duplicate_selected()
            if imgui.menu_item("Delete", "", False)[0]:
                s.selection = [o]
                s.delete_selected()
            imgui.end_popup()
        if open_:
            for c in list(o.children):
                self._node(c)
            imgui.tree_pop()

    # ----------------------------------------------------------- properties
    def properties(self):
        s = self.s
        imgui.set_next_window_pos((280, 30), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((330, 640), imgui.Cond_.first_use_ever)
        imgui.begin("Properties")
        o = s.primary
        if o is None:
            imgui.text_disabled("Nothing selected. Click an object in the view or the list.")
            imgui.end()
            return
        if len(s.selection) > 1:
            imgui.text_disabled(f"{len(s.selection)} selected - showing '{o.name}'")
        locked = s.world is not None or not s.can_edit
        if not s.can_edit:
            imgui.text_colored((1.0, 0.8, 0.3, 1.0), "Simulation mode: read-only. Press Tab for Edit mode.")
        elif locked:
            imgui.text_colored((1.0, 0.8, 0.3, 1.0), "Reset (R) to edit transforms / physics")
        imgui.begin_disabled(locked)
        ch, name = imgui.input_text("Name", o.name)
        if ch and name:
            o.name = name
        imgui.text(f"Kind: {o.kind}")
        self._group_selector(o)
        if imgui.collapsing_header("Transform", imgui.TreeNodeFlags_.default_open):
            _, o.position = _vec3("Position", o.position)
            _, o.rotation = _vec3("Rotation (deg)", o.rotation, 0.5)
            _, o.scale = _vec3("Scale", o.scale, 0.02, 0.01, 100.0)
        if o.is_shape and imgui.collapsing_header("Shape", imgui.TreeNodeFlags_.default_open):
            self._shape_params(o)
        if imgui.collapsing_header("Display", imgui.TreeNodeFlags_.default_open):
            if o.is_shape:
                _, o.render = imgui.checkbox("Rendering (off = empty / invisible)", o.render)
                _, o.display = _combo("Draw as", DISPLAY_MODES, o.display)
                _, o.color = imgui.color_edit3("Colour", list(o.color))
            else:
                imgui.text_disabled("Groups and empties are never drawn as solids.")
        if o.kind != "empty":
            self._physics(o)
        if o.kind == "empty":
            self._constraint(o)
        imgui.end_disabled()
        imgui.end()

    def _group_selector(self, o):
        """Shows which group `o` belongs to and lets the user move it into any other group."""
        s = self.s
        none_label = "<none> (scene root)"
        cur = o.parent
        if imgui.begin_combo("Group", cur.name if cur is not None else none_label):
            if imgui.selectable(none_label, cur is None)[0] and cur is not None:
                s.set_group(o, None)
            options = s.groups_for(o)
            if cur is not None and cur not in options:      # parent that is not a Group (e.g. a shape)
                options.insert(0, cur)
            for g in options:
                if imgui.selectable(f"{g.name}###grp{g.id}", g is cur)[0] and g is not cur:
                    s.set_group(o, g)
            if not options:
                imgui.text_disabled("No groups yet - select objects and press Group.")
            imgui.end_combo()
        if cur is not None:
            imgui.text_disabled(s.group_path(o))
        imgui.separator()

    def _shape_params(self, o):
        p = o.params
        if o.kind == "mesh":
            n = len(o.mesh.verts) if o.mesh is not None else 0
            imgui.text_disabled(f"Editable mesh, {n} vertices. Shape it with the Edit Tools window.")
        elif o.kind == "cube":
            _, v = _vec3("Size", p["size"], 0.02, 0.01, 100.0)
            p["size"] = list(v)
        elif o.kind == "sphere":
            _, p["radius"] = imgui.drag_float("Radius", p["radius"], 0.01, 0.01, 50.0)
        elif o.kind in ("cylinder", "cone"):
            _, p["radius"] = imgui.drag_float("Radius", p["radius"], 0.01, 0.01, 50.0)
            _, p["height"] = imgui.drag_float("Height", p["height"], 0.01, 0.01, 50.0)
        elif o.kind == "plane":
            ch, v = imgui.drag_float2("Width / Depth", list(p["size"]), 0.02, 0.05, 100.0)
            if ch:
                p["size"] = list(v)
        elif o.kind == "torus":
            _, p["major"] = imgui.drag_float("Major radius", p["major"], 0.01, 0.05, 50.0)
            _, p["minor"] = imgui.drag_float("Tube radius", p["minor"], 0.005, 0.01, 20.0)

    def _physics(self, o):
        if not imgui.collapsing_header("Physics", imgui.TreeNodeFlags_.default_open):
            return
        _, o.rigid_body = imgui.checkbox("Rigid Body", o.rigid_body)
        if not o.rigid_body:
            imgui.text_disabled("Enable Rigid Body to simulate. For a group or model, enable it on the top object.")
            return
        _, o.body_type = _combo("Type", BODY_TYPES, o.body_type)
        if o.body_type == "passive":
            _, o.friction = imgui.slider_float("Friction", o.friction, 0, 2)
            _, o.restitution = imgui.slider_float("Bounciness", o.restitution, 0, 1)
            imgui.text_disabled("Passive: stays where it is; active bodies collide with it.")
            return
        if o.is_shape:
            _, o.mass = imgui.drag_float("Mass (kg)", o.mass, 0.05, 0.001, 10000.0)
        else:
            imgui.text_disabled("Mass = sum of 'Mass' on each shape inside (select a shape to edit).")
        if o.is_shape and o.parent is not None:
            imgui.text_disabled("(mass counts only when a parent object carries the Rigid Body)")
        _, o.friction = imgui.slider_float("Friction", o.friction, 0, 2)
        _, o.restitution = imgui.slider_float("Bounciness", o.restitution, 0, 1)
        _, o.linear_damping = imgui.slider_float("Linear damping", o.linear_damping, 0, 2)
        _, o.angular_damping = imgui.slider_float("Angular damping", o.angular_damping, 0, 2)
        _, o.use_gravity = imgui.checkbox("Use gravity", o.use_gravity)
        imgui.separator_text("Directional force (N)")
        _, o.force = _vec3("Force", o.force, 0.1)
        _, o.force_local = imgui.checkbox("Force in local axes", o.force_local)
        imgui.separator_text("Angular force (N*m)")
        _, o.torque = _vec3("Torque", o.torque, 0.05)
        _, o.torque_local = imgui.checkbox("Torque in local axes", o.torque_local)
        imgui.separator_text("Initial motion")
        _, o.initial_velocity = _vec3("Velocity (m/s)", o.initial_velocity, 0.1)
        _, o.initial_angular_velocity = _vec3("Spin (deg/s)", o.initial_angular_velocity, 1.0)

    # ----------------------------------------------------------- constraint
    def _constraint(self, o):
        if not imgui.collapsing_header("Rigid Body Constraint", imgui.TreeNodeFlags_.default_open):
            return
        from ..core.scene import ConstraintSettings
        if o.constraint is None:
            if imgui.button("Add Rigid Body Constraint"):
                o.constraint = ConstraintSettings()
            imgui.text_disabled("Place this Empty at the pivot and rotate it so its axes\n"
                                "line up with the directions the joint should turn about.")
            return
        c = o.constraint
        if imgui.button("Remove constraint"):
            o.constraint = None
            return
        ch, t = _combo("Type", CONSTRAINT_TYPES, c.type)
        if ch:
            if t == "GENERIC":
                c.type = t
            else:
                c.apply_preset(t)
        _, c.disable_collisions = imgui.checkbox("Disable collisions between the two", c.disable_collisions)
        imgui.separator_text("Objects")
        others = [x for x in self.s.scene.all_objects() if x is not o and x.kind != "empty"]
        for label, attr in (("First (anchor)", "object1"), ("Second (moving)", "object2")):
            cur = self.s.scene.get(getattr(c, attr))
            if imgui.begin_combo(label, cur.name if cur else "<none>"):
                if imgui.selectable("<none>", cur is None)[0]:
                    setattr(c, attr, None)
                for x in others:
                    if imgui.selectable(f"{x.name}###{attr}{x.id}", x is cur)[0]:
                        setattr(c, attr, x.id)
                imgui.end_combo()
        if self.s.primary and len(self.s.selection) >= 2 and imgui.small_button("Use the last two selected"):
            a, b = self.s.selection[-3:-1] if self.s.selection[-1] is o else self.s.selection[-2:]
            c.object1, c.object2 = a.id, b.id
        if c.type != "GENERIC":
            imgui.text_disabled("Switch Type to Generic to edit the limits.")
        imgui.begin_disabled(c.type != "GENERIC")
        imgui.separator_text("Limits - Linear (m)")
        imgui.text_disabled("checked = limited to Lower..Upper (0 and 0 = locked); unchecked = free")
        for i in range(3):
            _, c.use_limit_lin[i] = imgui.checkbox(f"{AXES[i]}##lin{i}", c.use_limit_lin[i])
            imgui.same_line()
            imgui.set_next_item_width(80)
            _, c.lin_lower[i] = imgui.drag_float(f"Lower##ll{i}", c.lin_lower[i], 0.01)
            imgui.same_line()
            imgui.set_next_item_width(80)
            _, c.lin_upper[i] = imgui.drag_float(f"Upper##lu{i}", c.lin_upper[i], 0.01)
        imgui.separator_text("Limits - Angular (deg)")
        for i in range(3):
            _, c.use_limit_ang[i] = imgui.checkbox(f"{AXES[i]}##ang{i}", c.use_limit_ang[i])
            imgui.same_line()
            imgui.set_next_item_width(80)
            _, c.ang_lower[i] = imgui.drag_float(f"Lower##al{i}", c.ang_lower[i], 0.5, -180.0, 180.0)
            imgui.same_line()
            imgui.set_next_item_width(80)
            _, c.ang_upper[i] = imgui.drag_float(f"Upper##au{i}", c.ang_upper[i], 0.5, -180.0, 180.0)
        imgui.end_disabled()
        imgui.separator_text("Servo drive (motor)")
        imgui.text_disabled("Holds the joint at / moves it to Target, like a robot actuator.\n"
                            "Degrees, relative to the pose when Play is pressed.\n"
                            "Tip: drive X or Z; the middle axis Y only measures -90..90.")
        for i in range(3):
            _, c.use_drive_ang[i] = imgui.checkbox(f"{AXES[i]}##drive{i}", c.use_drive_ang[i])
            if c.use_drive_ang[i]:
                imgui.same_line()
                imgui.set_next_item_width(90)
                _, c.drive_target[i] = imgui.drag_float(f"Target##dt{i}", c.drive_target[i], 0.5, -360.0, 360.0)
                imgui.indent()
                imgui.set_next_item_width(90)
                _, c.drive_max_torque[i] = imgui.drag_float(f"Max torque (N*m)##dm{i}", c.drive_max_torque[i],
                                                            1.0, 0.0, 100000.0)
                imgui.set_next_item_width(90)
                _, c.drive_max_speed[i] = imgui.drag_float(f"Max speed (deg/s)##ds{i}", c.drive_max_speed[i],
                                                           1.0, 1.0, 3600.0)
                imgui.unindent()
        if imgui.button("Make Universal Joint (lock Y, free X and Z)"):
            c.type = "GENERIC"
            c.use_limit_lin = [True, True, True]
            c.lin_lower, c.lin_upper = [0.0] * 3, [0.0] * 3
            c.use_limit_ang = [False, True, False]
            c.ang_lower[1] = c.ang_upper[1] = 0.0

    # ------------------------------------------------------------ edit tools
    def edit_tools(self):
        """The Edit Tools window (Edit mode only): tools, selection modes, mesh operations, modifiers."""
        s = self.s
        if not s.can_edit:
            return
        imgui.set_next_window_pos((1040, 30), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((350, 720), imgui.Cond_.first_use_ever)
        imgui.begin("Edit Tools")
        o = s.primary
        imgui.separator_text("Tool")
        tools = (("select", "Select (Q)"), ("move", "Move (W)"), ("rotate", "Rotate (E)"),
                 ("scale", "Scale (R)"), ("transform", "Transform (T)"))
        for n, (tool, label) in enumerate(tools):
            if imgui.radio_button(label, s.edit_tool == tool):
                s.set_tool(tool)
            if n % 3 != 2 and n != len(tools) - 1:
                imgui.same_line()
        imgui.text_disabled({
            "select": "Click to select. Ctrl+click adds. In vertex / edge / face\nmode, drag a box to select several.",
            "move": "Drag the object, or an arrow, to move it.",
            "rotate": "Drag a ring to rotate about that axis,\nor drag the object to rotate it freely.",
            "scale": "Drag an arrow to stretch along that axis,\ndrag the object (or use the wheel) to scale evenly.",
            "transform": "Move + rotate + scale together: arrows, rings,\nwheel to resize, wheel-press to rotate.",
        }[s.edit_tool])

        imgui.separator_text("Select")
        modes = (("object", "Object (0)"), ("vertex", "Vertex (1)"), ("edge", "Edge (2)"), ("face", "Face (3)"))
        for n, (mode, label) in enumerate(modes):
            if imgui.radio_button(label, s.select_mode == mode):
                s.set_select_mode(mode)
            if n % 2 == 0:
                imgui.same_line()
        if imgui.small_button("All (A)"):
            s.select_all()
        imgui.same_line()
        if imgui.small_button("None (Alt+A)"):
            s.select_none()
        imgui.same_line()
        if imgui.small_button("Invert (Ctrl+I)"):
            s.select_invert()
        mesh = s.comp_mesh()
        if s.select_mode != "object" and mesh is not None:
            total = len(s.comp.universe(mesh))
            imgui.text(f"{len(s.comp)} of {total} {s.select_mode}(s) selected")
        else:
            imgui.text(f"{len(s.selection)} object(s) selected")
            if o is not None and o.is_shape:
                imgui.text_disabled("Vertex / edge / face modes turn a primitive into an editable mesh.")

        imgui.separator_text("Transform selection")
        _, mv = imgui.drag_float3("Move by (m)", [float(x) for x in self.mv], 0.05)
        self.mv = [float(x) for x in mv]
        if imgui.button("Apply move"):
            s.numeric_move(self.mv)
        imgui.set_next_item_width(60)
        _, self.rot_axis = imgui.combo("##rotaxis", self.rot_axis, ["X", "Y", "Z"])
        imgui.same_line()
        imgui.set_next_item_width(110)
        _, self.rot_deg = imgui.drag_float("Rotate (deg)", self.rot_deg, 0.5, -360.0, 360.0)
        imgui.same_line()
        if imgui.button("Apply##rot"):
            s.numeric_rotate(self.rot_axis, self.rot_deg)
        imgui.set_next_item_width(170)
        _, self.scale_f = imgui.drag_float("Scale by", self.scale_f, 0.01, 0.01, 100.0)
        imgui.same_line()
        if imgui.button("Apply##scl"):
            s.numeric_scale(self.scale_f)
        imgui.text_disabled("Local axes; components rotate / scale about their centre.")

        imgui.separator_text("Mesh")
        if o is None or not o.is_shape:
            imgui.text_disabled("Select a shape to edit its mesh and modifiers.")
            imgui.end()
            return
        if o.kind != "mesh":
            if imgui.button("Convert to editable mesh"):
                s.convert_to_mesh(o)
        elif mesh is not None:
            imgui.text(f"{len(mesh.verts)} vertices, {len(mesh.edges())} edges, {len(mesh.faces)} faces")
        comp_ready = s.select_mode in ("edge", "face") and mesh is not None and len(s.comp) > 0
        imgui.begin_disabled(not comp_ready)
        imgui.set_next_item_width(120)
        _, s.extrude_distance = imgui.drag_float("Distance##ext", s.extrude_distance, 0.01, -20.0, 20.0)
        imgui.same_line()
        if imgui.button("Extrude (Ctrl+E)"):
            s.extrude_selected()
        imgui.end_disabled()
        imgui.begin_disabled(s.select_mode == "object" or mesh is None or len(s.comp) == 0)
        if imgui.button("Delete (X)"):
            s.delete_components()
        imgui.end_disabled()
        imgui.same_line()
        imgui.begin_disabled(mesh is None)
        if imgui.button("Flip normals"):
            s.flip_normals()
        imgui.end_disabled()
        if s.select_mode == "vertex":
            imgui.text_disabled("Extrude needs edge or face mode (press 2 or 3).")

        imgui.separator_text("Modifiers")
        for kind in modifiers.TYPES:
            if imgui.small_button(f"+ {modifiers.LABELS[kind]}"):
                s.add_modifier(kind, o)
            imgui.same_line()
        imgui.new_line()
        for i in range(len(o.modifiers)):
            if i < len(o.modifiers) and self._modifier(o, i, o.modifiers[i]):
                break
        if o.modifiers:
            if imgui.button("Apply all modifiers"):
                s.apply_modifiers(o)
            imgui.same_line()
            imgui.text_disabled("(bakes them into the mesh)")
            for note in modifiers.evaluate_cached(s.scene, o).notes:
                imgui.text_colored((1.0, 0.7, 0.3, 1.0), note)
        else:
            imgui.text_disabled("Array repeats the shape, Mirror reflects it,\nBoolean cuts / joins / intersects with another shape.")
        imgui.end()

    def _modifier(self, o, i, m):
        """One modifier's controls. Returns True when the stack changed shape (the caller stops iterating)."""
        s = self.s
        before = json.dumps(m, sort_keys=True)
        imgui.push_id(i)
        imgui.separator()
        _, m["enabled"] = imgui.checkbox(f"{modifiers.LABELS.get(m.get('type'), '?')}##en", m.get("enabled", True))
        imgui.same_line()
        changed_stack = False
        if imgui.small_button("Up"):
            changed_stack = s.move_modifier(i, -1, o)
        imgui.same_line()
        if imgui.small_button("Down"):
            changed_stack = s.move_modifier(i, 1, o) or changed_stack
        imgui.same_line()
        if imgui.small_button("Remove"):
            changed_stack = s.remove_modifier(i, o) or changed_stack
        if not changed_stack:
            t = m.get("type")
            if t == "array":
                _, m["count"] = imgui.drag_int("Count", int(m["count"]), 0.2, 1, modifiers.MAX_COUNT)
                _, m["use_relative"] = imgui.checkbox("Relative offset", m["use_relative"])
                if m["use_relative"]:
                    ch, v = _vec3("Factor", m["relative"], 0.01)
                    m["relative"] = [float(x) for x in v]
                _, m["use_constant"] = imgui.checkbox("Constant offset", m["use_constant"])
                if m["use_constant"]:
                    ch, v = _vec3("Distance", m["constant"], 0.02)
                    m["constant"] = [float(x) for x in v]
            elif t == "mirror":
                for k in range(3):
                    _, m["axis"][k] = imgui.checkbox(f"{AXES[k]}##mir{k}", m["axis"][k])
                    if k < 2:
                        imgui.same_line()
                imgui.text_disabled("Mirrors across the object's own axes (through its origin).")
            elif t == "boolean":
                _, m["operation"] = _combo("Operation", modifiers.OPERATIONS, m["operation"])
                others = [x for x in s.scene.all_objects() if x is not o and x.is_shape]
                cur = s.scene.get(m["operand"]) if m.get("operand") is not None else None
                if imgui.begin_combo("Operand", cur.name if cur is not None else "<choose an object>"):
                    for x in others:
                        if imgui.selectable(f"{x.name}###opd{x.id}", x is cur)[0]:
                            m["operand"] = x.id
                    if not others:
                        imgui.text_disabled("Add another shape first.")
                    imgui.end_combo()
                _, m["hide_operand"] = imgui.checkbox("Show operand as outline", m["hide_operand"])
                imgui.text_disabled("Works best on closed shapes (not planes).")
        imgui.pop_id()
        if not changed_stack and json.dumps(m, sort_keys=True) != before:
            s.note("Edit modifier", coalesce=True)
            s.dirty = True
        return changed_stack

    # ---------------------------------------------------------- joint drives
    def joint_drives(self):
        """Live sliders for every servo-driven joint (e.g. the six axes of the robot arm)."""
        s = self.s
        imgui.set_next_window_pos((620, 30), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((430, 300), imgui.Cond_.first_use_ever)
        imgui.begin("Joint drives")
        drives = s.driven_axes()
        if s.world is None:
            imgui.text_disabled("Press Play, then move the joints here.\n"
                                "Start targets: Properties > constraint > Servo drive.")
        elif not drives:
            imgui.text_disabled("No constraint has a servo drive.")
        else:
            _, s.drive_demo = imgui.checkbox("Demo motion", s.drive_demo)
            imgui.same_line()
            if imgui.button("Home"):
                s.drive_demo = False
                s.home_drives()
            imgui.text_disabled("Slider = target angle, 'now' = actual angle (deg, relative to the start pose)")
            for n, (j, i) in enumerate(drives):
                cs = j.cs
                lo, hi = (cs.ang_lower[i], cs.ang_upper[i]) if cs.use_limit_ang[i] else (-180.0, 180.0)
                imgui.set_next_item_width(170)
                changed, v = imgui.slider_float(f"##drv{n}", j.target[i], lo, hi, "%.0f")
                if changed:
                    j.target[i] = v
                    s.drive_demo = False
                imgui.same_line()
                imgui.text(f"{j.name}" if i == 2 else f"{j.name} [{AXES[i]}]")
                imgui.text_disabled(f"      now {j.angles_deg()[i]:7.1f}")
        imgui.end()

    # ------------------------------------------------------------------ log
    def log_window(self):
        if not self.show_log:
            return
        imgui.set_next_window_pos((620, 560), imgui.Cond_.first_use_ever)
        imgui.set_next_window_size((420, 150), imgui.Cond_.first_use_ever)
        expanded, self.show_log = imgui.begin("Log", True)
        if expanded:
            for line in self.s.log_lines[-60:]:
                imgui.text_wrapped(line)
            if imgui.get_scroll_y() >= imgui.get_scroll_max_y():
                imgui.set_scroll_here_y(1.0)
        imgui.end()

    def draw(self, app):
        self.menu_bar(app)
        self.toolbar()
        self.outliner()
        self.properties()
        self.edit_tools()
        self.joint_drives()
        self.painter_panel.draw(app)
        self.log_window()
