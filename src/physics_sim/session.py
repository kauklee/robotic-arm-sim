"""Application state without any GUI / GL: the scene, the running world, selection, editing
commands and the simulation lifecycle (stopped -> playing -> paused -> reset)."""
from __future__ import annotations

import json
import math
import os
import time

import numpy as np

from .core import arm_paint, gizmo, modifiers, presets, shapes
from .core import mesh as meshlib
from .core.mathutil import quat_to_matrix
from .core.camera import OrbitCamera
from .core.physics import PhysicsWorld
from .core.scene import ConstraintSettings, Scene, SceneObject


MODES = ("simulate", "edit")
TOOLS = ("select", "move", "rotate", "scale", "transform")
SELECT_MODES = ("object", "vertex", "edge", "face")


class Session:
    def __init__(self):
        self.scene = Scene()
        self.world: PhysicsWorld | None = None
        self.running = False
        self.camera = OrbitCamera()
        self.selection: list[SceneObject] = []
        self.log_lines: list[str] = []
        self.substeps = 8
        self.iterations = 10
        self.time_scale = 1.0
        self.file_path = os.path.abspath("scene.physim.json")
        self.has_path = False                # True once the scene has been saved to / opened from a file
        self.dirty = False
        # transform gizmo
        self.gizmo_space = "local"           # the handles act in the object's own axes (there is no global gizmo)
        self.show_local_gizmo = True
        self.show_world_axes = True
        # simulation / edit mode (Edit stops the simulation; Simulation switches the editing tools off)
        self.mode = "simulate"
        self.edit_tool = "transform"         # select | move | rotate | scale | transform (all handles)
        self.select_mode = "object"          # object | vertex | edge | face
        self.comp = meshlib.Selection()      # selected components of the primary mesh object
        self._comp_id = None
        self.extrude_distance = 0.3
        self.drive_demo = False              # sweep every servo-driven joint back and forth while running
        self.painter: arm_paint.Painter | None = None    # set by the painting example (arm that paints a square)
        # undo / redo (see "history" below)
        self.reset_history()

    # ----------------------------------------------------------------- log
    def log(self, text):
        self.log_lines.append(text)
        del self.log_lines[:-300]

    # ----------------------------------------------------------- selection
    @property
    def primary(self):
        return self.selection[-1] if self.selection else None

    def select(self, obj, additive=False):
        if obj is None:
            if not additive:
                self.selection = []
        elif additive:
            if obj in self.selection:
                self.selection.remove(obj)
            else:
                self.selection.append(obj)
        else:
            self.selection = [obj]

    def _prune_selection(self):
        alive = set(self.scene.all_objects())
        self.selection = [o for o in self.selection if o in alive]

    # ----------------------------------------------------------- simulation
    @property
    def has_world(self):
        return self.world is not None

    @property
    def can_edit(self):
        """Editing (transform tools, add / delete, properties, modifiers, undo) only exists in Edit mode."""
        return self.mode == "edit"

    @property
    def can_play(self):
        return self.mode == "simulate"

    def set_mode(self, mode):
        """Switch between "simulate" and "edit". Entering Edit stops the simulation and puts the scene back
        at its editable (start) pose; entering Simulate drops component selection and the editing tools."""
        if mode not in MODES:
            raise ValueError(f"unknown mode '{mode}'")
        if mode == self.mode:
            return
        if mode == "edit":
            self.reset()
            self.mode = "edit"
        else:
            self.mode = "simulate"
            self.select_mode = "object"
            self.comp.clear()
            self._comp_id = None
        self.log("Edit mode: simulation stopped" if mode == "edit" else "Simulation mode: editing disabled")

    def play(self):
        if self.mode != "simulate":
            self.log("Play is disabled in Edit mode - switch to Simulation mode first")
            return False
        if self.world is None:
            self.world = PhysicsWorld(self.scene)
            for line in self.world.log:
                self.log(line)
            self.log(f"Simulation started: {sum(1 for b in self.world.bodies if b.inv_mass > 0)} active, "
                     f"{sum(1 for b in self.world.bodies if b.inv_mass == 0)} passive, "
                     f"{len(self.world.joints)} constraint(s)")
        self.running = True
        return True

    def pause(self):
        self.running = False

    def toggle(self):
        self.pause() if self.running else self.play()

    def reset(self):
        self.running = False
        self.drive_demo = False
        if self.painter is not None:
            self.painter.on_reset()
        if self.world is not None:
            self.world = None
            self.log("Simulation reset")
        self.scene.reset_sim_poses()
        if self.painter is not None:
            self.painter.observe(self.scene, moving=False)

    def step_once(self, dt=1 / 60):
        if self.world is None and not self.play():
            return
        self.running = False
        self._advance(dt)

    def _advance(self, dt):
        """One simulation step of dt seconds, with the painter steering the arm before it and watching after it."""
        pt = self.painter
        if pt is not None and pt.player is not None:
            pt.control(self.scene, self.world, dt)
        elif self.drive_demo:
            self._drive_demo_pose()
        self.world.step(dt, self.substeps, self.iterations)
        if pt is not None:
            pt.observe(self.scene)

    def update(self, dt):
        """Call once per frame."""
        self.refresh_components()
        if self.running and self.world is not None:
            self._advance(min(dt, 1 / 30) * self.time_scale)
        elif self.painter is not None:
            self.painter.observe(self.scene, moving=False)       # keeps the tip marker current while editing

    def paint_play(self, path=None):
        """Painting example: start the simulation if needed, then move the nozzle along a path."""
        pt = self.painter
        if pt is None:
            return False
        if not self.play():
            return False
        ok, msg = pt.play(self.scene, self.world, path)
        self.log(msg)
        return ok

    def driven_axes(self):
        """[(joint, axis_index)] for every servo-driven axis of the running world."""
        if self.world is None:
            return []
        return [(j, i) for j in self.world.joints for i in range(3) if j.cs.use_drive_ang[i]]

    def _drive_demo_pose(self):
        """Demo motion: every driven axis sweeps sinusoidally, each at its own pace. Limited axes stay
        inside 60 % of their range; free axes (wrist / tool roll) swing +-120 degrees."""
        t = self.world.time
        for n, (j, i) in enumerate(self.driven_axes()):
            cs = j.cs
            if cs.use_limit_ang[i] and cs.ang_upper[i] > cs.ang_lower[i]:
                mid = 0.5 * (cs.ang_lower[i] + cs.ang_upper[i])
                amp = 0.6 * 0.5 * (cs.ang_upper[i] - cs.ang_lower[i])
            else:
                mid, amp = cs.drive_target[i], 120.0
            j.target[i] = mid + amp * math.sin(2 * math.pi * (0.10 + 0.03 * n) * t + 1.3 * n)

    def home_drives(self):
        """Send every driven axis back to its start target."""
        for j, i in self.driven_axes():
            j.target[i] = float(j.cs.drive_target[i])

    # ------------------------------------------------------------- editing
    def _edit(self):
        """Structural edits happen in the editable (reset) state."""
        if self.world is not None:
            self.reset()
        self.dirty = True

    def add(self, kind):
        self._edit()
        self.note(f"Add {kind}")
        o = self.scene.new_object(kind)
        if o.is_shape and kind != "plane":
            o.position = o.position + np.array([0, 0, 0.5])
        if kind == "plane":
            o.rigid_body, o.body_type = True, "passive"
        self.select(o)
        return o

    def add_pivot_constraint(self):
        """Add an Empty carrying a Generic constraint, wired to the two selected objects."""
        self._edit()
        self.note("Add pivot constraint")
        e = self.scene.new_object("empty", "Pivot")
        e.constraint = ConstraintSettings()
        if len(self.selection) >= 2:
            first, second = self.selection[-2], self.selection[-1]
            e.constraint.object1, e.constraint.object2 = first.id, second.id
            e.position = np.array(self.scene.world(second)[0])
        self.select(e)
        return e

    def delete_selected(self):
        self._edit()
        self.note("Delete")
        for o in list(self.selection):
            if o in set(self.scene.all_objects()):
                self.scene.remove(o)
        self.selection = []

    def group_selected(self):
        if len(self.selection) < 1:
            return None
        self._edit()
        self.note("Group")
        g = self.scene.group(self.selection)
        if g:
            self.select(g)
        return g

    def ungroup_selected(self):
        self._edit()
        self.note("Ungroup")
        kids = []
        for o in list(self.selection):
            if o.kind == "group":
                kids += o.children
                self.scene.ungroup(o)
        self._prune_selection()
        self.selection = kids or self.selection

    def duplicate_selected(self):
        self._edit()
        self.note("Duplicate")
        new = [self.scene.duplicate(o) for o in list(self.selection)]
        self.selection = new

    def reparent(self, obj, parent):
        self._edit()
        self.note("Change parent")
        return self.scene.reparent(obj, parent)

    def groups_for(self, obj):
        """Groups obj may be placed in: every group except obj itself and its own descendants."""
        return [g for g in self.scene.all_objects()
                if g.kind == "group" and g is not obj and obj not in g.ancestors()]

    def set_group(self, obj, group):
        """Move obj into `group` (None = scene root), keeping its world position / rotation / size.

        Returns False (and changes nothing) if that would put a group inside itself.
        """
        if group is obj or (group is not None and obj in group.ancestors()):
            return False
        if group is obj.parent:
            return True
        self._edit()
        self.note("Change group")
        return self.scene.reparent(obj, group)

    def group_path(self, obj):
        """'Top / Sub / obj' style path of the groups obj belongs to."""
        return " / ".join([a.name for a in reversed(list(obj.ancestors()))] + [obj.name])

    def selection_tops(self):
        """Selected objects that have no selected ancestor (children follow their parent)."""
        sel = set(self.selection)
        return [o for o in self.selection if not any(a in sel for a in o.ancestors())]

    def new_scene(self):
        self.reset()
        self.scene.clear()
        self.selection = []
        self.painter = None
        self.has_path, self.dirty = False, False
        self.reset_history()

    def load_demo(self, name):
        self.new_scene()
        presets.DEMOS[name](self.scene)
        make_setup = arm_paint.DEMO_PAINTERS.get(name)
        self.painter = arm_paint.Painter(make_setup()) if make_setup else None
        if self.painter is not None:
            self.painter.make_square(self.scene)          # a starter path, so the example works with one click
        self.camera = OrbitCamera()
        cfg = presets.DEMO_SETTINGS.get(name, {})
        for key, val in cfg.get("camera", {}).items():            # some examples frame themselves
            setattr(self.camera, key, np.array(val, dtype=float) if key == "target" else float(val))
        self.substeps = cfg.get("substeps", 8)
        self.iterations = cfg.get("iterations", 10)
        self.reset_history()                 # the demo is the starting point: nothing to undo yet
        self.log(f"Loaded demo: {name}")

    def save(self, path=None):
        """Write the scene. `path` None saves to the current file. Raises on I/O errors."""
        path = os.path.abspath(path or self.file_path)
        if self.world is not None:               # save the editable scene, not the mid-run poses
            self.reset()
        extra = {"painter_setup": self.painter.setup} if self.painter is not None else None
        self.scene.save(path, extra)
        self.file_path, self.has_path, self.dirty = path, True, False
        self.log(f"Saved {path}")

    def load(self, path=None):
        """Open a scene file. A bad file raises and leaves the current scene untouched."""
        path = os.path.abspath(path or self.file_path)
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            raise ValueError("not a Physics Sandbox scene file")
        backup = self._snapshot()
        self.reset()
        try:
            self.scene.load_dict(data)
        except Exception:                        # noqa: BLE001 - put the old scene back, then re-raise
            self.scene.load_dict(json.loads(backup), keep_ids=True)
            raise
        self.selection = []
        self.painter = None
        if isinstance(data.get("painter_setup"), dict):             # a painting scene: bring the painter back
            try:
                self.painter = arm_paint.Painter(data["painter_setup"])
            except (KeyError, TypeError, ValueError) as e:
                self.log(f"Painter setup ignored: {e}")
        self.file_path, self.has_path, self.dirty = path, True, False
        self.reset_history()
        self.log(f"Loaded {path}")

    @property
    def file_name(self):
        return os.path.basename(self.file_path)

    @property
    def last_dir(self):
        """Folder the file dialog opens in: where the scene was last saved / opened, else here."""
        d = os.path.dirname(os.path.abspath(self.file_path))
        return d if os.path.isdir(d) else os.getcwd()

    def window_title(self):
        name = self.file_name if self.has_path else "Untitled"
        return f"{'*' if self.dirty else ''}{name} - Physics Sandbox"

    def frame_selection(self):
        if self.primary is not None:
            self.camera.target = np.array(self.scene.world(self.primary)[0])

    # ------------------------------------------------------------ edit mode: tools
    def set_tool(self, tool):
        if tool not in TOOLS:
            raise ValueError(f"unknown tool '{tool}'")
        self.edit_tool = tool

    def _need_edit(self):
        if not self.can_edit:
            self.log("Editing is disabled in Simulation mode - switch to Edit mode (Tab)")
            return False
        return True

    def comp_object(self):
        """The primary object when it is an editable mesh, else None."""
        o = self.primary
        return o if (o is not None and o.kind == "mesh" and o.mesh is not None) else None

    def comp_mesh(self):
        o = self.comp_object()
        return o.mesh if o is not None else None

    def refresh_components(self):
        """Keep the component selection consistent with the selected object (called every frame)."""
        if self.select_mode == "object":
            return
        o = self.comp_object()
        if o is None or self.mode != "edit":
            self.select_mode = "object"
            self.comp.clear()
            self._comp_id = None
        elif o.id != self._comp_id:
            self.comp = meshlib.Selection(self.select_mode)
            self._comp_id = o.id
        else:
            self.comp.validate(o.mesh)

    def convert_to_mesh(self, obj=None):
        """Turn a primitive into an editable mesh of the same size (modifiers are kept)."""
        obj = obj or self.primary
        if obj is None or not obj.is_shape:
            return False
        if obj.kind == "mesh":
            return True
        if not self._need_edit():
            return False
        self._edit()
        self.note("Convert to mesh")
        obj.mesh = meshlib.from_primitive(obj.kind, obj.params)
        obj.kind, obj.params = "mesh", {}
        self.log(f"'{obj.name}' is now an editable mesh")
        return True

    def set_select_mode(self, mode):
        """Object / Vertex / Edge / Face. A component mode on a primitive converts it to an editable mesh first."""
        if mode not in SELECT_MODES:
            raise ValueError(f"unknown selection mode '{mode}'")
        if mode == "object":
            self.select_mode = "object"
            self.comp.clear()
            self._comp_id = None
            return True
        if not self._need_edit():
            return False
        o = self.primary
        if o is None or not o.is_shape:
            self.log("Select a shape (not a group or empty) to edit its vertices, edges or faces")
            return False
        if o.kind != "mesh" and not self.convert_to_mesh(o):
            return False
        if self.select_mode == "object" or self._comp_id != o.id:
            self.comp = meshlib.Selection(mode)
            self._comp_id = o.id
        else:
            self.comp.convert(o.mesh, mode)
        self.select_mode = mode
        return True

    def mesh_xform(self, obj):
        pos, q, s = self.scene.world(obj)
        return meshlib.Xform(pos, quat_to_matrix(q), s)

    def comp_centroid(self):
        """World position of the selected components' centre, or None."""
        o = self.comp_object()
        if o is None or self.select_mode == "object":
            return None
        return self.comp.centroid_world(o.mesh, self.mesh_xform(o))

    def select_all(self):
        if self.select_mode != "object" and self.comp_mesh() is not None:
            self.comp.select_all(self.comp_mesh())
        else:
            self.selection = list(self.scene.all_objects())

    def select_none(self):
        if self.select_mode != "object":
            self.comp.clear()
        else:
            self.selection = []

    def select_invert(self):
        if self.select_mode != "object" and self.comp_mesh() is not None:
            self.comp.invert(self.comp_mesh())
        else:
            cur = set(self.selection)
            self.selection = [o for o in self.scene.all_objects() if o not in cur]

    def extrude_selected(self, distance=None):
        if not self._need_edit() or self.select_mode == "object" or self.comp_mesh() is None:
            self.log("Extrude: choose Edge or Face mode and select something")
            return False
        self._edit()
        self.note("Extrude")
        try:
            msg = meshlib.extrude(self.comp_mesh(), self.comp, self.extrude_distance if distance is None else distance)
        except ValueError as e:
            self.log(str(e))
            return False
        self.log(msg)
        return True

    def delete_components(self):
        if not self._need_edit() or self.select_mode == "object" or self.comp_mesh() is None:
            return False
        self._edit()
        self.note("Delete components")
        try:
            self.log(meshlib.delete_selected(self.comp_mesh(), self.comp))
        except ValueError as e:
            self.log(str(e))
            return False
        return True

    def flip_normals(self):
        m = self.comp_mesh()
        if m is None or not self._need_edit():
            return False
        self._edit()
        self.note("Flip normals")
        meshlib.flip_normals(m)
        return True

    # numeric transforms: the same tools as the mouse, typed in (act on objects, or on components)
    def numeric_move(self, delta):
        if not self._need_edit():
            return False
        delta = np.asarray(delta, dtype=float)
        self._edit()
        self.note("Move")
        o = self.comp_object()
        if self.select_mode != "object" and o is not None:
            ids = self.comp.verts(o.mesh)
            xf = self.mesh_xform(o)
            o.mesh.set_world(ids, xf, xf.to_world(o.mesh.verts[ids]) + delta)
        else:
            for t in self.selection_tops():
                gizmo.translate(self.scene, t, delta)
        return True

    def numeric_rotate(self, axis_i, degrees):
        """Rotate about the object's own axis `axis_i` (through its origin, or the component centroid)."""
        if not self._need_edit():
            return False
        self._edit()
        self.note("Rotate")
        ang = math.radians(degrees)
        o = self.comp_object()
        if self.select_mode != "object" and o is not None:
            ids = self.comp.verts(o.mesh)
            xf = self.mesh_xform(o)
            W = xf.to_world(o.mesh.verts[ids])
            if len(ids):
                o.mesh.set_world(ids, xf, meshlib.rotate_points(W, W.mean(axis=0), xf.R[:, axis_i], ang))
        else:
            for t in self.selection_tops():
                R = quat_to_matrix(self.scene.world(t)[1])
                gizmo.rotate_world(self.scene, t, R[:, axis_i], ang)
        return True

    def numeric_scale(self, factor):
        if not self._need_edit():
            return False
        factor = max(float(factor), 1e-3)
        self._edit()
        self.note("Scale")
        o = self.comp_object()
        if self.select_mode != "object" and o is not None:
            ids = self.comp.verts(o.mesh)
            xf = self.mesh_xform(o)
            W = xf.to_world(o.mesh.verts[ids])
            if len(ids):
                o.mesh.set_world(ids, xf, meshlib.scale_points(W, W.mean(axis=0), factor))
        else:
            for t in self.selection_tops():
                gizmo.scale_object(t, factor)
        return True

    # modifiers
    def add_modifier(self, kind, obj=None):
        obj = obj or self.primary
        if obj is None or not obj.is_shape or not self._need_edit():
            return None
        self._edit()
        self.note(f"Add {modifiers.LABELS[kind]} modifier")
        m = modifiers.new_modifier(kind)
        if kind == "boolean":                       # pre-pick the other selected shape as the operand
            for other in reversed(self.selection):
                if other is not obj and other.is_shape:
                    m["operand"] = other.id
                    break
        obj.modifiers.append(m)
        return m

    def remove_modifier(self, index, obj=None):
        obj = obj or self.primary
        if obj is None or not self._need_edit() or not 0 <= index < len(obj.modifiers):
            return False
        self._edit()
        self.note("Remove modifier")
        del obj.modifiers[index]
        return True

    def move_modifier(self, index, step, obj=None):
        obj = obj or self.primary
        j = index + step
        if obj is None or not self._need_edit() or not (0 <= index < len(obj.modifiers) and 0 <= j < len(obj.modifiers)):
            return False
        self._edit()
        self.note("Reorder modifiers")
        obj.modifiers[index], obj.modifiers[j] = obj.modifiers[j], obj.modifiers[index]
        return True

    def apply_modifiers(self, obj=None):
        obj = obj or self.primary
        if obj is None or not obj.modifiers or not self._need_edit():
            return False
        self._edit()
        self.note("Apply modifiers")
        self.log(modifiers.apply_all(self.scene, obj))
        return True

    # ------------------------------------------------------------------ history
    # Undo / redo works on whole-scene snapshots. Instead of every edit having to remember to save a
    # snapshot, commit_history() (called once per frame by the UI) compares the scene with the last
    # committed state and, if it changed, files the old state as one undo step. The UI passes hold=True
    # while a mouse button / widget is active, so a whole drag becomes ONE step.
    HISTORY_LIMIT = 100
    COALESCE_SECONDS = 0.8

    @staticmethod
    def _json_default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        raise TypeError(f"not serialisable: {type(o).__name__}")

    def _snapshot(self):
        return json.dumps(self.scene.to_dict(), sort_keys=True, default=self._json_default)

    def _selection_ids(self):
        return [o.id for o in self.selection]

    def reset_history(self):
        """Forget all undo / redo steps and take the current scene as the starting point."""
        self.undo_stack: list[tuple[str, list[int], str]] = []     # (state before, selection before, label)
        self.redo_stack: list[tuple[str, list[int], str]] = []
        self._committed = self._snapshot()
        self._committed_sel = self._selection_ids()
        self._note: tuple[str, bool] | None = None
        self._last_label: str | None = None
        self._last_time = 0.0

    def note(self, label, coalesce=False):
        """Name the edit that is about to be committed. coalesce=True lets quick repeats (mouse-wheel
        resizing) merge into one undo step."""
        self._note = (label, coalesce)

    def commit_history(self, hold=False, now=None):
        """File any change since the last commit as an undo step. Returns True if one was made."""
        if hold or self.world is not None:       # not while dragging, nor while a simulation exists
            return False
        cur = self._snapshot()
        if cur == self._committed:
            self._committed_sel = self._selection_ids()      # selection changes are not undo steps
            self._note = None
            return False
        label, coalesce = self._note or ("Edit", False)
        t = time.monotonic() if now is None else now
        merge = (coalesce and self.undo_stack and self._last_label == label
                 and t - self._last_time < self.COALESCE_SECONDS)
        if not merge:
            self.undo_stack.append((self._committed, self._committed_sel, label))
            del self.undo_stack[:-self.HISTORY_LIMIT]
        self.redo_stack.clear()
        self._committed, self._committed_sel = cur, self._selection_ids()
        self._last_label = label if coalesce else None
        self._last_time = t
        self._note = None
        self.dirty = True
        return True

    def can_undo(self):
        return bool(self.undo_stack)

    def can_redo(self):
        return bool(self.redo_stack)

    def undo_label(self):
        return self.undo_stack[-1][2] if self.undo_stack else None

    def redo_label(self):
        return self.redo_stack[-1][2] if self.redo_stack else None

    def _restore(self, state, selection_ids):
        if self.world is not None:               # leave the simulation: undo edits the editable scene
            self.reset()
        self.scene.load_dict(json.loads(state), keep_ids=True)
        self.selection = [o for o in (self.scene.get(i) for i in selection_ids) if o is not None]
        self.comp.clear()                        # component indices may not exist in the restored mesh
        self._comp_id = None
        self._committed, self._committed_sel = state, list(selection_ids)
        self._last_label = None
        self._note = None
        self.dirty = True

    def undo(self):
        """Undo the last edit. Returns its label, or None if there was nothing to undo."""
        self.commit_history()                    # an edit made this very frame is undone first
        if not self.undo_stack:
            return None
        before, sel, label = self.undo_stack.pop()
        self.redo_stack.append((self._committed, self._committed_sel, label))
        self._restore(before, sel)
        self.log(f"Undo: {label}")
        return label

    def redo(self):
        if not self.redo_stack:
            return None
        after, sel, label = self.redo_stack.pop()
        self.undo_stack.append((self._committed, self._committed_sel, label))
        self._restore(after, sel)
        self.log(f"Redo: {label}")
        return label
