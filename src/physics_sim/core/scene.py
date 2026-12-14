"""Scene graph: objects (primitives, groups, empties), constraint settings, save / load."""
from __future__ import annotations

import copy
import json
import os

import numpy as np

from . import shapes
from .mesh import EditMesh, box as _box_mesh
from .mathutil import (quat_conj, quat_from_euler_deg, quat_mul, quat_rotate,
                       quat_to_euler_deg)

BODY_TYPES = ("active", "passive")
DISPLAY_MODES = ("solid", "wire", "solid+wire")
CONSTRAINT_TYPES = ("FIXED", "POINT", "HINGE", "SLIDER", "PISTON", "GENERIC")


class ConstraintSettings:
    """Rigid body constraint carried by an Empty (mirrors Blender's panel).

    Limits: a checked axis is *limited* to [lower, upper] (lower == upper locks it);
    an unchecked axis is free. Angles are degrees, Euler XYZ in the frame of the empty.
    """

    def __init__(self):
        self.type = "GENERIC"
        self.object1: int | None = None   # "First" (usually the passive anchor)
        self.object2: int | None = None   # "Second" (usually the active, moving object)
        self.disable_collisions = True
        self.use_limit_lin = [True, True, True]
        self.lin_lower = [0.0, 0.0, 0.0]
        self.lin_upper = [0.0, 0.0, 0.0]
        self.use_limit_ang = [False, False, False]
        self.ang_lower = [-45.0, -45.0, -45.0]
        self.ang_upper = [45.0, 45.0, 45.0]
        # servo drive (motor) per angular axis: holds / moves the joint to a target angle, like a robot actuator.
        # Targets are degrees relative to the pose when Play is pressed. Prefer X or Z for driven axes
        # (the Euler middle axis Y only measures -90..+90 degrees).
        self.use_drive_ang = [False, False, False]
        self.drive_target = [0.0, 0.0, 0.0]
        self.drive_max_torque = [100.0, 100.0, 100.0]       # N*m
        self.drive_max_speed = [90.0, 90.0, 90.0]           # deg/s

    def apply_preset(self, ctype: str):
        """Fill the limits for a non-generic type (the user may then switch to GENERIC and edit)."""
        self.type = ctype
        T, F = True, False
        lin = {"FIXED": [T, T, T], "POINT": [T, T, T], "HINGE": [T, T, T],
               "SLIDER": [F, T, T], "PISTON": [F, T, T]}.get(ctype)
        ang = {"FIXED": [T, T, T], "POINT": [F, F, F], "HINGE": [T, T, F],
               "SLIDER": [T, T, T], "PISTON": [F, T, T]}.get(ctype)
        if lin is None:
            return
        self.use_limit_lin, self.use_limit_ang = lin, ang
        self.lin_lower, self.lin_upper = [0.0] * 3, [0.0] * 3
        for i in range(3):
            if ang[i]:
                self.ang_lower[i] = self.ang_upper[i] = 0.0

    def to_dict(self):
        return copy.deepcopy(self.__dict__)

    @classmethod
    def from_dict(cls, d):
        c = cls()
        c.__dict__.update(copy.deepcopy(d))
        return c


class SceneObject:
    def __init__(self, oid: int, name: str, kind: str):
        self.id = oid
        self.name = name
        self.kind = kind                       # a primitive kind, "mesh" (editable), "group" or "empty"
        self.params = shapes.default_params(kind) if kind in shapes.KINDS else {}
        self.position = np.zeros(3)
        self.rotation = np.zeros(3)            # Euler XYZ, degrees
        self.scale = np.ones(3)
        self.color = [0.55, 0.65, 0.85]
        self.render = self.is_shape            # empties never render
        self.display = "solid"
        self.mesh: EditMesh | None = None      # geometry of an editable mesh (kind == "mesh")
        self.modifiers: list[dict] = []        # modifier stack (see core/modifiers.py)
        self.parent: SceneObject | None = None
        self.children: list[SceneObject] = []
        # physics
        self.rigid_body = False
        self.body_type = "active"
        self.mass = 1.0
        self.friction = 0.5
        self.restitution = 0.2
        self.linear_damping = 0.02
        self.angular_damping = 0.05
        self.use_gravity = True
        self.force = np.zeros(3)               # constant directional force (N)
        self.force_local = False
        self.torque = np.zeros(3)              # constant angular force (N*m)
        self.torque_local = False
        self.initial_velocity = np.zeros(3)
        self.initial_angular_velocity = np.zeros(3)   # degrees / second
        self.constraint: ConstraintSettings | None = None
        # runtime pose override while simulating
        self.sim_pos: np.ndarray | None = None
        self.sim_quat: np.ndarray | None = None

    @property
    def is_shape(self):
        return self.kind in shapes.KINDS or self.kind == "mesh"

    def local_quat(self):
        return quat_from_euler_deg(self.rotation)

    def ancestors(self):
        p = self.parent
        while p is not None:
            yield p
            p = p.parent

    def walk(self):
        yield self
        for c in self.children:
            yield from c.walk()

    _FIELDS = ("name", "kind", "render", "display", "rigid_body", "body_type", "mass", "friction",
               "restitution", "linear_damping", "angular_damping", "use_gravity",
               "force_local", "torque_local")
    _VECS = ("position", "rotation", "scale", "force", "torque", "initial_velocity",
             "initial_angular_velocity")

    def to_dict(self):
        d = {k: getattr(self, k) for k in self._FIELDS}
        d.update({k: [float(x) for x in getattr(self, k)] for k in self._VECS})
        d["id"] = self.id
        d["params"] = copy.deepcopy(self.params)
        d["color"] = list(self.color)
        if self.mesh is not None:
            d["mesh"] = self.mesh.to_dict()
        if self.modifiers:
            d["modifiers"] = copy.deepcopy(self.modifiers)
        d["constraint"] = self.constraint.to_dict() if self.constraint else None
        d["children"] = [c.to_dict() for c in self.children]
        return d


def _obj_from_dict(d, scene, parent):
    if scene._keep_ids and d.get("id") is not None:      # undo / redo: objects keep their identity
        oid = d["id"]
        scene._next_id = max(scene._next_id, oid + 1)
    else:
        oid = scene._take_id()
    o = SceneObject(oid, d["name"], d["kind"])
    for k in SceneObject._FIELDS:
        if k in d:
            setattr(o, k, d[k])
    for k in SceneObject._VECS:
        if k in d:
            setattr(o, k, np.array(d[k], dtype=float))
    o.params = copy.deepcopy(d.get("params", o.params))
    o.color = list(d.get("color", o.color))
    if isinstance(d.get("mesh"), dict):
        o.mesh = EditMesh.from_dict(d["mesh"])
    if o.kind == "mesh" and o.mesh is None:
        o.mesh = _box_mesh()
    o.modifiers = copy.deepcopy(d.get("modifiers", []))
    if d.get("constraint"):
        o.constraint = ConstraintSettings.from_dict(d["constraint"])
    o._old_id = d.get("id")
    scene._attach(o, parent)
    for cd in d.get("children", []):
        _obj_from_dict(cd, scene, o)
    return o


class Scene:
    def __init__(self):
        self.roots: list[SceneObject] = []
        self.gravity = np.array([0.0, 0.0, -9.81])
        self.ground_enabled = True
        self.ground_z = 0.0
        self.ground_friction = 0.6
        self.ground_restitution = 0.2
        self.cursor = np.zeros(3)             # where new objects are placed
        self._next_id = 1
        self._keep_ids = False

    # ---------------------------------------------------------- bookkeeping
    def _take_id(self):
        i = self._next_id
        self._next_id += 1
        return i

    def _attach(self, obj, parent):
        obj.parent = parent
        (parent.children if parent else self.roots).append(obj)

    def all_objects(self):
        for r in self.roots:
            yield from r.walk()

    def get(self, oid):
        for o in self.all_objects():
            if o.id == oid:
                return o
        return None

    def unique_name(self, base):
        names = {o.name for o in self.all_objects()}
        if base not in names:
            return base
        i = 1
        while f"{base}.{i:03d}" in names:
            i += 1
        return f"{base}.{i:03d}"

    # -------------------------------------------------------------- creation
    def new_object(self, kind, name=None, position=None, parent=None, **attrs) -> SceneObject:
        label = {"group": "Group", "empty": "Empty", "mesh": "Mesh"}.get(kind) or shapes.LABELS[kind].split()[0]
        o = SceneObject(self._take_id(), self.unique_name(name or label), kind)
        o.position = np.array(self.cursor if position is None else position, dtype=float)
        if kind == "empty":
            o.constraint = None
        if kind == "mesh":
            o.mesh = _box_mesh()
        self._attach(o, parent)
        for k, v in attrs.items():
            setattr(o, k, np.array(v, dtype=float) if k in SceneObject._VECS else v)
        return o

    def remove(self, obj):
        gone = {o.id for o in obj.walk()}
        (obj.parent.children if obj.parent else self.roots).remove(obj)
        obj.parent = None
        for o in self.all_objects():
            c = o.constraint
            if c:
                if c.object1 in gone:
                    c.object1 = None
                if c.object2 in gone:
                    c.object2 = None

    def clear(self):
        self.roots.clear()

    # ------------------------------------------------------------ transforms
    def world_scale(self, obj):
        s = np.array(obj.scale, dtype=float)
        for a in obj.ancestors():
            s = s * a.scale
        return s

    def world(self, obj):
        """(position, quaternion, scale) in world space, honouring simulation poses."""
        if obj.sim_pos is not None:
            return obj.sim_pos, obj.sim_quat, self.world_scale(obj)
        q = obj.local_quat()
        if obj.parent is None:
            return np.array(obj.position, dtype=float), q, np.array(obj.scale, dtype=float)
        pp, pq, ps = self.world(obj.parent)
        return pp + quat_rotate(pq, ps * obj.position), quat_mul(pq, q), ps * obj.scale

    def set_world_position(self, obj, pos):
        if obj.parent is None:
            obj.position = np.array(pos, dtype=float)
        else:
            pp, pq, ps = self.world(obj.parent)
            obj.position = quat_rotate(quat_conj(pq), np.asarray(pos) - pp) / np.maximum(ps, 1e-6)

    def reparent(self, obj, new_parent):
        """Move obj under new_parent (None = root) keeping its world transform."""
        if new_parent is obj or (new_parent and obj in new_parent.ancestors()):
            return False
        p, q, s = self.world(obj)
        (obj.parent.children if obj.parent else self.roots).remove(obj)
        self._attach(obj, new_parent)
        if new_parent is None:
            obj.position, obj.rotation, obj.scale = np.array(p), np.array(quat_to_euler_deg(q)), np.array(s)
        else:
            pp, pq, ps = self.world(new_parent)
            ps = np.maximum(ps, 1e-6)
            obj.position = quat_rotate(quat_conj(pq), p - pp) / ps
            obj.rotation = np.array(quat_to_euler_deg(quat_mul(quat_conj(pq), q)))
            obj.scale = s / ps
        return True

    def group(self, objs, name=None):
        """Wrap objects in a new Group placed at their centroid. Returns the group."""
        ids = {o.id for o in objs}
        tops = [o for o in objs if not any(a.id in ids for a in o.ancestors())]
        if not tops:
            return None
        centre = np.mean([self.world(o)[0] for o in tops], axis=0)
        g = self.new_object("group", name=name, position=centre, parent=tops[0].parent)
        for o in tops:
            self.reparent(o, g)
        return g

    def ungroup(self, group):
        if group.kind != "group":
            return False
        for c in list(group.children):
            self.reparent(c, group.parent)
        self.remove(group)
        return True

    def duplicate(self, obj, offset=(0.5, 0.5, 0.0)):
        d = obj.to_dict()
        new = _obj_from_dict(d, self, obj.parent)
        mapping = {o._old_id: o.id for o in new.walk()}
        for o in new.walk():
            o.name = self.unique_name(o.name) if o is new else o.name
            c = o.constraint
            if c:
                c.object1 = mapping.get(c.object1, c.object1)
                c.object2 = mapping.get(c.object2, c.object2)
        new.position = new.position + np.array(offset)
        return new

    def reset_sim_poses(self):
        for o in self.all_objects():
            o.sim_pos = o.sim_quat = None

    # ------------------------------------------------------------ persistence
    def to_dict(self):
        return {"gravity": list(self.gravity), "ground_enabled": self.ground_enabled,
                "ground_z": self.ground_z, "ground_friction": self.ground_friction,
                "ground_restitution": self.ground_restitution, "cursor": list(self.cursor),
                "objects": [r.to_dict() for r in self.roots]}

    def load_dict(self, d, keep_ids=False):
        """Replace the scene with `d`. keep_ids=True (undo / redo) reuses the saved object ids;
        the id counter never goes backwards, so a redone id cannot collide with a newer object."""
        self.clear()
        old_next = self._next_id
        self._next_id = old_next if keep_ids else 1
        self._keep_ids = keep_ids
        self.gravity = np.array(d.get("gravity", [0, 0, -9.81]), dtype=float)
        self.ground_enabled = d.get("ground_enabled", True)
        self.ground_z = d.get("ground_z", 0.0)
        self.ground_friction = d.get("ground_friction", 0.6)
        self.ground_restitution = d.get("ground_restitution", 0.2)
        self.cursor = np.array(d.get("cursor", [0, 0, 0]), dtype=float)
        try:
            roots = [_obj_from_dict(od, self, None) for od in d.get("objects", [])]
        finally:
            self._keep_ids = False
        mapping = {o._old_id: o.id for r in roots for o in r.walk()}
        for o in self.all_objects():
            c = o.constraint
            if c:
                c.object1 = mapping.get(c.object1)
                c.object2 = mapping.get(c.object2)

    def save(self, path, extra=None):
        """Write to a temporary file next to `path`, then swap it in, so a failed save never
        leaves a half-written scene behind. `extra` = more top-level keys for the file (the app's own data)."""
        data = self.to_dict()
        if extra:
            data.update(extra)
        tmp = f"{path}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, path)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise

    def load(self, path):
        with open(path, "r", encoding="utf-8") as f:
            self.load_dict(json.load(f))
