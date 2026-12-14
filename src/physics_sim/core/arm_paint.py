"""Painting with the 6-axis robot arm. No GUI code.

* ArmKinematics  - forward / inverse kinematics of the preset arm (nozzle always pointing straight down).
* ToolPath       - a named list of end-effector points, each with a "paint on" flag. Saved as JSON.
* PathLibrary    - the list of paths in the session: name, select, delete, save to / load from a path file.
* PathPlayer     - walks the end effector along a path at a set speed, waiting when the real arm lags.
* Painter        - state of one painting scene: tool tip tracking, paint strokes on the canvas, recording the
                   tip path, playing paths by driving the six servo joints.

Axis layout of the preset arm (see presets.ROBOT_JOINTS): J1 turns about Z, J2 / J3 / J5 are pitch joints
about the arm's local Y, J4 and J6 roll about the arm / tool axis. With J4 = 0 the wrist stays in one vertical
plane, so the tip position only depends on J1, J2, J3 and J5, and J6 just spins the nozzle.
"""
from __future__ import annotations

import bisect
import json
import math
import os
from dataclasses import dataclass, field

import numpy as np

from . import shapes
from .mathutil import quat_rotate
from .presets import (CANVAS_NAME, PEN_TIP_Z, ROBOT_JOINTS, ROBOT_NOZZLE_NAME, ROBOT_PEDESTAL, ROBOT_SCALE,
                      SQUARE_DEMO, SQUARE_DEMO_NAME)

PATH_FORMAT = "physim-path"
PATH_VERSION = 2                    # 2: one path per file ("path"); 1 stored a "paths" list
PATH_EXT = ".path.json"
DRIVE_AXIS = 2                      # every arm joint is driven about its own Z axis

PAINT_COLORS = {                    # name -> RGBA (shown in the Painting window)
    "Red": (0.90, 0.15, 0.18, 1.0),
    "Blue": (0.15, 0.35, 0.95, 1.0),
    "Green": (0.15, 0.75, 0.30, 1.0),
    "Yellow": (0.98, 0.85, 0.15, 1.0),
    "Black": (0.04, 0.04, 0.05, 1.0),
    "White": (0.97, 0.97, 0.97, 1.0),
}


def _wrap_deg(a):
    return (a + 180.0) % 360.0 - 180.0


# ------------------------------------------------------------------------------------ kinematics
class ArmKinematics:
    """Geometry of the preset arm, taken from presets.ROBOT_JOINTS so the two can never disagree."""

    def __init__(self, scale=ROBOT_SCALE, pedestal=ROBOT_PEDESTAL, tip_z=PEN_TIP_Z):
        z = [j[1][2] for j in ROBOT_JOINTS]               # zero-pose joint heights, unscaled
        self.shoulder = np.array([0.0, 0.0, (pedestal + z[1]) * scale])
        self.L1 = (z[2] - z[1]) * scale                   # shoulder -> elbow
        self.L2 = (z[4] - z[2]) * scale                   # elbow -> wrist (the roll joint J4 sits on this line)
        self.L3 = (z[5] - z[4] + tip_z) * scale           # wrist pitch -> nozzle tip
        self.limits = [j[3] for j in ROBOT_JOINTS]        # relative (lower, upper) per axis, or None

    @property
    def reach(self):
        return self.L1 + self.L2

    def ik(self, p, prev_yaw=None):
        """Joint angles (degrees, absolute, J1..J6) that put the nozzle tip at p pointing straight down,
        elbow up. None if p is out of reach."""
        x, y, zt = (float(v) for v in p)
        r = math.hypot(x, y)
        yaw = math.atan2(y, x) if r > 1e-6 else (prev_yaw or 0.0)
        dr, dz = r, zt + self.L3 - self.shoulder[2]        # shoulder -> wrist point (tip + L3 straight up)
        d = math.hypot(dr, dz)
        if d > self.L1 + self.L2 - 1e-6 or d < abs(self.L1 - self.L2) + 1e-6:
            return None
        gamma = math.atan2(dr, dz)                         # angle of that line from +Z towards +radial
        cos_a = (self.L1 ** 2 + d ** 2 - self.L2 ** 2) / (2 * self.L1 * d)
        th2 = gamma - math.acos(max(-1.0, min(1.0, cos_a)))
        er, ez = self.L1 * math.sin(th2), self.L1 * math.cos(th2)
        psi = math.atan2(dr - er, dz - ez)                  # direction of the forearm
        th3 = psi - th2
        th5 = math.pi - psi                                 # nozzle direction = 180 deg (down)
        return [math.degrees(yaw), math.degrees(th2), math.degrees(th3), 0.0, math.degrees(th5), 0.0]

    def fk(self, angles):
        """Nozzle tip position for absolute joint angles in degrees (J4 assumed 0)."""
        yaw, th2, th3 = (math.radians(angles[i]) for i in (0, 1, 2))
        th5 = math.radians(angles[4])
        a2, a3, a5 = th2, th2 + th3, th2 + th3 + th5
        r = self.L1 * math.sin(a2) + self.L2 * math.sin(a3) + self.L3 * math.sin(a5)
        z = self.shoulder[2] + self.L1 * math.cos(a2) + self.L2 * math.cos(a3) + self.L3 * math.cos(a5)
        return np.array([r * math.cos(yaw), r * math.sin(yaw), z])

    def relative(self, absolute, pose0):
        """Absolute angles -> servo targets (degrees relative to the pose the arm was built in)."""
        return [_wrap_deg(a - b) for a, b in zip(absolute, pose0)]

    def limit_problem(self, rel, margin=0.5):
        """None if every limited axis is inside its range, else a message."""
        for k, lim in enumerate(self.limits):
            if lim is not None and not (lim[0] + margin <= rel[k] <= lim[1] - margin):
                return f"axis {k + 1} would need {rel[k]:.0f} deg (limit {lim[0]} .. {lim[1]})"
        return None


# ----------------------------------------------------------------------------------------- paths
@dataclass
class ToolPath:
    name: str
    points: list = field(default_factory=list)     # [x, y, z] metres
    paint: list = field(default_factory=list)      # bool per point: paint on while arriving at that point
    note: str = ""

    def __len__(self):
        return len(self.points)

    def add(self, p, paint):
        self.points.append([float(p[0]), float(p[1]), float(p[2])])
        self.paint.append(bool(paint))

    def _segments(self):
        P = np.asarray(self.points, dtype=float).reshape(-1, 3)
        return np.linalg.norm(np.diff(P, axis=0), axis=1) if len(P) > 1 else np.zeros(0)

    def length(self):
        return float(self._segments().sum())

    def painted_length(self):
        seg = self._segments()
        return float(sum(s for s, on in zip(seg, self.paint[1:]) if on))

    def copy(self, name=None):
        return ToolPath(name or self.name, [list(p) for p in self.points], list(self.paint), self.note)

    def to_dict(self):
        return {"name": self.name, "note": self.note,
                "points": [[round(p[0], 5), round(p[1], 5), round(p[2], 5), 1 if on else 0]
                           for p, on in zip(self.points, self.paint)]}

    @classmethod
    def from_dict(cls, d):
        if not isinstance(d, dict) or not isinstance(d.get("points"), list):
            raise ValueError("a path needs a 'points' list")
        name = str(d.get("name") or "Path").strip() or "Path"
        out = cls(name[:60], note=str(d.get("note", "")))
        for i, row in enumerate(d["points"]):
            try:
                x, y, z = float(row[0]), float(row[1]), float(row[2])
                on = bool(row[3]) if len(row) > 3 else False
            except (TypeError, ValueError, IndexError):
                raise ValueError(f"path '{name}': point {i + 1} is not [x, y, z, paint]") from None
            if not all(math.isfinite(v) for v in (x, y, z)):
                raise ValueError(f"path '{name}': point {i + 1} is not a number")
            out.add((x, y, z), on)
        return out


def _sample(a, b, step):
    """Points from a (excluded) to b (included), about `step` apart."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    n = max(1, int(math.ceil(float(np.linalg.norm(b - a)) / step)))
    return [a + (b - a) * (i / n) for i in range(1, n + 1)]


def square_path(center, side, z, lift=0.20, step=0.02, name="Square"):
    """Approach above the first corner, go down, paint the four sides (counter-clockwise), lift again."""
    cx, cy = float(center[0]), float(center[1])
    h = side / 2.0
    corners = [(cx - h, cy - h, z), (cx + h, cy - h, z), (cx + h, cy + h, z), (cx - h, cy + h, z)]
    path = ToolPath(name, note=f"square {side:.2f} m at z={z:.2f} m")
    start_above = (corners[0][0], corners[0][1], z + lift)
    path.add(start_above, False)
    for p in _sample(start_above, corners[0], step):
        path.add(p, False)
    prev = corners[0]
    for c in corners[1:] + [corners[0]]:
        for p in _sample(prev, c, step):
            path.add(p, True)
        prev = c
    for p in _sample(corners[0], start_above, step):
        path.add(p, False)
    return path


class PathLibrary:
    """The paths of one session, in a list. `version` changes whenever the list or a path changes."""

    MAX_NAME = 60

    def __init__(self):
        self.paths: list[ToolPath] = []
        self.selected = -1
        self.version = 0

    # ---- list
    @property
    def current(self):
        return self.paths[self.selected] if 0 <= self.selected < len(self.paths) else None

    def names(self):
        return [p.name for p in self.paths]

    def unique_name(self, base, ignore=None):
        base = (base or "Path").strip()[:self.MAX_NAME] or "Path"
        taken = {p.name.lower() for p in self.paths if p is not ignore}
        if base.lower() not in taken:
            return base
        i = 2
        while f"{base} {i}".lower() in taken:
            i += 1
        return f"{base} {i}"

    def add(self, path, select=True):
        path.name = self.unique_name(path.name)
        self.paths.append(path)
        if select:
            self.selected = len(self.paths) - 1
        self.version += 1
        return path

    def remove(self, index):
        if 0 <= index < len(self.paths):
            del self.paths[index]
            self.selected = min(self.selected, len(self.paths) - 1)
            self.version += 1

    def rename(self, index, name):
        """(ok, message). Names are trimmed, must not be empty and must be unique (ignoring case)."""
        if not (0 <= index < len(self.paths)):
            return False, "No path selected."
        name = (name or "").strip()
        if not name:
            return False, "A path needs a name."
        if len(name) > self.MAX_NAME:
            return False, f"Use at most {self.MAX_NAME} characters."
        path = self.paths[index]
        if any(p is not path and p.name.lower() == name.lower() for p in self.paths):
            return False, f"A path named '{name}' already exists."
        path.name = name
        self.version += 1
        return True, f"Renamed to {name}"

    def find(self, name):
        for i, p in enumerate(self.paths):
            if p.name.lower() == name.strip().lower():
                return i
        return -1

    # ---- files: one path per file
    @staticmethod
    def read_file(path):
        """The single path stored in a path file. Raises OSError / ValueError with a readable message."""
        with open(path, "r", encoding="utf-8") as f:
            try:
                data = json.load(f)
            except json.JSONDecodeError as e:
                raise ValueError(f"not a JSON file ({e.msg}, line {e.lineno})") from None
        if not isinstance(data, dict) or data.get("format") != PATH_FORMAT:
            raise ValueError("not a Physics Sandbox path file")
        if int(data.get("version", 0)) > PATH_VERSION:
            raise ValueError("this path file was made by a newer version")
        if "path" in data:
            return ToolPath.from_dict(data["path"])
        items = data.get("paths")                           # files from the first version: a list, usually of one
        if isinstance(items, list) and len(items) == 1:
            return ToolPath.from_dict(items[0])
        if isinstance(items, list) and len(items) > 1:
            raise ValueError(f"the file holds {len(items)} paths; a path file holds one path")
        raise ValueError("the file contains no path")

    def save_file(self, filename, index=None):
        """Write ONE path (default: the selected one) to a path file, via a temporary file. Returns it."""
        index = self.selected if index is None else index
        if not (0 <= index < len(self.paths)):
            raise ValueError("there is no path to save")
        path = self.paths[index]
        if len(path) < 2:
            raise ValueError(f"path '{path.name}' has fewer than 2 points")
        data = {"format": PATH_FORMAT, "version": PATH_VERSION, "path": path.to_dict()}
        tmp = f"{filename}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=1)
            os.replace(tmp, filename)
        except BaseException:
            try:
                os.remove(tmp)
            except OSError:
                pass
            raise
        return path

    def load_file(self, filename):
        """Add the path of a path file to the list (name made unique) and select it. Returns it."""
        return self.add(self.read_file(filename))


def file_name_for(name):
    """A safe default file name for a path called `name`."""
    keep = "".join(c if (c.isalnum() or c in " -_.") else "_" for c in name).strip(" .") or "path"
    return keep + PATH_EXT


class PathPlayer:
    """Moves a target point along a path. The target only advances while the real tool tip is within
    `lag_limit` of it, so a slow joint makes the motion wait instead of cutting corners."""

    def __init__(self, path, start_tip, speed=0.25, lag_limit=0.05):
        if len(path) == 0:
            raise ValueError("the path is empty")
        pts = [np.asarray(start_tip, dtype=float)] + [np.asarray(p, dtype=float) for p in path.points]
        self.flags = [False, False] + [bool(f) for f in path.paint[1:]]   # approach leg is never painted
        self.points = pts
        seg = [float(np.linalg.norm(pts[i + 1] - pts[i])) for i in range(len(pts) - 1)]
        self.cum = [0.0]
        for s in seg:
            self.cum.append(self.cum[-1] + s)
        self.total = self.cum[-1]
        self.s = 0.0
        self.speed = speed
        self.lag_limit = lag_limit
        self.name = path.name

    @property
    def progress(self):
        return 1.0 if self.total <= 1e-9 else min(1.0, self.s / self.total)

    @property
    def done(self):
        return self.s >= self.total - 1e-9

    def at(self, s):
        """(point, paint flag) at distance s along the walk."""
        s = max(0.0, min(s, self.total))
        i = min(bisect.bisect_right(self.cum, s) - 1, len(self.points) - 2)
        if i < 0:
            return self.points[0].copy(), False
        seg = self.cum[i + 1] - self.cum[i]
        t = 0.0 if seg < 1e-12 else (s - self.cum[i]) / seg
        return self.points[i] + (self.points[i + 1] - self.points[i]) * t, self.flags[i + 1]

    def sample(self, step=0.03):
        """Points along the whole walk (for checking reach)."""
        n = max(2, int(self.total / step) + 1)
        return [self.at(self.total * k / (n - 1))[0] for k in range(n)]

    def advance(self, dt, tip):
        """Returns (target point, paint flag, finished)."""
        target, _ = self.at(self.s)
        if np.linalg.norm(np.asarray(tip, dtype=float) - target) <= self.lag_limit:
            self.s = min(self.total, self.s + self.speed * dt)
        point, on = self.at(self.s)
        return point, on, self.done


# ---------------------------------------------------------------------------------------- painter
@dataclass
class Stroke:
    color: tuple
    width: float
    points: list = field(default_factory=list)        # [x, y, z] on the canvas surface


class Painter:
    """Everything about painting in one scene. `setup` is a small JSON-able dict, kept in the scene file."""

    MIN_DAB = 0.004                                     # metres between stored paint points
    MIN_RECORD = 0.01                                   # metres between recorded path points

    def __init__(self, setup):
        self.setup = dict(setup)
        self.pose0 = [float(a) for a in setup["pose"]]
        self.kin = ArmKinematics(setup.get("scale", ROBOT_SCALE), setup.get("pedestal", ROBOT_PEDESTAL),
                                 setup.get("tip_z", PEN_TIP_Z))
        self.tip_offset = np.array([0.0, 0.0, setup.get("tip_z", PEN_TIP_Z) * setup.get("scale", ROBOT_SCALE)])
        self.tool_name = setup.get("tool", ROBOT_NOZZLE_NAME)
        self.canvas_name = setup.get("canvas", CANVAS_NAME)
        sq = setup.get("square", {})
        self.square = {"x": float(sq.get("center", [1.2, 0.0])[0]), "y": float(sq.get("center", [1.2, 0.0])[1]),
                       "side": float(sq.get("side", 0.8)), "hover": float(sq.get("hover", 0.03)),
                       "lift": float(sq.get("lift", 0.20))}
        # painting
        self.paint_on = False
        self.color_name = "Red"
        self.brush = 0.03                               # stroke width (m)
        self.spray_height = 0.12                        # paint reaches the canvas from this far above it (m)
        self.strokes: list[Stroke] = []
        self.strokes_version = 0
        self._stroke: Stroke | None = None
        # paths
        self.library = PathLibrary()
        self.speed = 0.25                               # tool speed (m/s)
        self.player: PathPlayer | None = None
        self.recording = False
        self.record_name = "Recorded path"
        self._rec: ToolPath | None = None
        self.status = ""
        self.tip = None
        self._joint_cache = (None, None)
        self._drawing = None                            # PathDrawing of the Create Path dialog (made on demand)

    # ---- scene lookups
    @staticmethod
    def _find(scene, name):
        for o in scene.all_objects():
            if o.name == name:
                return o
        return None

    def tool_object(self, scene):
        return self._find(scene, self.tool_name)

    def canvas_object(self, scene):
        return self._find(scene, self.canvas_name)

    def canvas_info(self, scene):
        """(centre, rotation matrix, (size x, size y, size z)) of the canvas box, or None."""
        o = self.canvas_object(scene)
        if o is None or o.kind != "cube":
            return None
        pos, q, sc = scene.world(o)
        from .mathutil import quat_to_matrix
        return np.array(pos, dtype=float), quat_to_matrix(q), shapes.dims("cube", o.params, sc)

    def canvas_top(self, scene):
        info = self.canvas_info(scene)
        return None if info is None else float(info[0][2] + info[2][2] / 2.0)

    def tip_position(self, scene):
        tool = self.tool_object(scene)
        if tool is None:
            return None
        pos, q, _ = scene.world(tool)
        return np.array(pos, dtype=float) + quat_rotate(q, self.tip_offset)

    # ---- paths: make, check, play
    def square_height(self, scene):
        top = self.canvas_top(scene)
        return (0.0 if top is None else top) + self.square["hover"]

    def make_square(self, scene, name=None):
        """Add a square path (named `name`, default "Square <side> m") to the list and select it."""
        sq = self.square
        path = square_path((sq["x"], sq["y"]), sq["side"], self.square_height(scene), sq["lift"],
                           name=(name or "").strip() or f"Square {sq['side']:.2f} m")
        self.library.add(path)
        self.status = f"Added path '{path.name}' ({len(path)} points)"
        return path

    def reach_ok(self, p, margin=2.0):
        """Can the nozzle tip be at p (pointing down) with every joint at least `margin` degrees inside its limit?"""
        ang = self.kin.ik(p, math.radians(self.pose0[0]))
        return ang is not None and self.kin.limit_problem(self.kin.relative(ang, self.pose0), margin) is None

    def default_placement(self, scene):
        """The 2D drawing canvas laid exactly on the real canvas (same centre, rotation and size)."""
        from .path_draw import CanvasPlacement
        sq = self.square
        info = self.canvas_info(scene)
        if info is None:
            return CanvasPlacement(cx=sq["x"], cy=sq["y"], hover=sq["hover"], lift=sq["lift"])
        centre, R, (dx, dy, dz) = info
        return CanvasPlacement(cx=float(centre[0]), cy=float(centre[1]), base_z=float(centre[2] + dz / 2.0),
                               hover=sq["hover"], angle=math.degrees(math.atan2(R[1, 0], R[0, 0])),
                               width=float(dx), height=float(dy), lift=sq["lift"])

    def get_drawing(self, scene):
        """The drawing state of the Create Path dialog (kept while the scene stays loaded)."""
        if self._drawing is None:
            from .path_draw import PathDrawing
            self._drawing = PathDrawing(self, self.default_placement(scene))
        return self._drawing

    def check_path(self, path, start_tip):
        """(ok, message): can the arm reach every point of the walk, inside its joint limits?"""
        try:
            walk = PathPlayer(path, start_tip)
        except ValueError as e:
            return False, str(e)
        prev_yaw = None
        for i, p in enumerate(walk.sample(0.03)):
            ang = self.kin.ik(p, prev_yaw)
            if ang is None:
                return False, (f"point ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}) is out of the arm's reach "
                               f"(about {self.kin.reach:.2f} m)")
            rel = self.kin.relative(ang, self.pose0)
            problem = self.kin.limit_problem(rel)
            if problem:
                return False, f"at ({p[0]:.2f}, {p[1]:.2f}, {p[2]:.2f}): {problem}"
            prev_yaw = math.radians(ang[0])
        return True, ""

    def play(self, scene, world, path=None):
        """Start walking the tool along `path` (default: the selected one). Returns (ok, message)."""
        path = path or self.library.current
        if path is None:
            return self._say(False, "Choose or create a path first.")
        if world is None:
            return self._say(False, "Press Play first.")
        tip = self.tip_position(scene)
        if tip is None:
            return self._say(False, f"Tool '{self.tool_name}' not found in the scene.")
        if self._joints(world) is None:
            return self._say(False, "The six arm joints were not found - build the arm from the example.")
        ok, msg = self.check_path(path, tip)
        if not ok:
            return self._say(False, f"Cannot play '{path.name}': {msg}")
        self.player = PathPlayer(path, tip, self.speed)
        return self._say(True, f"Playing '{path.name}' ({path.length():.2f} m)")

    def stop(self, message="Stopped"):
        if self.player is not None:
            self.player = None
            self.paint_on = False
            self.status = message

    def _say(self, ok, msg):
        self.status = msg
        return ok, msg

    # ---- per-frame hooks (called by Session)
    def _joints(self, world):
        """The six servo joints of the arm in axis order, or None."""
        if self._joint_cache[0] is not world:
            by_name = {j.name: j for j in world.joints}
            joints = [by_name.get(spec[0]) for spec in ROBOT_JOINTS]
            self._joint_cache = (world, None if any(j is None for j in joints) else joints)
        return self._joint_cache[1]

    def control(self, scene, world, dt):
        """Before each physics step: move the walk target and aim the joints at it."""
        if self.player is None:
            return
        self.player.speed = self.speed
        tip = self.tip_position(scene)
        target, on, done = self.player.advance(dt, tip)
        self.paint_on = on
        ang = self.kin.ik(target, math.radians(self.pose0[0]))
        joints = self._joints(world)
        if ang is None or joints is None:
            self.stop("Stopped: target out of reach")
            return
        rel = self.kin.relative(ang, self.pose0)
        for k, j in enumerate(joints):
            j.target[DRIVE_AXIS] = rel[k]
        if done:
            self.player = None
            self.paint_on = False
            self.status = "Finished"

    def observe(self, scene, moving=True):
        """After each physics step: update the tip, record it and lay down paint."""
        tip = self.tip_position(scene)
        self.tip = tip
        if tip is None or not moving:
            return
        if self.recording:
            self._record(tip)
        self._paint(scene, tip)

    # ---- recording
    def start_recording(self, name=None):
        self._rec = ToolPath(self.library.unique_name(name or self.record_name or "Recorded path"))
        self.recording = True
        if self.tip is not None:
            self._rec.add(self.tip, self.paint_on)
        self.status = f"Recording '{self._rec.name}'"

    def _record(self, tip):
        rec = self._rec
        if rec is None:
            return
        if (not rec.points or np.linalg.norm(np.asarray(rec.points[-1]) - tip) >= self.MIN_RECORD
                or rec.paint[-1] != self.paint_on):
            rec.add(tip, self.paint_on)

    def stop_recording(self):
        """Finish a recording and add it to the list. Returns the path, or None if it is too short."""
        rec, self._rec, self.recording = self._rec, None, False
        if rec is None:
            return None
        if len(rec) < 2:
            self.status = "Recording discarded (the tool did not move)"
            return None
        rec.note = f"recorded, {len(rec)} points"
        self.library.add(rec)
        self.status = f"Saved recording as '{rec.name}' ({len(rec)} points, {rec.length():.2f} m)"
        return rec

    @property
    def recorded_points(self):
        return 0 if self._rec is None else len(self._rec)

    # ---- paint
    def _paint(self, scene, tip):
        info = self.canvas_info(scene)
        if not self.paint_on or info is None:
            self._stroke = None
            return
        centre, R, (dx, dy, dz) = info
        local = R.T @ (tip - centre)
        top = centre[2] + dz / 2.0
        height = tip[2] - top
        if not (abs(local[0]) <= dx / 2 and abs(local[1]) <= dy / 2 and -0.02 <= height <= self.spray_height):
            self._stroke = None                          # off the canvas or too far away: a new stroke later
            return
        color = PAINT_COLORS.get(self.color_name, PAINT_COLORS["Red"])
        st = self._stroke
        if st is None or st.color != color or abs(st.width - self.brush) > 1e-9:
            st = self._stroke = Stroke(color, self.brush)
            self.strokes.append(st)
        p = [float(tip[0]), float(tip[1]), float(top + 0.004)]
        if not st.points or math.dist(st.points[-1], p) >= self.MIN_DAB:
            st.points.append(p)
            self.strokes_version += 1

    def clear_paint(self):
        self.strokes.clear()
        self._stroke = None
        self.strokes_version += 1
        self.status = "Paint cleared"

    def stroke_count(self):
        return sum(1 for s in self.strokes if s.points)

    def on_reset(self):
        """The simulation was reset: stop walking and finish a recording. Paint stays until cleared."""
        self.player = None
        self.paint_on = False
        self._stroke = None
        if self.recording:
            self.stop_recording()


# ------------------------------------------------------------------------------------- the example
def square_demo_pose():
    """Build pose of the example: nozzle straight down above the square's first corner, J4 = J6 = 0."""
    d = SQUARE_DEMO
    top = d["canvas_center_z"] + d["canvas_size"][2] / 2.0
    h = d["side"] / 2.0
    start = (d["center"][0] - h, d["center"][1] - h, top + d["hover"] + d["lift"])
    pose = ArmKinematics().ik(start)
    if pose is None:                                   # pragma: no cover - the constants are chosen to be reachable
        raise ValueError("square demo start point is out of reach")
    return [round(a, 2) for a in pose]


def square_demo_setup():
    """Setup dict of the square-drawing example (kept in the scene file as "painter_setup")."""
    d = SQUARE_DEMO
    return {"kind": "arm6-paint", "pose": square_demo_pose(), "scale": ROBOT_SCALE, "pedestal": ROBOT_PEDESTAL,
            "tip_z": PEN_TIP_Z, "tool": ROBOT_NOZZLE_NAME, "canvas": CANVAS_NAME,
            "square": {"center": list(d["center"]), "side": d["side"], "hover": d["hover"], "lift": d["lift"]}}


DEMO_PAINTERS = {SQUARE_DEMO_NAME: square_demo_setup}
