"""Drawing custom tool paths on a 2D canvas that is placed in the robot arm's 3D space. No GUI code.

The 2D canvas is a rectangle lying in a horizontal plane (perpendicular to Z). `CanvasPlacement` says where:
centre X / Y, height above the real canvas, rotation about Z, width and height. Canvas coordinates (u, v) are
metres from the rectangle's centre; with rotation 0, u points along world +X and v along world +Y.

What can be drawn is limited twice:
  * by the rectangle itself, and
  * by what the arm can reach there: a point is drawable only if the arm, with its nozzle straight down, can reach
    it inside every joint limit, both at the painting height and at the lifted approach height (`ReachMap`).

`PathDrawing` is the editing state (tool, shapes, mouse press / move / release) and builds a `ToolPath`.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .arm_paint import ToolPath, _sample

TOOLS = (("freehand", "Freehand"), ("line", "Line"), ("polyline", "Polyline"), ("rectangle", "Rectangle"),
         ("circle", "Circle"), ("ellipse", "Ellipse"), ("polygon", "Polygon"), ("star", "Star"))
TOOL_LABELS = dict(TOOLS)
SNAPS = (("Off", 0.0), ("1 cm", 0.01), ("2 cm", 0.02), ("5 cm", 0.05), ("10 cm", 0.10))
DRAW_STEP = 0.02            # metres between points of the finished path
CHECK_STEP = 0.02           # metres between reach checks along a shape
MIN_SHAPE = 0.01            # a drag shorter than this is not a shape
FREEHAND_STEP = 0.01        # freehand samples the mouse at least this far apart
REACH_MARGIN = 2.0          # degrees kept clear of every joint limit while drawing


# ------------------------------------------------------------------------------------ placement
@dataclass
class CanvasPlacement:
    cx: float = 1.2
    cy: float = 0.0
    base_z: float = 0.0         # top of the real canvas (the drawing plane is `hover` above it)
    hover: float = 0.03
    angle: float = 0.0          # degrees, rotation of the 2D canvas about the Z axis
    width: float = 1.3          # along u
    height: float = 1.3         # along v
    lift: float = 0.20          # how far the nozzle rises between shapes

    LIMITS = {"width": (0.1, 2.5), "height": (0.1, 2.5), "hover": (0.0, 0.15), "lift": (0.05, 0.5),
              "cx": (-3.0, 3.0), "cy": (-3.0, 3.0), "angle": (-180.0, 180.0)}

    @property
    def z(self):
        return self.base_z + self.hover

    def clamp(self):
        for name, (lo, hi) in self.LIMITS.items():
            setattr(self, name, max(lo, min(hi, float(getattr(self, name)))))

    def key(self):
        return tuple(round(float(x), 5) for x in (self.cx, self.cy, self.base_z, self.hover, self.angle,
                                                  self.width, self.height, self.lift))

    def to_world(self, u, v, z=None):
        a = math.radians(self.angle)
        c, s = math.cos(a), math.sin(a)
        return (self.cx + u * c - v * s, self.cy + u * s + v * c, self.z if z is None else z)

    def to_local(self, x, y):
        a = math.radians(self.angle)
        c, s = math.cos(a), math.sin(a)
        dx, dy = x - self.cx, y - self.cy
        return (dx * c + dy * s, -dx * s + dy * c)

    def contains(self, u, v, eps=1e-9):
        return abs(u) <= self.width / 2 + eps and abs(v) <= self.height / 2 + eps

    def corners(self, z=None):
        w, h = self.width / 2, self.height / 2
        return [self.to_world(u, v, z) for u, v in ((-w, -h), (w, -h), (w, h), (-w, h))]


# --------------------------------------------------------------------------------------- reach
class ReachMap:
    """Which canvas points the arm can paint. Results are remembered per millimetre."""

    def __init__(self, painter, placement):
        self.painter = painter
        self.pl = placement
        self._memo = {}
        self._region = {}

    def ok(self, u, v):
        pl = self.pl
        if not pl.contains(u, v):
            return False
        key = (round(u * 1000), round(v * 1000))
        r = self._memo.get(key)
        if r is None:
            x, y, z = pl.to_world(u, v)
            r = (self.painter.reach_ok((x, y, z), REACH_MARGIN)
                 and self.painter.reach_ok((x, y, z + pl.lift), REACH_MARGIN))
            self._memo[key] = r
        return r

    def region(self, n=36):
        """(nu, nv, runs, fraction): the canvas cut into nu x nv cells; runs = [(row, first col, last col + 1)]
        of reachable cells (row 0 = bottom, v increasing); fraction = share of reachable cells."""
        if n in self._region:
            return self._region[n]
        pl = self.pl
        long = max(pl.width, pl.height)
        nu = max(4, round(n * pl.width / long))
        nv = max(4, round(n * pl.height / long))
        du, dv = pl.width / nu, pl.height / nv
        runs, good = [], 0
        for iv in range(nv):
            v = -pl.height / 2 + (iv + 0.5) * dv
            start = None
            for iu in range(nu + 1):
                inside = iu < nu and self.ok(-pl.width / 2 + (iu + 0.5) * du, v)
                good += 1 if inside else 0
                if inside and start is None:
                    start = iu
                elif not inside and start is not None:
                    runs.append((iv, start, iu))
                    start = None
        self._region[n] = (nu, nv, runs, good / float(nu * nv))
        return self._region[n]


# -------------------------------------------------------------------------------------- shapes
def shape_points(kind, p0, p1, sides=5):
    """Outline (list of (u, v)) of a shape dragged from p0 to p1. Closed shapes end where they start.

    line: p0 -> p1 | rectangle: p0, p1 opposite corners | circle: centre p0, p1 on the rim |
    ellipse: p0, p1 opposite corners of its box | polygon: centre p0, first corner p1 (sides = 3..12) |
    star: centre p0, first tip p1 (sides = number of tips)."""
    (u0, v0), (u1, v1) = p0, p1
    if kind == "line":
        return [(u0, v0), (u1, v1)]
    if kind == "rectangle":
        return [(u0, v0), (u1, v0), (u1, v1), (u0, v1), (u0, v0)]
    if kind in ("circle", "ellipse"):
        if kind == "circle":
            cu, cv, rx = u0, v0, math.hypot(u1 - u0, v1 - v0)
            ry = rx
        else:
            cu, cv, rx, ry = (u0 + u1) / 2, (v0 + v1) / 2, abs(u1 - u0) / 2, abs(v1 - v0) / 2
        n = 72
        pts = [(cu + rx * math.cos(2 * math.pi * k / n), cv + ry * math.sin(2 * math.pi * k / n)) for k in range(n)]
        return pts + [pts[0]]
    r = math.hypot(u1 - u0, v1 - v0)
    a0 = math.atan2(v1 - v0, u1 - u0)
    n = max(3, int(sides))
    if kind == "polygon":
        pts = [(u0 + r * math.cos(a0 + 2 * math.pi * k / n), v0 + r * math.sin(a0 + 2 * math.pi * k / n))
               for k in range(n)]
        return pts + [pts[0]]
    if kind == "star":
        pts = []
        for k in range(2 * n):
            rr = r if k % 2 == 0 else r * 0.4
            a = a0 + math.pi * k / n
            pts.append((u0 + rr * math.cos(a), v0 + rr * math.sin(a)))
        return pts + [pts[0]]
    raise ValueError(f"unknown shape '{kind}'")


@dataclass
class Stroke2D:
    kind: str
    points: list = field(default_factory=list)      # [(u, v)]
    paint: bool = True                               # paint ON while this shape is drawn

    def length(self):
        return sum(math.dist(a, b) for a, b in zip(self.points, self.points[1:]))


# -------------------------------------------------------------------------------------- drawing
class PathDrawing:
    """Editing state of the Create Path dialog."""

    def __init__(self, painter, placement):
        self.painter = painter
        self.placement = placement
        self.tool = "freehand"
        self.sides = 5
        self.snap = 0.0
        self.close_polyline = False
        self.paint = True
        self.strokes: list[Stroke2D] = []
        self.selected = -1
        self.version = 0                    # changes whenever the shapes change
        self.message = ""
        self.name = "Drawing"
        self._reach = None
        self._reach_key = None
        self._anchor = None                 # drag start (shape tools)
        self._cursor = None
        self._pts = []                      # freehand samples / polyline vertices
        self._dragging = False

    # ---- reach
    @property
    def reach(self):
        key = self.placement.key()
        if self._reach is None or self._reach_key != key:
            self._reach, self._reach_key = ReachMap(self.painter, self.placement), key
        return self._reach

    def region(self, n=36):
        return self.reach.region(n)

    def _segment_ok(self, a, b):
        reach = self.reach
        n = max(1, int(math.ceil(math.dist(a, b) / CHECK_STEP)))
        return all(reach.ok(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1))

    def outline_ok(self, pts):
        """True if every point along the outline is inside the canvas and reachable."""
        if len(pts) == 1:
            return self.reach.ok(*pts[0])
        return all(self._segment_ok(a, b) for a, b in zip(pts, pts[1:]))

    def stroke_ok(self, i):
        return self.outline_ok(self.strokes[i].points)

    def first_bad(self, pts):
        """First checked point of the outline that cannot be drawn, as (u, v), or None."""
        reach = self.reach
        for a, b in zip(pts, pts[1:]):
            n = max(1, int(math.ceil(math.dist(a, b) / CHECK_STEP)))
            for i in range(n + 1):
                u, v = a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n
                if not reach.ok(u, v):
                    return (u, v)
        return None

    # ---- tools
    def set_tool(self, tool):
        if tool in TOOL_LABELS and tool != self.tool:
            self.cancel()
            self.tool = tool

    def _snap(self, u, v):
        s = self.snap
        return (round(u / s) * s, round(v / s) * s) if s > 0 else (u, v)

    @property
    def in_progress(self):
        return self._dragging or (self.tool == "polyline" and bool(self._pts))

    def cancel(self):
        self._anchor = self._cursor = None
        self._pts = []
        self._dragging = False

    def press(self, u, v):
        p = self._snap(u, v)
        self._cursor = p
        if self.tool == "polyline":
            if self._pts and math.dist(self._pts[-1], p) < 0.002:
                return                                          # a double click repeats the last vertex
            if not self.reach.ok(*p):
                self.message = "That point is outside the area the arm can reach."
            elif self._pts and not self._segment_ok(self._pts[-1], p):
                self.message = "That segment leaves the reachable area."
            else:
                self._pts.append(p)
                self.message = ""
            return
        self._dragging = True
        self._anchor = p
        self._pts = [p] if self.tool == "freehand" else []

    def move(self, u, v):
        p = self._snap(u, v)
        self._cursor = p
        if self._dragging and self.tool == "freehand" and math.dist(self._pts[-1], p) >= FREEHAND_STEP:
            self._pts.append(p)

    def release(self, u, v):
        if not self._dragging:
            return
        p = self._snap(u, v)
        self._dragging = False
        if self.tool == "freehand":
            if math.dist(self._pts[-1], p) > 1e-6:
                self._pts.append(p)
            self._commit_freehand(self._pts)
        elif math.dist(self._anchor, p) >= MIN_SHAPE:
            self._commit(self.tool, shape_points(self.tool, self._anchor, p, self.sides))
        self.cancel()

    def finish_polyline(self):
        pts = list(self._pts)
        if self.close_polyline and len(pts) > 2:
            if self._segment_ok(pts[-1], pts[0]):
                pts.append(pts[0])
            else:
                self.message = "Closing the shape would leave the reachable area; left open."
        self.cancel()
        if len(pts) >= 2:
            self._commit("polyline", pts)
        else:
            self.message = "A polyline needs at least two points."

    def preview(self):
        """(points, valid) of the shape being drawn, or None."""
        if self.tool == "polyline":
            if not self._pts:
                return None
            pts = list(self._pts) + ([self._cursor] if self._cursor else [])
            return pts, self.outline_ok(pts) if len(pts) > 1 else True
        if not self._dragging:
            return None
        if self.tool == "freehand":
            pts = list(self._pts)
        else:
            pts = shape_points(self.tool, self._anchor, self._cursor or self._anchor, self.sides)
        return pts, self.outline_ok(pts)

    # ---- shapes
    def _commit(self, kind, pts):
        bad = self.first_bad(pts)
        if bad is not None:
            x, y, _ = self.placement.to_world(*bad)
            self.message = (f"Not added: the {TOOL_LABELS.get(kind, kind).lower()} leaves the reachable area "
                            f"(near x {x:.2f}, y {y:.2f}). Move the canvas or draw it smaller.")
            return False
        self.strokes.append(Stroke2D(kind, [tuple(p) for p in pts], self.paint))
        self.selected = len(self.strokes) - 1
        self.version += 1
        self.message = ""
        return True

    def _commit_freehand(self, pts):
        """Freehand keeps the reachable stretches and drops the rest."""
        reach, runs, cur = self.reach, [], []
        for p in pts:
            if not cur:
                cur = [p] if reach.ok(*p) else []
            elif self._segment_ok(cur[-1], p):
                cur.append(p)
            else:
                if len(cur) > 1:
                    runs.append(cur)
                cur = [p] if reach.ok(*p) else []
        if len(cur) > 1:
            runs.append(cur)
        if not runs:
            self.message = "Not added: nothing reachable was drawn."
            return
        for run in runs:
            self.strokes.append(Stroke2D("freehand", [tuple(p) for p in run], self.paint))
        self.selected = len(self.strokes) - 1
        self.version += 1
        dropped = len(runs) > 1 or any(not reach.ok(*p) for p in pts)
        self.message = "Parts outside the reachable area were left out." if dropped else ""

    def delete_selected(self):
        if 0 <= self.selected < len(self.strokes):
            del self.strokes[self.selected]
            self.selected = min(self.selected, len(self.strokes) - 1)
            self.version += 1

    def undo_last(self):
        if self.strokes:
            self.strokes.pop()
            self.selected = len(self.strokes) - 1
            self.version += 1

    def clear(self):
        self.cancel()
        self.strokes.clear()
        self.selected = -1
        self.version += 1
        self.message = ""

    def reset_placement(self, scene):
        self.placement = self.painter.default_placement(scene)

    # ---- the path
    def _build(self, name):
        pl, z, lift = self.placement, self.placement.z, self.placement.lift
        path = ToolPath(name)
        for s in self.strokes:
            pts = [pl.to_world(u, v, z) for u, v in s.points]
            above = (pts[0][0], pts[0][1], z + lift)
            if not path.points:
                path.add(above, False)
            else:                                                      # lifted move to the next shape
                for q in _sample(path.points[-1], above, 0.03):
                    path.add(q, False)
            for q in _sample(above, pts[0], DRAW_STEP):                # lower the nozzle
                path.add(q, False)
            prev = pts[0]
            for p in pts[1:]:
                for q in _sample(prev, p, DRAW_STEP):
                    path.add(q, s.paint)
                prev = p
            for q in _sample(prev, (prev[0], prev[1], z + lift), DRAW_STEP):     # raise it again
                path.add(q, False)
        path.note = (f"drawn: {len(self.strokes)} shape(s) on a {pl.width:.2f} x {pl.height:.2f} m canvas "
                     f"at z={z:.2f} m, rotated {pl.angle:.0f} deg")
        return path

    def preview_path(self):
        """The path as drawn so far, without any checking (for the 3D preview)."""
        return self._build("draft")

    def build_path(self, name=None):
        """(ToolPath, "") or (None, reason)."""
        if not self.strokes:
            return None, "Draw at least one shape first."
        for i, s in enumerate(self.strokes):
            if not self.outline_ok(s.points):
                return None, (f"Shape {i + 1} ({TOOL_LABELS.get(s.kind, s.kind).lower()}) is outside the area the "
                              f"arm can reach with this canvas placement.")
        path = self._build((name or "").strip() or "Drawing")
        ok, msg = self.painter.check_path(path, path.points[0])
        if not ok:
            return None, f"The arm cannot follow this drawing: {msg}. Try reordering, or move the canvas."
        return path, ""

    def create(self, name=None):
        """Add the drawing to the painter's path list. Returns (ok, message)."""
        path, msg = self.build_path(name if name is not None else self.name)
        if path is None:
            self.painter.status = "Cannot create path: " + msg
            return False, msg
        self.painter.library.add(path)
        self.painter.status = (f"Created path '{path.name}' ({len(path)} points, {path.length():.2f} m, "
                               f"painted {path.painted_length():.2f} m)")
        return True, self.painter.status
