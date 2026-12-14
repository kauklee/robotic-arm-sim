"""Rigid-body world: active / passive bodies, forces + torques, contacts, and the
Generic Rigid Body Constraint (6-DOF joint with per-axis linear and angular limits).

Solver: sub-stepped sequential impulses. Active bodies collide as clouds of proxy spheres, so
contact is robust but only approximate for boxes / cylinders / cones (rounded corners).
"""
from __future__ import annotations

import math

import numpy as np

from . import collision, meshgeom, shapes
from .mathutil import (cross_matrix, matrix_to_euler, normalize, quat_integrate,
                       quat_to_matrix)

DRIVE_GAIN = 8.0        # servo drives: target speed = gain * angle error (1/s), capped by max speed
BETA = 0.2              # Baumgarte factor for joints
MAX_BIAS = 5.0
SLOP = 0.002
PUSH = 0.4              # share of contact penetration removed per sub-step
BOUNCE_THRESHOLD = 1.0
MAX_LIN_SPEED, MAX_ANG_SPEED = 100.0, 80.0


def _cross(a, b):
    """3-vector cross product. np.cross is ~20x slower for single vectors and dominated the solver."""
    return np.array((a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]))


class Body:
    def __init__(self, obj=None, active=False):
        self.obj = obj
        self.active = active
        self.index = -1
        self.inv_mass = 0.0
        self.I_local = np.zeros((3, 3))
        self.inv_I_local = np.zeros((3, 3))
        self.com_local = np.zeros(3)
        self.pos = np.zeros(3)                 # centre of mass, world
        self.quat = np.array([1.0, 0, 0, 0])
        self.Rm = np.eye(3)
        self.v = np.zeros(3)
        self.w = np.zeros(3)
        self.sph_c = np.zeros((0, 3))          # proxy spheres relative to COM, body frame
        self.sph_r = np.zeros(0)
        self.exact = []                        # ('b'|'r', centre, R, half) relative to COM
        self.bound = 0.0
        self.friction = 0.5
        self.restitution = 0.2
        self.wc = np.zeros((0, 3))
        self.inv_Iw = np.zeros((3, 3))
        self.Iw = np.zeros((3, 3))

    def refresh(self):
        self.Rm = quat_to_matrix(self.quat)
        if self.inv_mass > 0:
            self.inv_Iw = self.Rm @ self.inv_I_local @ self.Rm.T
            self.Iw = self.Rm @ self.I_local @ self.Rm.T
        if len(self.sph_r):
            self.wc = self.pos + self.sph_c @ self.Rm.T

    @property
    def mass(self):
        return 1.0 / self.inv_mass if self.inv_mass > 0 else float("inf")


class Contact:
    __slots__ = ("A", "B", "point", "n", "depth", "mu", "e", "rA", "rB", "t1", "t2",
                 "kn", "k1", "k2", "bounce", "an", "a1", "a2")

    def __init__(self, A, B, point, n, depth):
        self.A, self.B, self.point, self.n, self.depth = A, B, point, n, depth
        self.mu = math.sqrt(max(A.friction * B.friction, 0.0))
        self.e = max(A.restitution, B.restitution)


def _eff_mass(A, B, rA, rB, axis):
    k = A.inv_mass + B.inv_mass
    k += float(axis @ _cross(A.inv_Iw @ _cross(rA, axis), rA))
    k += float(axis @ _cross(B.inv_Iw @ _cross(rB, axis), rB))
    return k


def _apply(A, B, rA, rB, P):
    A.v -= P * A.inv_mass
    A.w -= A.inv_Iw @ _cross(rA, P)
    B.v += P * B.inv_mass
    B.w += B.inv_Iw @ _cross(rB, P)


class JointRow:
    __slots__ = ("kind", "axis", "k", "bias", "mode", "acc", "limit", "ja", "jb", "ia", "ib")


class Joint:
    """Generic 6-DOF constraint between bodies A (first) and B (second), anchored at a frame."""

    def __init__(self, settings, A, B, frame_pos, frame_R, name=""):
        self.cs, self.A, self.B, self.name = settings, A, B, name
        self.fa_pos = A.Rm.T @ (frame_pos - A.pos)
        self.fa_R = A.Rm.T @ frame_R
        self.fb_pos = B.Rm.T @ (frame_pos - B.pos)
        self.fb_R = B.Rm.T @ frame_R
        self.rows: list[JointRow] = []
        # live servo targets (degrees, relative to the pose when the simulation started). They start at the
        # constraint's own targets; the UI / demo motion may change them while running without touching the scene.
        self.target = [float(x) for x in settings.drive_target]

    # -- measurements, also used by the UI / tests
    def frames(self):
        A, B = self.A, self.B
        RA, RB = A.Rm @ self.fa_R, B.Rm @ self.fb_R
        pA, pB = A.pos + A.Rm @ self.fa_pos, B.pos + B.Rm @ self.fb_pos
        return pA, RA, pB, RB

    def angles_deg(self):
        _, RA, _, RB = self.frames()
        return [math.degrees(a) for a in matrix_to_euler(RA.T @ RB)]

    def anchor_error(self):
        pA, _, pB, _ = self.frames()
        return float(np.linalg.norm(pB - pA))

    # -- solver
    def _row(self, kind, axis, value, lo, hi, rA, rB, h):
        if hi < lo:
            lo, hi = hi, lo
        if hi - lo < 1e-9:
            mode, C = "eq", value - lo
        elif value > hi:
            mode, C = "upper", value - hi
        elif value < lo:
            mode, C = "lower", value - lo
        else:
            return
        A, B = self.A, self.B
        if kind == "lin":
            k = _eff_mass(A, B, rA, rB, axis)
        else:
            k = float(axis @ (A.inv_Iw + B.inv_Iw) @ axis)
        if k < 1e-12:
            return
        r = JointRow()
        r.kind, r.axis, r.k, r.mode, r.acc, r.limit = kind, axis, k, mode, 0.0, 0.0
        r.bias = max(-MAX_BIAS, min(MAX_BIAS, BETA / h * C))
        self._finish_row(r, rA, rB)
        self.rows.append(r)
        self._geo = (rA, rB)

    def prepare(self, h):
        cs, A, B = self.cs, self.A, self.B
        self.rows = []
        pA, RA, pB, RB = self.frames()
        rA, rB = pA - A.pos, pB - B.pos
        self._geo = (rA, rB)
        e = pB - pA
        for i in range(3):
            if cs.use_limit_lin[i]:
                axis = RA[:, i]
                self._row("lin", axis, float(e @ axis), cs.lin_lower[i], cs.lin_upper[i], rA, rB, h)
        if not (any(cs.use_limit_ang) or any(cs.use_drive_ang)):
            return
        ang = matrix_to_euler(RA.T @ RB)
        ax0, ax2 = RA[:, 0], RB[:, 2]
        ax1 = _cross(ax2, ax0)
        axes = [ax0, normalize(ax1) if np.linalg.norm(ax1) > 1e-4 else None, ax2]
        for i in range(3):
            if cs.use_limit_ang[i] and axes[i] is not None:
                self._row("ang", axes[i], ang[i], math.radians(cs.ang_lower[i]),
                          math.radians(cs.ang_upper[i]), rA, rB, h)
        for i in range(3):                       # servo drives
            if cs.use_drive_ang[i] and axes[i] is not None:
                if cs.use_limit_ang[i]:
                    # a limited joint cannot go "the short way round" through its stop: clamp the target to
                    # the allowed range and approach it directly
                    lo, hi = sorted((cs.ang_lower[i], cs.ang_upper[i]))
                    err = math.radians(max(lo, min(hi, self.target[i]))) - ang[i]
                else:                                # a free joint takes the shortest way round (continuous roll)
                    err = (math.radians(self.target[i]) - ang[i] + math.pi) % (2 * math.pi) - math.pi
                vmax = math.radians(cs.drive_max_speed[i])
                self._motor_row(axes[i], max(-vmax, min(vmax, DRIVE_GAIN * err)),
                                max(cs.drive_max_torque[i], 0.0) * h)

    def _finish_row(self, r, rA, rB):
        """Precompute the row's Jacobian terms once per sub-step so solve() needs no cross products.

        Relative speed along the row = axis.(vB-vA) + jb.wB - ja.wA (linear rows) or axis.(wB-wA) (angular rows);
        an impulse lam changes the angular speeds by lam*ia (body A, subtracted) and lam*ib (body B).
        """
        if r.kind == "lin":
            r.ja, r.jb = _cross(rA, r.axis), _cross(rB, r.axis)
        else:
            r.ja = r.jb = r.axis
        r.ia, r.ib = self.A.inv_Iw @ r.ja, self.B.inv_Iw @ r.jb

    def _motor_row(self, axis, target_speed, max_impulse):
        k = float(axis @ (self.A.inv_Iw + self.B.inv_Iw) @ axis)
        if k < 1e-12:
            return
        r = JointRow()
        r.kind, r.axis, r.k, r.mode, r.acc = "ang", axis, k, "motor", 0.0
        r.bias, r.limit = -target_speed, max_impulse
        self._finish_row(r, *self._geo)
        self.rows.append(r)

    def solve(self):
        A, B = self.A, self.B
        for r in self.rows:
            if r.kind == "lin":
                vrel = float(r.axis @ (B.v - A.v) + r.jb @ B.w - r.ja @ A.w)
            else:
                vrel = float(r.axis @ (B.w - A.w))
            lam = -(vrel + r.bias) / r.k
            if r.mode == "upper":
                new = min(r.acc + lam, 0.0)
            elif r.mode == "lower":
                new = max(r.acc + lam, 0.0)
            elif r.mode == "motor":              # torque-limited: the servo cannot push harder than max torque
                new = max(-r.limit, min(r.limit, r.acc + lam))
            else:
                new = r.acc + lam
            lam, r.acc = new - r.acc, new
            if r.kind == "lin":
                A.v -= (lam * A.inv_mass) * r.axis
                B.v += (lam * B.inv_mass) * r.axis
            A.w -= lam * r.ia
            B.w += lam * r.ib


class PhysicsWorld:
    def __init__(self, scene):
        self.scene = scene
        self.bodies: list[Body] = []
        self.joints: list[Joint] = []
        self.log: list[str] = []
        self.ground = Body()
        self.time = 0.0
        self._no_collide: set = set()
        self.build()

    # ------------------------------------------------------------------ build
    def build(self):
        sc = self.scene
        sc.reset_sim_poses()
        self.bodies, self.joints, self.log, self.time = [], [], [], 0.0
        self._by_root: dict[int, Body] = {}
        self._static: dict[int, Body] = {}
        self._no_collide = set()

        def visit(o):
            if o.rigid_body and o.kind != "empty":
                self._make_body(o)
                return
            for c in o.children:
                visit(c)

        for r in sc.roots:
            visit(r)
        for i, b in enumerate(self.bodies):
            b.index = i
        for o in sc.all_objects():
            if o.constraint is not None:
                self._make_joint(o)

    def _make_body(self, root):
        sc = self.scene
        pos, q, _ = sc.world(root)
        Rr = quat_to_matrix(q)
        parts = []
        for o in root.walk():
            if o.is_shape:
                p, qq, s = sc.world(o)
                # a mesh (or a primitive with modifiers) is sized by its world scale; primitives by dims()
                d = tuple(float(x) for x in s) if meshgeom.uses_mesh(o) else shapes.dims(o.kind, o.params, s)
                parts.append((o, Rr.T @ (p - pos), Rr.T @ quat_to_matrix(qq), d))
        if not parts:
            self.log.append(f"'{root.name}' has rigid body enabled but contains no shapes - ignored")
            return
        active = root.body_type == "active"
        b = Body(root, active)
        b.friction, b.restitution = root.friction, root.restitution
        b.quat = q.copy()
        sph_c, sph_r, masses, exact = [], [], [], []
        for o, rp, rR, d in parts:
            as_mesh = meshgeom.uses_mesh(o)
            if not active and o.kind in ("cube", "plane") and not as_mesh:
                if o.kind == "cube":
                    exact.append(("b", rp, rR, np.array(d) / 2.0))
                else:
                    exact.append(("r", rp, rR, np.array(d) / 2.0))
                continue
            prox = meshgeom.proxy_spheres(sc, o, d) if as_mesh else shapes.proxy_spheres(o.kind, d)
            for c, r in prox:
                sph_c.append(rp + rR @ c)
                sph_r.append(r)
                masses.append(max(o.mass, 1e-4) / len(prox))
        sph_c = np.array(sph_c).reshape(-1, 3)
        sph_r = np.array(sph_r)
        com = np.zeros(3)
        if active:
            m = np.array(masses)
            M = float(m.sum())
            com = (sph_c * m[:, None]).sum(axis=0) / M
            I = np.zeros((3, 3))
            for c, r, mi in zip(sph_c - com, sph_r, m):
                I += 0.4 * mi * r * r * np.eye(3) + mi * (float(c @ c) * np.eye(3) - np.outer(c, c))
            I += np.eye(3) * 1e-6 * M
            b.inv_mass, b.I_local, b.inv_I_local = 1.0 / M, I, np.linalg.inv(I)
            b.v = np.array(root.initial_velocity, dtype=float)
            b.w = np.radians(np.array(root.initial_angular_velocity, dtype=float))
        b.com_local = com
        b.pos = pos + Rr @ com
        b.sph_c, b.sph_r = sph_c - com, sph_r
        b.exact = [(k, c - com, R, h) for k, c, R, h in exact]
        bound = 0.0
        for c, r in zip(b.sph_c, b.sph_r):
            bound = max(bound, float(np.linalg.norm(c)) + float(r))
        for k, c, R, h in b.exact:
            bound = max(bound, float(np.linalg.norm(c)) + float(np.linalg.norm(h)))
        b.bound = bound
        b.refresh()
        self.bodies.append(b)
        for o in root.walk():
            self._by_root[o.id] = b

    def _body_for(self, obj):
        if obj is None:
            return None
        for o in (obj, *obj.ancestors()):
            if o.id in self._by_root:
                return self._by_root[o.id]
        if obj.id not in self._static:
            p, q, _ = self.scene.world(obj)
            b = Body()
            b.pos, b.quat = np.array(p), np.array(q)
            b.refresh()
            self._static[obj.id] = b
        return self._static[obj.id]

    def _make_joint(self, o):
        cs = o.constraint
        o1, o2 = self.scene.get(cs.object1), self.scene.get(cs.object2)
        if o1 is None or o2 is None:
            self.log.append(f"constraint '{o.name}': assign both First and Second objects")
            return
        A, B = self._body_for(o1), self._body_for(o2)
        if A is B:
            self.log.append(f"constraint '{o.name}': both objects are the same body - ignored")
            return
        if A.inv_mass == 0 and B.inv_mass == 0:
            self.log.append(f"constraint '{o.name}': needs at least one Active object")
        fp, fq, _ = self.scene.world(o)
        self.joints.append(Joint(cs, A, B, fp, quat_to_matrix(fq), o.name))
        if cs.disable_collisions and A.index >= 0 and B.index >= 0:
            self._no_collide.add((min(A.index, B.index), max(A.index, B.index)))

    # ------------------------------------------------------------- simulation
    def apply_impulse(self, obj, impulse, point=None):
        b = self._body_for(obj)
        if b is None or b.inv_mass == 0:
            return
        impulse = np.asarray(impulse, dtype=float)
        b.v += impulse * b.inv_mass
        if point is not None:
            b.w += b.inv_Iw @ _cross(np.asarray(point) - b.pos, impulse)

    def step(self, frame_dt, substeps=8, iterations=10):
        h = frame_dt / max(1, substeps)
        for _ in range(max(1, substeps)):
            self._substep(h, iterations)
        self.time += frame_dt
        self._write_back()

    def _substep(self, h, iterations):
        sc = self.scene
        g = np.asarray(sc.gravity, dtype=float)
        self.ground.friction, self.ground.restitution = sc.ground_friction, sc.ground_restitution
        movers = [b for b in self.bodies if b.inv_mass > 0]
        for b in movers:
            o = b.obj
            if o.use_gravity:
                b.v += g * h
            F = (b.Rm @ o.force) if o.force_local else o.force
            T = (b.Rm @ o.torque) if o.torque_local else o.torque
            b.v += F * b.inv_mass * h
            b.w += b.inv_Iw @ (T - _cross(b.w, b.Iw @ b.w)) * h
            b.v /= 1.0 + o.linear_damping * h
            b.w /= 1.0 + o.angular_damping * h
        contacts = self._collide()
        for c in contacts:
            self._prepare_contact(c)
        for j in self.joints:
            j.prepare(h)
        for _ in range(iterations):
            for j in self.joints:
                j.solve()
            for c in contacts:
                self._solve_contact(c)
        for c in contacts:                                   # gentle penetration push-out
            corr = max(c.depth - SLOP, 0.0) * PUSH
            w = c.A.inv_mass + c.B.inv_mass
            if corr > 0 and w > 0:
                c.A.pos = c.A.pos - c.n * corr * c.A.inv_mass / w
                c.B.pos = c.B.pos + c.n * corr * c.B.inv_mass / w
        for b in movers:
            sp, sw = np.linalg.norm(b.v), np.linalg.norm(b.w)
            if sp > MAX_LIN_SPEED:
                b.v *= MAX_LIN_SPEED / sp
            if sw > MAX_ANG_SPEED:
                b.w *= MAX_ANG_SPEED / sw
            b.pos = b.pos + b.v * h
            b.quat = quat_integrate(b.quat, b.w, h)
            b.refresh()

    # -------------------------------------------------------------- contacts
    def _collide(self):
        out = []
        bodies = self.bodies
        for i, A in enumerate(bodies):
            for B in bodies[i + 1:]:
                if A.inv_mass == 0 and B.inv_mass == 0:
                    continue
                if (A.index, B.index) in self._no_collide:
                    continue
                if np.linalg.norm(A.pos - B.pos) > A.bound + B.bound:
                    continue
                if len(A.sph_r) and len(B.sph_r):
                    for _i, _j, p, n, d in collision.sphere_sphere(A.wc, A.sph_r, B.wc, B.sph_r):
                        out.append(Contact(A, B, p, n, d))
                for X, Y, sign in ((A, B, -1.0), (B, A, 1.0)):    # Y has exact shapes, X spheres
                    if not (len(X.sph_r) and Y.exact):
                        continue
                    for kind, c, R, half in Y.exact:
                        cw, Rw = Y.pos + Y.Rm @ c, Y.Rm @ R
                        if kind == "b":
                            hits = collision.spheres_vs_obb(X.wc, X.sph_r, cw, Rw, half)
                        else:
                            hits = collision.spheres_vs_rect(X.wc, X.sph_r, cw, Rw, half[:2])
                        for _i, p, n, d in hits:
                            # n points Y -> X; Contact wants A -> B
                            out.append(Contact(A, B, p, n * (1.0 if X is B else -1.0), d))
        if self.scene.ground_enabled:
            for b in self.bodies:
                if b.inv_mass > 0 and len(b.sph_r):
                    for _i, p, n, d in collision.spheres_vs_halfspace(b.wc, b.sph_r, self.scene.ground_z):
                        out.append(Contact(self.ground, b, p, n, d))
        return out

    def _prepare_contact(self, c):
        A, B, n = c.A, c.B, c.n
        c.rA, c.rB = c.point - A.pos, c.point - B.pos
        t = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
        c.t1 = normalize(_cross(n, t))
        c.t2 = _cross(n, c.t1)
        c.kn = max(_eff_mass(A, B, c.rA, c.rB, n), 1e-12)
        c.k1 = max(_eff_mass(A, B, c.rA, c.rB, c.t1), 1e-12)
        c.k2 = max(_eff_mass(A, B, c.rA, c.rB, c.t2), 1e-12)
        vn = float(self._rel_v(c) @ n)
        c.bounce = -c.e * vn if vn < -BOUNCE_THRESHOLD else 0.0
        c.an = c.a1 = c.a2 = 0.0

    @staticmethod
    def _rel_v(c):
        return (c.B.v + _cross(c.B.w, c.rB)) - (c.A.v + _cross(c.A.w, c.rA))

    def _solve_contact(self, c):
        vn = float(self._rel_v(c) @ c.n)
        lam = (c.bounce - vn) / c.kn
        new = max(c.an + lam, 0.0)
        lam, c.an = new - c.an, new
        _apply(c.A, c.B, c.rA, c.rB, lam * c.n)
        limit = c.mu * c.an
        for attr, t, k in (("a1", c.t1, c.k1), ("a2", c.t2, c.k2)):
            vt = float(self._rel_v(c) @ t)
            lam = -vt / k
            old = getattr(c, attr)
            new = max(-limit, min(limit, old + lam))
            setattr(c, attr, new)
            _apply(c.A, c.B, c.rA, c.rB, (new - old) * t)

    # ---------------------------------------------------------------- output
    def _write_back(self):
        for b in self.bodies:
            if b.inv_mass > 0 and b.obj is not None:
                b.obj.sim_pos = b.pos - b.Rm @ b.com_local
                b.obj.sim_quat = b.quat.copy()

    def body_of(self, obj):
        return self._by_root.get(obj.id)

    def kinetic_energy(self):
        e = 0.0
        for b in self.bodies:
            if b.inv_mass > 0:
                e += 0.5 * float(b.v @ b.v) / b.inv_mass + 0.5 * float(b.w @ b.Iw @ b.w)
        return e
