import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.core.physics import PhysicsWorld
from physics_sim.core.scene import ConstraintSettings, Scene


def run(world, seconds, dt=1 / 60, fn=None):
    for _ in range(int(seconds / dt)):
        world.step(dt, substeps=8, iterations=10)
        if fn:
            fn(world)


def active(scene, kind, pos, **kw):
    o = scene.new_object(kind, position=pos)
    o.rigid_body, o.body_type = True, "active"
    for k, v in kw.items():
        setattr(o, k, np.array(v, dtype=float) if isinstance(v, (list, tuple)) else v)
    return o


class TestBasics(unittest.TestCase):
    def test_sphere_falls_and_rests_on_ground(self):
        s = Scene()
        ball = active(s, "sphere", (0, 0, 3))
        w = PhysicsWorld(s)
        run(w, 4)
        z = s.world(ball)[0][2]
        self.assertAlmostEqual(z, 0.5, delta=0.03)
        self.assertLess(w.kinetic_energy(), 0.05)

    def test_box_rests_on_passive_box(self):
        s = Scene()
        base = s.new_object("cube", position=(0, 0, -0.25))
        base.scale = np.array([6.0, 6.0, 0.5])
        base.rigid_body, base.body_type = True, "passive"
        s.ground_enabled = False
        box = active(s, "cube", (0, 0, 1.5))
        w = PhysicsWorld(s)
        run(w, 4)
        self.assertAlmostEqual(s.world(box)[0][2], 0.5, delta=0.06)
        self.assertEqual(s.world(base)[0][2], -0.25)       # passive never moves

    def test_directional_force(self):
        s = Scene()
        s.ground_enabled = False
        o = active(s, "sphere", (0, 0, 0), use_gravity=False, mass=2.0, force=(4.0, 0, 0),
                   linear_damping=0.0)
        w = PhysicsWorld(s)
        run(w, 1.0)
        self.assertAlmostEqual(s.world(o)[0][0], 0.5 * 2.0 * 1.0, delta=0.02)   # a = F/m = 2

    def test_torque_spins_body(self):
        s = Scene()
        s.ground_enabled = False
        o = active(s, "sphere", (0, 0, 0), use_gravity=False, mass=1.0, torque=(0, 0, 0.4),
                   angular_damping=0.0)
        w = PhysicsWorld(s)
        run(w, 1.0)
        b = w.body_of(o)
        inertia = 0.4 * 1.0 * 0.5 ** 2
        self.assertAlmostEqual(b.w[2], 0.4 / inertia, delta=0.05)

    def test_empty_and_non_rendering(self):
        s = Scene()
        e = s.new_object("empty")
        self.assertFalse(e.render)
        e.rigid_body = True
        w = PhysicsWorld(s)
        self.assertEqual(len(w.bodies), 0)


class TestGroups(unittest.TestCase):
    def test_group_is_one_rigid_body(self):
        s = Scene()
        a = s.new_object("cube", position=(-0.5, 0, 2))
        b = s.new_object("sphere", position=(0.5, 0, 2))
        g = s.group([a, b])
        g.rigid_body, g.body_type = True, "active"
        a.mass = b.mass = 1.0
        rel0 = s.world(b)[0] - s.world(a)[0]
        w = PhysicsWorld(s)
        self.assertEqual(len(w.bodies), 1)
        self.assertAlmostEqual(w.bodies[0].mass, 2.0, places=6)
        run(w, 1.0)
        rel1 = s.world(b)[0] - s.world(a)[0]
        # parts stay rigidly attached (rotation allowed, distance preserved)
        self.assertAlmostEqual(float(np.linalg.norm(rel1)), float(np.linalg.norm(rel0)), places=6)
        self.assertLess(s.world(g)[0][2], 2.0)

    def test_ungroup_keeps_world_pose(self):
        s = Scene()
        a = s.new_object("cube", position=(1, 2, 3))
        g = s.group([a])
        g.rotation = np.array([0, 0, 90.0])
        before = s.world(a)[0].copy()
        s.ungroup(g)
        np.testing.assert_allclose(s.world(a)[0], before, atol=1e-9)

    def test_save_load_roundtrip(self):
        s = Scene()
        a = s.new_object("torus", position=(1, 0, 0))
        a.mass = 3.0
        s.group([a])
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            s.save(p)
            t = Scene()
            t.load(p)
        objs = list(t.all_objects())
        self.assertEqual([o.kind for o in objs], ["group", "torus"])
        self.assertEqual(objs[1].mass, 3.0)


def make_gimbal(tilt_deg=25.0, ang_vel=(0, 0, 0), limits=None):
    """Passive anchor + active swinging rod, pivot empty between them (universal joint)."""
    s = Scene()
    s.ground_enabled = False
    anchor = s.new_object("cube", "Anchor", position=(0, 0, 3))
    anchor.scale = np.array([0.4, 0.4, 0.4])
    anchor.rigid_body, anchor.body_type = True, "passive"
    rod = s.new_object("cylinder", "Rod", position=(0, 0, 3))
    rod.scale = np.array([0.15, 0.15, 2.0])
    rod.rigid_body, rod.body_type = True, "active"
    rod.initial_angular_velocity = np.degrees(np.array(ang_vel))
    # hang the rod below the pivot and tilt it about the pivot (world X)
    t = math.radians(tilt_deg)
    rod.position = np.array([0.0, math.sin(t) * 1.0, 3 - math.cos(t) * 1.0])
    rod.rotation = np.array([-tilt_deg, 0, 0])
    pivot = s.new_object("empty", "Pivot", position=(0, 0, 3))
    cs = ConstraintSettings()
    cs.object1, cs.object2 = anchor.id, rod.id
    cs.use_limit_lin = [True, True, True]
    cs.use_limit_ang = [False, True, False]        # lock the middle axis; X and Z swing freely
    cs.ang_lower[1] = cs.ang_upper[1] = 0.0
    if limits:
        limits(cs)
    pivot.constraint = cs
    return s, rod, PhysicsWorld(s)


class TestGimbal(unittest.TestCase):
    def test_pivot_stays_attached_and_it_swings(self):
        s, rod, w = make_gimbal()
        j = w.joints[0]
        worst, angles = [0.0], []

        def watch(world):
            worst[0] = max(worst[0], j.anchor_error())
            angles.append(j.angles_deg())
        run(w, 4, fn=watch)
        self.assertLess(worst[0], 0.02, "linear axes must stay locked")
        a = [x[0] for x in angles]
        self.assertGreater(max(a) - min(a), 20.0, "free X axis must swing")
        self.assertLess(max(abs(x[1]) for x in angles), 2.0, "locked Y must not twist")

    def test_locked_axis_resists_spin(self):
        s, rod, w = make_gimbal(tilt_deg=0.0, ang_vel=(0, 3.0, 0))
        j = w.joints[0]
        worst = [0.0]
        run(w, 2, fn=lambda _w: worst.__setitem__(0, max(worst[0], abs(j.angles_deg()[1]))))
        self.assertLess(worst[0], 3.0)

    def test_second_free_axis(self):
        """Z (twist about the rod) is also free: spin about Z should persist."""
        s, rod, w = make_gimbal(tilt_deg=0.0, ang_vel=(0, 0, 2.0))
        run(w, 1.0)
        self.assertGreater(abs(w.joints[0].angles_deg()[2]), 40.0)
        self.assertLess(w.joints[0].anchor_error(), 0.02)

    def test_angular_limits_clamp_rotation(self):
        def limit_x(cs):
            cs.use_limit_ang[0] = True
            cs.ang_lower[0], cs.ang_upper[0] = -10.0, 10.0
        s, rod, w = make_gimbal(tilt_deg=0.0, limits=limit_x)
        w.bodies[1].w[:] = (4.0, 0, 0)               # kick it about X
        peak = [0.0]
        run(w, 1.5, fn=lambda _w: peak.__setitem__(0, max(peak[0], abs(w.joints[0].angles_deg()[0]))))
        self.assertLess(peak[0], 16.0)

    def test_hinge_preset_swings_about_one_axis(self):
        s, rod, w = make_gimbal(tilt_deg=20.0, limits=lambda cs: cs.apply_preset("HINGE"))
        j = w.joints[0]
        run(w, 2.0)
        self.assertLess(j.anchor_error(), 0.02)
        self.assertLess(abs(j.angles_deg()[1]), 2.0)


if __name__ == "__main__":
    unittest.main()
