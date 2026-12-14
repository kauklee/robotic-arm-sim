import math
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.core import gizmo
from physics_sim.core.camera import OrbitCamera
from physics_sim.core.mathutil import euler_to_matrix, quat_to_matrix, rot_x, rot_z
from physics_sim.core.scene import Scene
from physics_sim.session import Session


def world_R(scene, obj):
    return quat_to_matrix(scene.world(obj)[1])


class TestRotate(unittest.TestCase):
    def test_global_rotation_premultiplies(self):
        s = Scene()
        o = s.new_object("cube")
        o.rotation = np.array([30.0, 40.0, 50.0])
        before = world_R(s, o)
        gizmo.rotate_world(s, o, np.array([0, 0, 1.0]), math.radians(90))
        np.testing.assert_allclose(world_R(s, o), rot_z(math.radians(90)) @ before, atol=1e-9)

    def test_local_rotation_postmultiplies(self):
        s = Scene()
        o = s.new_object("cube")
        o.rotation = np.array([30.0, 40.0, 50.0])
        before = world_R(s, o)
        axis = before[:, 0]                                  # the object's own X, in world space
        gizmo.rotate_world(s, o, axis, math.radians(35))
        np.testing.assert_allclose(world_R(s, o), before @ rot_x(math.radians(35)), atol=1e-9)

    def test_rotation_inside_rotated_group(self):
        s = Scene()
        g = s.new_object("group")
        g.rotation = np.array([0.0, 0.0, 60.0])
        o = s.new_object("cube", parent=g)
        o.rotation = np.array([10.0, 20.0, 30.0])
        before = world_R(s, o)
        gizmo.rotate_world(s, o, np.array([1.0, 0, 0]), math.radians(25))
        np.testing.assert_allclose(world_R(s, o), rot_x(math.radians(25)) @ before, atol=1e-9)

    def test_many_small_steps_stay_consistent(self):
        s = Scene()
        o = s.new_object("cube")
        expect = np.eye(3)
        rng = np.random.default_rng(1)
        for _ in range(200):
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis)
            ang = rng.uniform(-0.2, 0.2)
            gizmo.rotate_world(s, o, axis, ang)
            from physics_sim.core.mathutil import quat_from_axis_angle
            expect = quat_to_matrix(quat_from_axis_angle(axis, ang)) @ expect
        np.testing.assert_allclose(world_R(s, o), expect, atol=1e-6)


class TestMoveScale(unittest.TestCase):
    def test_translate_in_scaled_rotated_group(self):
        s = Scene()
        g = s.new_object("group", position=(1, 2, 3))
        g.rotation = np.array([0.0, 0.0, 90.0])
        g.scale = np.array([2.0, 2.0, 2.0])
        o = s.new_object("cube", position=(1, 0, 0), parent=g)
        before = s.world(o)[0].copy()
        gizmo.translate(s, o, [0.5, -1.0, 2.0])
        np.testing.assert_allclose(s.world(o)[0], before + [0.5, -1.0, 2.0], atol=1e-9)

    def test_scale_uniform_axis_and_clamp(self):
        s = Scene()
        o = s.new_object("cube")
        gizmo.scale_object(o, 2.0)
        np.testing.assert_allclose(o.scale, [2, 2, 2])
        gizmo.scale_object(o, 3.0, 1)
        np.testing.assert_allclose(o.scale, [2, 6, 2])
        for _ in range(200):
            gizmo.scale_object(o, 0.5)
        self.assertTrue(np.all(o.scale >= gizmo.MIN_SCALE))
        for _ in range(200):
            gizmo.scale_object(o, 2.0)
        self.assertTrue(np.all(o.scale <= gizmo.MAX_SCALE))

    def test_local_axis_mapping_for_global_handles(self):
        s = Scene()
        o = s.new_object("cube")
        o.rotation = np.array([0.0, 0.0, 90.0])               # local X now points along world Y
        self.assertEqual(gizmo.local_axis_for(s, o, "global", 1), 0)
        self.assertEqual(gizmo.local_axis_for(s, o, "global", 0), 1)
        self.assertEqual(gizmo.local_axis_for(s, o, "global", 2), 2)
        self.assertEqual(gizmo.local_axis_for(s, o, "local", 1), 1)

    def test_axis_param_recovers_distance_along_axis(self):
        cam = OrbitCamera()
        origin = np.array([1.0, 2.0, 0.5])
        axis = np.array([0.0, 1.0, 0.0])
        target = origin + axis * 1.7
        px, py, ok = cam.project(target, 900, 700)
        o, d = cam.ray(px, py, 900, 700)
        self.assertAlmostEqual(gizmo.axis_param(origin, axis, o, d), 1.7, places=5)

    def test_axis_param_parallel_returns_none(self):
        self.assertIsNone(gizmo.axis_param(np.zeros(3), np.array([0, 0, 1.0]),
                                           np.array([5.0, 0, 0]), np.array([0, 0, 1.0])))


class TestPicking(unittest.TestCase):
    def setUp(self):
        self.cam = OrbitCamera()
        self.origin = np.array([0.0, 0.0, 1.0])
        self.w, self.h = 1000, 800
        self.L = gizmo.screen_length(self.cam, self.origin, self.h)

    def _px(self, p):
        x, y, ok = self.cam.project(p, self.w, self.h)
        self.assertTrue(ok)
        return x, y

    def test_gizmo_has_constant_screen_size(self):
        near = OrbitCamera()
        near.distance = 4
        far = OrbitCamera()
        far.distance = 40
        for cam in (near, far):
            L = gizmo.screen_length(cam, cam.target, self.h)
            a = cam.project(cam.target, self.w, self.h)
            b = cam.project(cam.target + gizmo.camera_right(cam) * L, self.w, self.h)
            self.assertAlmostEqual(math.hypot(b[0] - a[0], b[1] - a[1]), 110.0, delta=2.0)

    def test_global_arrow_and_ring_hits(self):
        R = np.eye(3)
        for i in range(3):
            x, y = self._px(self.origin + R[:, i] * self.L * 0.5)
            self.assertEqual(gizmo.pick_handle(self.cam, self.origin, R, self.L, x, y, self.w, self.h),
                             ("move", i))
        for i in range(3):
            ring = gizmo.ring_points(self.origin, R, i, self.L * gizmo.RING_FRACTION)
            x, y = self._px(ring[7] * 0.5 + ring[8] * 0.5)
            hit = gizmo.pick_handle(self.cam, self.origin, R, self.L, x, y, self.w, self.h)
            self.assertIn(hit, [("ring", i), ("move", 0), ("move", 1), ("move", 2)])

    def test_ring_hit_far_from_arrows(self):
        R = np.eye(3)
        ring = gizmo.ring_points(self.origin, R, 2, self.L * gizmo.RING_FRACTION)      # Z ring (XY plane)
        # point on the ring halfway between X and Y arrows (45 deg): away from every arrow
        p = self.origin + np.array([1.0, 1.0, 0.0]) / math.sqrt(2) * self.L * gizmo.RING_FRACTION
        x, y = self._px(p)
        self.assertEqual(gizmo.pick_handle(self.cam, self.origin, R, self.L, x, y, self.w, self.h),
                         ("ring", 2))

    def test_local_frame_follows_rotation(self):
        s = Scene()
        o = s.new_object("cube", position=(0, 0, 1))
        o.rotation = np.array([0.0, 0.0, 90.0])
        origin, R = gizmo.frame(s, o, "local")
        np.testing.assert_allclose(R[:, 0], [0, 1, 0], atol=1e-9)
        L = gizmo.screen_length(self.cam, origin, self.h)
        x, y = self._px(origin + R[:, 0] * L * 0.6)
        self.assertEqual(gizmo.pick_handle(self.cam, origin, R, L, x, y, self.w, self.h), ("move", 0))
        _, Rg = gizmo.frame(s, o, "global")
        np.testing.assert_allclose(Rg, np.eye(3))

    def test_miss_returns_none(self):
        self.assertIsNone(gizmo.pick_handle(self.cam, self.origin, np.eye(3), self.L, 5, 5, self.w, self.h))


class TestGroupSelector(unittest.TestCase):
    def test_groups_for_excludes_self_and_descendants(self):
        s = Session()
        a, b, c = s.add("cube"), s.add("sphere"), s.add("cone")
        s.selection = [a, b]
        g1 = s.group_selected()
        s.selection = [g1, c]
        g2 = s.group_selected()                 # g2 contains g1 (which contains a, b) and c
        s.add("empty")                          # empties are not groups
        self.assertEqual({g.id for g in s.groups_for(a)}, {g1.id, g2.id})
        self.assertEqual({g.id for g in s.groups_for(c)}, {g1.id, g2.id})
        self.assertEqual({g.id for g in s.groups_for(g1)}, {g2.id})     # not itself
        self.assertEqual(s.groups_for(g2), [])                           # g1 is inside g2: excluded
        self.assertEqual(s.group_path(a), f"{g2.name} / {g1.name} / {a.name}")

    def test_set_group_keeps_world_transform_and_blocks_cycles(self):
        s = Session()
        o = s.add("cube")
        o.position = np.array([3.0, 1.0, 2.0])
        g = s.add("group")
        g.position = np.array([-1.0, 4.0, 0.0])
        g.rotation = np.array([0.0, 0.0, 45.0])
        before = s.scene.world(o)[0].copy()
        self.assertTrue(s.set_group(o, g))
        self.assertIs(o.parent, g)
        np.testing.assert_allclose(s.scene.world(o)[0], before, atol=1e-9)
        self.assertTrue(s.set_group(o, None))
        self.assertIsNone(o.parent)
        np.testing.assert_allclose(s.scene.world(o)[0], before, atol=1e-9)
        s.set_group(o, g)
        self.assertFalse(s.set_group(g, o))                     # g inside its own child: refused

    def test_selection_tops(self):
        s = Session()
        a, b = s.add("cube"), s.add("sphere")
        s.selection = [a, b]
        g = s.group_selected()
        s.selection = [g, a, b]
        self.assertEqual(s.selection_tops(), [g])


if __name__ == "__main__":
    unittest.main()
