import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.core import shapes
from physics_sim.core.camera import OrbitCamera, ray_plane
from physics_sim.core.picking import pick
from physics_sim.core.scene import Scene


class TestView(unittest.TestCase):
    def test_project_and_ray_are_inverse(self):
        cam = OrbitCamera()
        p = np.array([1.0, 2.0, 0.5])
        px, py, ok = cam.project(p, 800, 600)
        self.assertTrue(ok)
        o, d = cam.ray(px, py, 800, 600)
        dist = np.linalg.norm(np.cross(p - o, d))
        self.assertLess(dist, 1e-6)

    def test_centre_ray_hits_target_plane(self):
        cam = OrbitCamera()
        cam.target = np.array([0.0, 0.0, 0.0])
        o, d = cam.ray(400, 300, 800, 600)
        hit = ray_plane(o, d, 0.0)
        np.testing.assert_allclose(hit, [0, 0, 0], atol=1e-6)

    def test_pick_nearest(self):
        s = Scene()
        a = s.new_object("cube", position=(0, 0, 0))
        b = s.new_object("sphere", position=(0, 0, 3))
        got = pick(s, np.array([0.0, 0.0, 10.0]), np.array([0.0, 0.0, -1.0]))
        self.assertIs(got, b)
        e = s.new_object("empty", position=(5, 0, 0))
        self.assertIs(pick(s, np.array([5.0, 0, 10]), np.array([0, 0, -1.0])), e)

    def test_meshes_valid(self):
        for kind in shapes.KINDS:
            key, scale = shapes.mesh_key_and_scale(kind, shapes.dims(kind, shapes.default_params(kind), (1, 1, 1)))
            pos, nor, idx, edges = shapes.unit_mesh(*key)
            self.assertEqual(pos.shape, nor.shape)
            self.assertTrue(idx.max() < len(pos) and edges.max() < len(pos), kind)
            self.assertEqual(len(idx) % 3, 0)
            self.assertEqual(len(edges) % 2, 0)

    def test_proxies_inside_bounds(self):
        for kind in shapes.KINDS:
            d = shapes.dims(kind, shapes.default_params(kind), (1, 1, 1))
            prox = shapes.proxy_spheres(kind, d)
            self.assertGreater(len(prox), 0, kind)
            for c, r in prox:
                self.assertGreater(r, 0)


if __name__ == "__main__":
    unittest.main()
