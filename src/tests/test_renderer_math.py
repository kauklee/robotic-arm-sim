"""Runs the renderer's numpy code against a stubbed pyglet, so matrix / indexing bugs show up
without a display. It does NOT check the real pyglet API (that needs pyglet installed)."""
import os
import sys
import types
import unittest
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _stub_pyglet():
    pyglet = types.ModuleType("pyglet")
    gl = mock.MagicMock(name="pyglet.gl")
    graphics = types.ModuleType("pyglet.graphics")
    shader = types.ModuleType("pyglet.graphics.shader")
    shader.Shader = mock.MagicMock(name="Shader")
    shader.ShaderProgram = mock.MagicMock(name="ShaderProgram")
    pyglet.gl, pyglet.graphics = gl, graphics
    graphics.shader = shader
    mods = {"pyglet": pyglet, "pyglet.gl": gl, "pyglet.graphics": graphics,
            "pyglet.graphics.shader": shader}
    return mods


class TestRendererMath(unittest.TestCase):
    def setUp(self):
        self.patch = mock.patch.dict(sys.modules, _stub_pyglet())
        self.patch.start()
        for m in [m for m in sys.modules if m.startswith("physics_sim.ui")]:
            del sys.modules[m]
        from physics_sim.ui import renderer
        self.mod = renderer

    def tearDown(self):
        self.patch.stop()
        for m in [m for m in sys.modules if m.startswith("physics_sim.ui")]:
            del sys.modules[m]

    def _renderer(self):
        from physics_sim.core.camera import OrbitCamera
        r = self.mod.Renderer()
        r.begin(OrbitCamera(), 800, 600)
        return r

    def test_segments_in_every_direction(self):
        r = self._renderer()
        for d in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [-1, 0, 0], [0, 0, -2], [1, 1, 1], [0, -3, 0]):
            r.draw_segment([0.5, 0.5, 0.5], np.array([0.5, 0.5, 0.5]) + d, (1, 1, 1, 1))
        r.draw_segment([0, 0, 0], [0, 0, 0], (1, 1, 1, 1))        # zero length: skipped
        r.draw_axes(np.zeros(3), np.eye(3), 1.0)

    def test_every_shape_and_object_kind_draws(self):
        from physics_sim.core.scene import Scene
        from physics_sim.core import shapes
        sc = Scene()
        r = self._renderer()
        for kind in shapes.KINDS:
            for mode in ("solid", "wire", "solid+wire"):
                o = sc.new_object(kind)
                o.display = mode
                o.scale = np.array([1.0, 2.0, 0.5])
                r.draw_shape(sc, o, selected=(mode == "wire"))
            h = sc.new_object(kind)
            h.render = False
            r.draw_shape(sc, h, show_hidden=True)
            r.draw_shape(sc, h, show_hidden=False)
        e = sc.new_object("empty")
        e.rotation = np.array([30.0, 40.0, 50.0])
        r.draw_empty(sc, e, True)
        r.draw_grid(0.0)
        r.end()

    def test_gizmos_draw_in_both_frames(self):
        from physics_sim.core.mathutil import euler_to_matrix
        r = self._renderer()
        Rl = euler_to_matrix(0.3, 0.9, -1.2)
        for R in (np.eye(3), Rl):
            for active in (True, False):
                for hover in (None, ("move", 0), ("ring", 2)):
                    r.draw_gizmo(np.array([1.0, -2.0, 0.5]), R, 1.3, active, hover)
        r.draw_world_axes(2.0)
        r.draw_rod([0, 0, 0], [0, 0, 1], (1, 1, 1, 1), 0.05)
        r.draw_rod([0, 0, 0], [0, 0, 0], (1, 1, 1, 1), 0.05)          # zero length: skipped

    def test_mat4_is_flat_column_major(self):
        M = np.arange(16, dtype=float).reshape(4, 4)
        t = self.mod._mat4(M)
        self.assertIsInstance(t, tuple)
        self.assertEqual(len(t), 16)
        self.assertEqual(t[:4], (0.0, 4.0, 8.0, 12.0))             # first column of M


if __name__ == "__main__":
    unittest.main()
