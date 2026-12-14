"""Drives App's mouse handlers with fake pyglet / imgui objects (no display needed).

This checks my logic (move / resize / rotate / hover / camera fallbacks). It does not check that the
real pyglet and imgui_bundle accept the calls - that needs the libraries installed.
"""
import math
import os
import sys
import types
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.core import gizmo
from physics_sim.core.mathutil import quat_to_matrix
from physics_sim.session import Session
from physics_sim.ui.app import App

W, H = 1000, 800
LEFT, MIDDLE, RIGHT = 1, 2, 4


class FakeKeys(dict):
    def __missing__(self, k):
        return False


def make_app():
    app = object.__new__(App)
    key = types.SimpleNamespace(MOD_SHIFT=1, MOD_CTRL=2, LCTRL=100, RCTRL=101, ESCAPE=27, Z=122, Y=121,
                                SPACE=32, R=114, F=102, X=120, DELETE=127, G=103, D=100, S=115, O=111, N=110)
    mouse = types.SimpleNamespace(LEFT=LEFT, MIDDLE=MIDDLE, RIGHT=RIGHT)
    app.pyglet = types.SimpleNamespace(window=types.SimpleNamespace(key=key, mouse=mouse))
    io = types.SimpleNamespace(want_capture_mouse=False, want_text_input=False)
    app.imgui = types.SimpleNamespace(get_io=lambda: io)
    app.window = types.SimpleNamespace(get_size=lambda: (W, H))
    app.session = Session()
    app.session.set_mode("edit")                        # mouse editing only exists in Edit mode
    app.drag = app.axmove = app.rot = app.press = app.hover = None
    app.cdrag = app.band = app.uscale = None
    app.file_dialog = types.SimpleNamespace(is_open=False, escape=lambda: None)   # real one needs imgui
    app.keys = FakeKeys()
    app.io = io
    return app


def px(app, p):
    """Window mouse coords (pyglet: origin bottom-left) of a world point."""
    x, y, ok = app.session.camera.project(np.asarray(p, dtype=float), W, H)
    assert ok
    return x, H - y


class TestInteraction(unittest.TestCase):
    def setUp(self):
        self.app = make_app()
        s = self.app.session
        s.camera.target = np.array([0.0, 0.0, 0.5])
        self.cube_id = s.add("cube").id                # at (0, 0, 0.5), selected
        self.R = 1.0
        self.origin, _ = gizmo.frame(s.scene, self.cube, "global")
        self.L = gizmo.screen_length(s.camera, self.origin, H)

    def frame(self):
        """What the app does at the end of every frame."""
        a = self.app
        a.session.commit_history(hold=a.press is not None)

    @property
    def cube(self):
        """Looked up by id: undo / redo rebuild the scene's objects."""
        return self.app.session.scene.get(self.cube_id)

    def drag(self, button, start, end, modifiers=0, steps=8):
        a = self.app
        a.on_mouse_press(start[0], start[1], button, modifiers)
        self.frame()
        for k in range(1, steps + 1):
            x = start[0] + (end[0] - start[0]) * k / steps
            y = start[1] + (end[1] - start[1]) * k / steps
            a.on_mouse_drag(x, y, (end[0] - start[0]) / steps, (end[1] - start[1]) / steps, button, modifiers)
            self.frame()
        a.on_mouse_release(end[0], end[1], button, modifiers)
        self.frame()

    def pos(self):
        return np.array(self.app.session.scene.world(self.cube)[0])

    def free_spot(self, obj=None):
        """A pixel that hits the object (or its group) but no gizmo handle."""
        a, s = self.app, self.app.session
        obj = obj or self.cube
        c = np.array(s.scene.world(obj)[0])
        for off in np.mgrid[-1:2, -1:2, -1:2].reshape(3, -1).T * 0.4:
            x, y = px(a, c + off)
            if a._handle_at(x, y) is None and a._over_selection(x, y):
                return x, y
        self.fail("no handle-free pixel on the object")

    def rotation_matrix(self):
        return quat_to_matrix(self.app.session.scene.world(self.cube)[1])

    # ---------------------------------------------------------------- move
    def test_left_drag_on_object_moves_it_on_the_ground_plane(self):
        a = self.app
        start = self.free_spot()
        self.assertIsNone(a._handle_at(*start))
        end = (start[0] + 80, start[1])
        before = self.pos()
        self.drag(LEFT, start, end)
        after = self.pos()
        self.assertGreater(np.linalg.norm(after - before), 0.3)
        self.assertAlmostEqual(after[2], before[2], places=6)          # stayed on its plane

    def test_shift_drag_moves_vertically(self):
        a = self.app
        start = self.free_spot()
        before = self.pos()
        self.drag(LEFT, start, (start[0], start[1] + 60), modifiers=1)       # pyglet y is up: drag up
        after = self.pos()
        self.assertGreater(after[2] - before[2], 0.05)
        np.testing.assert_allclose(after[:2], before[:2], atol=1e-9)

    def test_left_drag_on_arrow_moves_along_that_axis_only(self):
        a = self.app
        for i in range(3):
            self.cube.position = np.array([0.0, 0.0, 0.5])
            origin = self.pos()
            start = px(a, origin + np.eye(3)[i] * self.L * 0.6)
            self.assertEqual(a._handle_at(*start), ("move", i))
            end_world = origin + np.eye(3)[i] * self.L * 1.6
            end = px(a, end_world)
            self.drag(LEFT, start, end)
            delta = self.pos() - origin
            self.assertGreater(delta[i], 0.3, f"axis {i}")
            others = [j for j in range(3) if j != i]
            np.testing.assert_allclose(delta[others], 0.0, atol=1e-6)

    def test_local_arrow_follows_object_rotation(self):
        a, s = self.app, self.app.session
        s.gizmo_space = "local"
        self.cube.rotation = np.array([0.0, 0.0, 90.0])               # local X -> world +Y
        origin = self.pos()
        start = px(a, origin + np.array([0.0, 1.0, 0.0]) * self.L * 0.6)
        self.assertEqual(a._handle_at(*start), ("move", 0))
        self.drag(LEFT, start, px(a, origin + np.array([0.0, 1.0, 0.0]) * self.L * 1.5))
        delta = self.pos() - origin
        self.assertGreater(delta[1], 0.3)
        self.assertAlmostEqual(delta[0], 0.0, places=6)

    # -------------------------------------------------------------- rotate
    def test_left_drag_on_ring_rotates_about_that_axis(self):
        a = self.app
        for i in range(3):
            self.cube.rotation = np.zeros(3)
            origin = self.pos()
            R = np.eye(3)
            ring = gizmo.ring_points(origin, R, i, self.L * gizmo.RING_FRACTION, n=40)
            # pick the ring point that is farthest from any arrow (45 degrees between its two axes)
            start = px(a, ring[5])
            hd = a._handle_at(*start)
            self.assertEqual(hd, ("ring", i), f"axis {i}: {hd}")
            end = px(a, ring[8])
            self.drag(LEFT, start, end)
            Rm = self.rotation_matrix()
            self.assertGreater(np.linalg.norm(Rm - np.eye(3)), 0.1, f"axis {i} did not rotate")
            axis = np.eye(3)[i]
            np.testing.assert_allclose(Rm @ axis, axis, atol=1e-6)    # the ring's own axis is unchanged

    def test_middle_drag_on_object_rotates_free(self):
        a = self.app
        start = self.free_spot()
        self.assertIsNone(a._handle_at(*start))
        self.drag(MIDDLE, start, (start[0] + 60, start[1] - 40))
        self.assertGreater(np.linalg.norm(self.rotation_matrix() - np.eye(3)), 0.1)
        np.testing.assert_allclose(self.pos(), self.origin, atol=1e-9)    # rotated in place

    def test_middle_drag_horizontal_turns_about_world_z(self):
        a = self.app
        start = self.free_spot()
        self.drag(MIDDLE, start, (start[0] + 100, start[1]))
        Rm = self.rotation_matrix()
        np.testing.assert_allclose(Rm @ np.array([0, 0, 1.0]), [0, 0, 1.0], atol=1e-9)
        self.assertGreater(abs(math.atan2(Rm[1, 0], Rm[0, 0])), 0.2)

    def test_middle_drag_on_empty_space_pans_camera(self):
        a = self.app
        before = a.session.camera.target.copy()
        self.drag(MIDDLE, (60, 60), (160, 100))
        self.assertGreater(np.linalg.norm(a.session.camera.target - before), 0.1)
        np.testing.assert_allclose(self.pos(), self.origin, atol=1e-9)
        self.assertTrue(np.allclose(self.rotation_matrix(), np.eye(3)))

    # -------------------------------------------------------------- resize
    def test_wheel_over_object_resizes_uniformly(self):
        a = self.app
        x, y = px(a, self.origin)                       # the centre: inside the dead zone, no handle
        self.assertIsNone(a._handle_at(x, y))
        d0 = a.session.camera.distance
        a.on_mouse_scroll(x, y, 0, 3)
        self.assertGreater(self.cube.scale[0], 1.2)
        np.testing.assert_allclose(self.cube.scale, self.cube.scale[0])
        a.on_mouse_scroll(x, y, 0, -6)
        self.assertLess(self.cube.scale[0], 1.0)
        self.assertEqual(a.session.camera.distance, d0)               # camera untouched

    def test_wheel_over_handle_resizes_one_axis(self):
        a = self.app
        x, y = px(a, self.origin + np.array([0.0, 1.0, 0.0]) * self.L * 0.6)
        self.assertEqual(a._handle_at(x, y), ("move", 1))
        a.on_mouse_scroll(x, y, 0, 2)
        self.assertEqual(self.cube.scale[0], 1.0)
        self.assertGreater(self.cube.scale[1], 1.1)
        self.assertEqual(self.cube.scale[2], 1.0)

    def test_wheel_elsewhere_or_with_ctrl_zooms_camera(self):
        a = self.app
        d0 = a.session.camera.distance
        a.on_mouse_scroll(40, 40, 0, 2)
        self.assertLess(a.session.camera.distance, d0)
        self.assertEqual(self.cube.scale[0], 1.0)
        d1 = a.session.camera.distance
        a.keys[100] = True                                              # LCTRL held
        x, y = px(a, self.origin)
        a.on_mouse_scroll(x, y, 0, 2)
        self.assertLess(a.session.camera.distance, d1)
        self.assertEqual(self.cube.scale[0], 1.0)

    def test_wheel_resizes_group_children_together(self):
        a, s = self.app, self.app.session
        b = s.add("sphere")
        b.position = np.array([2.0, 0.0, 0.5])
        s.selection = [self.cube, b]
        g = s.group_selected()
        x, y = self.free_spot(self.cube)
        a.on_mouse_scroll(x, y, 0, 2)
        factor = 1.08 ** 2                                               # two wheel notches
        np.testing.assert_allclose(g.scale, factor)
        # the group's centre is x=1; the sphere was 1 m from it, so it moves out by the same factor
        self.assertAlmostEqual(s.scene.world(b)[0][0], 1.0 + factor, places=6)
        self.assertAlmostEqual(s.scene.world(b)[0][1], 0.0, places=6)      # still on the same line

    # ------------------------------------------------------- state rules
    def test_nothing_edits_while_simulating(self):
        a, s = self.app, self.app.session
        s.set_mode("simulate")
        s.play()
        s.running = False
        x, y = px(a, self.origin)
        scale0 = self.cube.scale.copy()
        a.on_mouse_scroll(x, y, 0, 3)
        np.testing.assert_allclose(self.cube.scale, scale0)
        self.assertIsNone(a._handle_at(x, y))

    def test_hidden_active_gizmo_cannot_be_grabbed(self):
        a, s = self.app, self.app.session
        x, y = px(a, self.origin + np.array([1.0, 0, 0]) * self.L * 0.6)
        self.assertEqual(a._handle_at(x, y), ("move", 0))
        s.show_local_gizmo = False
        self.assertIsNone(a._handle_at(x, y))

    def test_ui_capturing_mouse_blocks_everything(self):
        a = self.app
        a.io.want_capture_mouse = True
        x, y = px(a, self.origin)
        d0 = a.session.camera.distance
        a.on_mouse_scroll(x, y, 0, 3)
        a.on_mouse_press(x, y, LEFT, 0)
        self.assertIsNone(a.press)
        self.assertEqual(a.session.camera.distance, d0)
        np.testing.assert_allclose(self.cube.scale, 1.0)

    def test_click_selects_and_empty_click_deselects(self):
        a, s = self.app, self.app.session
        other = s.add("sphere")
        other.position = np.array([4.0, 0.0, 0.5])
        s.selection = []
        x, y = px(a, other.position)
        a.on_mouse_press(x, y, LEFT, 0)
        a.on_mouse_release(x, y, LEFT, 0)
        self.assertEqual(s.selection, [other])
        a.on_mouse_press(30, 30, LEFT, 0)
        a.on_mouse_release(30, 30, LEFT, 0)
        self.assertEqual(s.selection, [])

    def test_hover_tracks_handle_and_is_highlighted(self):
        a = self.app
        x, y = px(a, self.origin + np.array([0.0, 0.0, 1.0]) * self.L * 0.6)
        a.on_mouse_motion(x, y, 0, 0)
        self.assertEqual(a.active_handle, ("move", 2))
        a.on_mouse_motion(30, 30, 0, 0)
        self.assertIsNone(a.active_handle)


class TestUndoOnCanvas(TestInteraction):
    """Every canvas gesture is exactly one undo step. (Re-runs the parent's tests too; that is fine.)"""

    def setUp(self):
        super().setUp()
        self.frame()                                    # commit the "Add cube" made in setUp
        self.base = len(self.app.session.undo_stack)

    def steps(self):
        return len(self.app.session.undo_stack) - self.base

    def test_free_move_is_one_step_and_undoes(self):
        a = self.app
        start = self.free_spot()
        before = self.pos()
        self.drag(LEFT, start, (start[0] + 90, start[1]), steps=12)
        moved = self.pos()
        self.assertGreater(np.linalg.norm(moved - before), 0.3)
        self.assertEqual(self.steps(), 1)
        self.assertEqual(a.session.undo_label(), "Move")
        a.session.undo()
        np.testing.assert_allclose(self.pos(), before, atol=1e-9)
        a.session.redo()
        np.testing.assert_allclose(self.pos(), moved, atol=1e-9)

    def test_arrow_move_is_one_step(self):
        a = self.app
        origin = self.pos()
        start = px(a, origin + np.array([1.0, 0, 0]) * self.L * 0.6)
        self.drag(LEFT, start, px(a, origin + np.array([1.0, 0, 0]) * self.L * 1.5))
        self.assertEqual(self.steps(), 1)
        a.session.undo()
        np.testing.assert_allclose(self.pos(), origin, atol=1e-9)

    def test_ring_and_wheel_press_rotation_are_one_step_each(self):
        a = self.app
        ring = gizmo.ring_points(self.pos(), np.eye(3), 2, self.L * gizmo.RING_FRACTION, n=40)
        self.drag(LEFT, px(a, ring[5]), px(a, ring[9]))
        self.assertEqual(self.steps(), 1)
        self.assertEqual(a.session.undo_label(), "Rotate")
        start = self.free_spot()
        self.drag(MIDDLE, start, (start[0] + 50, start[1] - 30))
        self.assertEqual(self.steps(), 2)
        a.session.undo()
        a.session.undo()
        self.assertTrue(np.allclose(self.rotation_matrix(), np.eye(3)))

    def test_wheel_burst_is_one_resize_step(self):
        a = self.app
        x, y = px(a, self.origin)
        for _ in range(5):
            a.on_mouse_scroll(x, y, 0, 1)
            self.frame()
        self.assertEqual(self.steps(), 1)
        self.assertEqual(a.session.undo_label(), "Resize")
        self.assertAlmostEqual(self.cube.scale[0], 1.08 ** 5, places=6)
        a.session.undo()
        np.testing.assert_allclose(next(iter(a.session.scene.all_objects())).scale, 1.0)

    def test_click_selection_and_camera_moves_are_not_steps(self):
        a, s = self.app, self.app.session
        x, y = px(a, self.origin)
        a.on_mouse_press(x, y, LEFT, 0)
        a.on_mouse_release(x, y, LEFT, 0)
        self.frame()
        a.on_mouse_scroll(40, 40, 0, 2)                  # camera zoom
        self.drag(RIGHT, (100, 100), (160, 130))         # orbit
        self.drag(MIDDLE, (60, 60), (160, 100))          # pan
        self.frame()
        self.assertEqual(self.steps(), 0)

    def test_ctrl_z_and_ctrl_y_keys(self):
        a, s = self.app, self.app.session
        start = self.free_spot()
        before = self.pos()
        self.drag(LEFT, start, (start[0] + 90, start[1]))
        moved = self.pos()
        a.on_key_press(122, 2)                           # Ctrl+Z
        np.testing.assert_allclose(self.pos(), before, atol=1e-9)
        a.on_key_press(121, 2)                           # Ctrl+Y
        np.testing.assert_allclose(self.pos(), moved, atol=1e-9)
        a.on_key_press(122, 2)
        a.on_key_press(122, 2 | 1)                       # Ctrl+Shift+Z = redo
        np.testing.assert_allclose(self.pos(), moved, atol=1e-9)

    def test_ctrl_z_ignored_while_a_drag_is_in_progress(self):
        a = self.app
        start = self.free_spot()
        a.on_mouse_press(start[0], start[1], LEFT, 0)
        a.on_mouse_drag(start[0] + 40, start[1], 40, 0, LEFT, 0)
        pos_mid = self.pos()
        a.on_key_press(122, 2)
        np.testing.assert_allclose(self.pos(), pos_mid, atol=1e-9)
        a.on_mouse_release(start[0] + 40, start[1], LEFT, 0)

    def test_ctrl_z_ignored_while_typing(self):
        a = self.app
        start = self.free_spot()
        self.drag(LEFT, start, (start[0] + 90, start[1]))
        moved = self.pos()
        a.io.want_text_input = True
        a.on_key_press(122, 2)
        np.testing.assert_allclose(self.pos(), moved, atol=1e-9)


if __name__ == "__main__":
    unittest.main()
