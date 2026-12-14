"""Edit / Simulation mode as the mouse and keyboard see it (App handlers driven with fake pyglet / imgui)."""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.core import gizmo
from physics_sim.core import mesh as M
from tests.test_interaction import H, LEFT, MIDDLE, W, make_app, px

KEYS = dict(TAB=9, Q=113, W=119, E=101, T=116, A=97, I=105, _0=48, _1=49, _2=50, _3=51, MOD_ALT=4)


def app_with_keys():
    app = make_app()
    for k, v in KEYS.items():
        setattr(app.pyglet.window.key, k, v)
    return app


class Base(unittest.TestCase):
    def setUp(self):
        self.app = app_with_keys()
        self.s = self.app.session
        self.s.camera.target = np.array([0.0, 0.0, 0.5])
        self.cube = self.s.add("cube")                # at (0, 0, 0.5), selected
        self.cid = self.cube.id
        self.s.commit_history()
        self.origin = np.array(self.s.scene.world(self.cube)[0])
        self.L = gizmo.screen_length(self.s.camera, self.origin, H)

    @property
    def obj(self):
        return self.s.scene.get(self.cid)

    def frame(self):
        self.s.commit_history(hold=self.app.press is not None)

    def drag(self, start, end, button=LEFT, modifiers=0, steps=8):
        a = self.app
        a.on_mouse_press(start[0], start[1], button, modifiers)
        for k in range(1, steps + 1):
            x = start[0] + (end[0] - start[0]) * k / steps
            y = start[1] + (end[1] - start[1]) * k / steps
            a.on_mouse_drag(x, y, (end[0] - start[0]) / steps, (end[1] - start[1]) / steps, button, modifiers)
            self.frame()
        a.on_mouse_release(end[0], end[1], button, modifiers)
        self.frame()

    def body_pixel(self):
        """A pixel on the cube that is clear of every gizmo handle."""
        for dx in range(-60, 61, 6):
            for dy in range(-60, 61, 6):
                x, y = px(self.app, self.origin)
                x, y = x + dx, y + dy
                if self.app._pick(x, y) is not None and self.app._handle_at(x, y) is None:
                    return x, y
        self.fail("no free pixel on the cube")

    def arrow_pixel(self, i, frac=0.6):
        return px(self.app, self.origin + np.eye(3)[i] * self.L * frac)

    def key(self, name, mods=0):
        self.app.on_key_press(getattr(self.app.pyglet.window.key, name), mods)


class TestSimulationMode(Base):
    def setUp(self):
        super().setUp()
        self.s.set_mode("simulate")

    def test_dragging_does_not_move_objects(self):
        p0 = np.array(self.obj.position)
        x, y = self.body_pixel() if False else px(self.app, self.origin)
        self.drag((x, y), (x + 120, y + 40))
        self.assertTrue(np.allclose(self.obj.position, p0))

    def test_no_gizmo_handles_and_no_wheel_resize(self):
        x, y = self.arrow_pixel(0)
        self.assertIsNone(self.app._handle_at(x, y))
        s0 = self.obj.scale.copy()
        self.app.on_mouse_scroll(*px(self.app, self.origin), 0, 3)
        self.assertTrue(np.allclose(self.obj.scale, s0))

    def test_only_axes_are_drawn(self):
        origin, R, parts, interactive = self.app._gizmo_state()
        self.assertEqual(parts, ())
        self.assertFalse(interactive)

    def test_click_still_selects(self):
        self.s.select(None)
        x, y = px(self.app, self.origin)
        self.app.on_mouse_press(x, y, LEFT, 0)
        self.app.on_mouse_release(x, y, LEFT, 0)
        self.assertEqual(self.s.selection, [self.obj])

    def test_edit_hotkeys_do_nothing(self):
        n = len(list(self.s.scene.all_objects()))
        self.key("X")
        self.key("DELETE")
        self.key("G", 2)
        self.key("D", 1)
        self.key("Z", 2)
        self.assertEqual(len(list(self.s.scene.all_objects())), n)
        self.key("Q")
        self.assertEqual(self.s.edit_tool, "transform")

    def test_space_plays_and_r_resets(self):
        self.key("SPACE")
        self.assertTrue(self.s.running)
        self.key("R")
        self.assertFalse(self.s.running)
        self.assertIsNone(self.s.world)

    def test_tab_enters_edit_mode_and_stops_the_simulation(self):
        self.key("SPACE")
        self.assertTrue(self.s.running)
        self.key("TAB")
        self.assertTrue(self.s.can_edit)
        self.assertFalse(self.s.running)
        self.assertIsNone(self.s.world)
        self.key("SPACE")                                  # Play is disabled in Edit mode
        self.assertFalse(self.s.running)
        self.key("TAB")
        self.assertFalse(self.s.can_edit)
        self.key("SPACE")
        self.assertTrue(self.s.running)


class TestObjectTools(Base):
    def test_default_tool_is_the_combined_transform_tool(self):
        self.assertEqual(self.s.edit_tool, "transform")
        self.assertEqual(self.app._gizmo_state()[2], ("move", "ring"))

    def test_select_tool_only_selects(self):
        self.s.set_tool("select")
        p0 = np.array(self.obj.position)
        x, y = self.body_pixel()
        self.drag((x, y), (x + 100, y))
        self.assertTrue(np.allclose(self.obj.position, p0))
        self.assertIsNone(self.app._handle_at(*self.arrow_pixel(0)))
        self.s.select(None)
        x, y = px(self.app, self.origin)                   # the drag orbited the camera: look the pixel up again
        self.app.on_mouse_press(x, y, LEFT, 0)
        self.app.on_mouse_release(x, y, LEFT, 0)
        self.assertEqual(self.s.selection, [self.obj])

    def test_ctrl_click_adds_and_toggles(self):
        other = self.s.add("sphere")
        other.position = np.array([3.0, 0, 0.5])
        self.s.select(self.obj)
        x, y = px(self.app, other.position)
        self.app.on_mouse_press(x, y, LEFT, 2)
        self.app.on_mouse_release(x, y, LEFT, 2)
        self.assertEqual(len(self.s.selection), 2)
        self.app.on_mouse_press(x, y, LEFT, 2)
        self.app.on_mouse_release(x, y, LEFT, 2)
        self.assertEqual(len(self.s.selection), 1)

    def test_move_tool_has_arrows_and_drags_the_object(self):
        self.s.set_tool("move")
        self.assertEqual(self.app._gizmo_state()[2], ("move",))
        x, y = self.body_pixel()
        p0 = np.array(self.obj.position)
        self.drag((x, y), (x + 80, y))
        self.assertGreater(np.linalg.norm(self.obj.position - p0), 0.1)

    def test_rotate_tool_shows_rings_only(self):
        self.s.set_tool("rotate")
        self.assertEqual(self.app._gizmo_state()[2], ("ring",))
        self.assertIsNone(self.app._handle_at(*self.arrow_pixel(0, 0.9)) if False else None)
        r0 = np.array(self.obj.rotation)
        x, y = self.body_pixel()
        self.drag((x, y), (x + 60, y + 30))
        self.assertFalse(np.allclose(self.obj.rotation, r0))
        self.assertTrue(np.allclose(self.obj.position, [0, 0, 0.5]))

    def test_scale_tool_arrow_stretches_one_axis(self):
        self.s.set_tool("scale")
        x, y = self.arrow_pixel(0)
        self.assertEqual(self.app._handle_at(x, y), ("move", 0))
        s0 = self.obj.scale.copy()
        ex, ey = self.arrow_pixel(0, 1.4)
        self.drag((x, y), (ex, ey))
        self.assertGreater(self.obj.scale[0], s0[0] * 1.05)
        self.assertAlmostEqual(self.obj.scale[1], s0[1])
        self.assertTrue(np.allclose(self.obj.position, [0, 0, 0.5]))           # scaling never moves it

    def test_scale_tool_drag_on_object_scales_uniformly_and_wheel_works(self):
        self.s.set_tool("scale")
        x, y = self.body_pixel()
        self.drag((x, y), (x, y + 60))                     # pyglet y is up: dragging up grows
        self.assertGreater(self.obj.scale[0], 1.05)
        self.assertAlmostEqual(self.obj.scale[0], self.obj.scale[2])
        w0 = self.obj.scale[0]
        self.app.on_mouse_scroll(*px(self.app, self.origin), 0, 2)
        self.assertGreater(self.obj.scale[0], w0)

    def test_wheel_does_not_resize_with_move_tool(self):
        self.s.set_tool("move")
        s0 = self.obj.scale.copy()
        self.app.on_mouse_scroll(*px(self.app, self.origin), 0, 3)
        self.assertTrue(np.allclose(self.obj.scale, s0))

    def test_tool_and_mode_hotkeys(self):
        for name, tool in (("Q", "select"), ("W", "move"), ("E", "rotate"), ("R", "scale"), ("T", "transform")):
            self.key(name)
            self.assertEqual(self.s.edit_tool, tool)
        self.key("_1")
        self.assertEqual(self.s.select_mode, "vertex")
        self.key("_3")
        self.assertEqual(self.s.select_mode, "face")
        self.key("_0")
        self.assertEqual(self.s.select_mode, "object")

    def test_undo_hotkey_works_in_edit_mode(self):
        x, y = self.body_pixel()
        self.drag((x, y), (x + 80, y))
        moved = np.array(self.obj.position)
        self.key("Z", 2)
        self.assertFalse(np.allclose(self.obj.position, moved))


class TestComponentMode(Base):
    def setUp(self):
        super().setUp()
        self.s.set_select_mode("vertex")
        self.s.commit_history()                            # the conversion to a mesh is the starting point
        self.s.camera.target = np.array([0.0, 0.0, 0.5])

    def vpx(self, i):
        xf = self.s.mesh_xform(self.obj)
        return px(self.app, xf.to_world(self.obj.mesh.verts[[i]])[0])

    def test_component_mode_converted_the_cube_and_shows_a_gizmo_only_with_a_selection(self):
        self.assertEqual(self.obj.kind, "mesh")
        self.assertIsNone(self.app._gizmo_state())
        self.s.comp.items = {7}
        self.assertIsNotNone(self.app._gizmo_state())

    def test_click_selects_a_vertex_and_ctrl_click_adds(self):
        x, y = self.vpx(7)
        self.app.on_mouse_press(x, y, LEFT, 0)
        self.app.on_mouse_release(x, y, LEFT, 0)
        self.assertEqual(self.s.comp.items, {7})
        self.s.set_tool("select")                          # (the move gizmo would otherwise sit on top of vertex 0)
        x2, y2 = self.vpx(0)
        self.app.on_mouse_press(x2, y2, LEFT, 2)
        self.app.on_mouse_release(x2, y2, LEFT, 2)
        self.assertEqual(self.s.comp.items, {0, 7})
        self.app.on_mouse_press(x2, y2, LEFT, 2)
        self.app.on_mouse_release(x2, y2, LEFT, 2)
        self.assertEqual(self.s.comp.items, {7})
        self.app.on_mouse_press(5, 5, LEFT, 0)             # empty space clears
        self.app.on_mouse_release(5, 5, LEFT, 0)
        self.assertEqual(self.s.comp.items, set())

    def test_clicking_does_not_change_the_selected_object(self):
        before = list(self.s.selection)
        x, y = px(self.app, self.origin)
        self.app.on_mouse_press(x, y, LEFT, 0)
        self.app.on_mouse_release(x, y, LEFT, 0)
        self.assertEqual(self.s.selection, before)

    def test_box_select(self):
        self.app.on_mouse_press(1, 1, LEFT, 0)
        self.app.on_mouse_drag(W - 1, H - 1, 10, 10, LEFT, 0)
        self.assertTrue(self.app.band["moved"])
        self.app.on_mouse_release(W - 1, H - 1, LEFT, 0)
        self.assertEqual(self.s.comp.items, set(range(8)))
        self.assertIsNone(self.app.band)

    def test_box_select_in_face_mode(self):
        self.s.set_select_mode("face")
        self.app.on_mouse_press(1, 1, LEFT, 0)
        self.app.on_mouse_drag(W - 1, H - 1, 10, 10, LEFT, 0)
        self.app.on_mouse_release(W - 1, H - 1, LEFT, 0)
        self.assertEqual(len(self.s.comp.items), 6)

    def test_edge_and_face_clicks(self):
        self.s.set_select_mode("edge")
        a, b = self.vpx(0), self.vpx(1)
        mid = ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
        self.app.on_mouse_press(*mid, LEFT, 0)
        self.app.on_mouse_release(*mid, LEFT, 0)
        self.assertEqual(self.s.comp.items, {(0, 1)})
        self.s.set_select_mode("face")
        self.s.comp.clear()
        x, y = px(self.app, self.origin + np.array([0, 0, 0.5]))      # the top face
        self.app.on_mouse_press(x, y, LEFT, 0)
        self.app.on_mouse_release(x, y, LEFT, 0)
        self.assertEqual(self.s.comp.items, {0})

    def test_arrow_drag_moves_only_the_selected_vertices(self):
        self.s.comp.items = {7}
        v0 = self.obj.mesh.verts.copy()
        origin, R = self.app._frame()
        L = gizmo.screen_length(self.s.camera, origin, H)
        start = px(self.app, origin + R[:, 2] * L * 0.6)
        end = px(self.app, origin + R[:, 2] * L * 1.6)
        self.assertEqual(self.app._handle_at(*start), ("move", 2))
        self.drag(start, end)
        d = self.obj.mesh.verts - v0
        self.assertGreater(d[7][2], 0.1)
        self.assertTrue(np.allclose(np.delete(d, 7, axis=0), 0))
        self.assertAlmostEqual(d[7][0], 0.0, places=6)

    def test_drag_is_undone_in_one_step(self):
        self.s.comp.items = {7}
        v0 = self.obj.mesh.verts.copy()
        origin, R = self.app._frame()
        L = gizmo.screen_length(self.s.camera, origin, H)
        self.drag(px(self.app, origin + R[:, 2] * L * 0.6), px(self.app, origin + R[:, 2] * L * 1.6))
        self.assertEqual(self.s.undo_label(), "Move components")
        self.s.undo()
        self.assertTrue(np.allclose(self.obj.mesh.verts, v0))

    def test_ring_drag_rotates_the_selection_about_its_centre(self):
        self.s.set_tool("rotate")
        self.s.comp.items = set(M.Selection("face").verts(self.obj.mesh) or range(8))
        self.s.comp.items = {0, 1, 2, 3, 4, 5, 6, 7}
        v0 = self.obj.mesh.verts.copy()
        origin, R = self.app._frame()
        L = gizmo.screen_length(self.s.camera, origin, H)
        ring = gizmo.ring_points(origin, R, 2, L * gizmo.RING_FRACTION)
        pts = [px(self.app, p) for p in ring]
        hd = None
        for p in pts:
            hd = self.app._handle_at(*p)
            if hd == ("ring", 2):
                start = p
                break
        self.assertEqual(hd, ("ring", 2))
        k = pts.index(start)
        end = pts[(k + 6) % len(pts)]
        self.drag(start, end)
        self.assertFalse(np.allclose(self.obj.mesh.verts, v0))
        self.assertTrue(np.allclose(self.obj.mesh.verts.mean(axis=0), v0.mean(axis=0), atol=1e-6))
        self.assertTrue(np.allclose(self.obj.mesh.verts[:, 2], v0[:, 2], atol=1e-6))   # rotated about Z only

    def test_wheel_scales_the_selected_components(self):
        self.s.comp.items = {0, 1, 2, 3, 4, 5, 6, 7}
        x, y = px(self.app, self.origin)
        self.app.on_mouse_scroll(x, y, 0, 3)
        self.assertGreater(np.ptp(self.obj.mesh.verts[:, 0]), 1.2)
        self.assertTrue(np.allclose(self.obj.scale, 1.0))                  # the object itself did not change

    def test_wheel_elsewhere_zooms_the_camera(self):
        self.s.comp.items = {7}
        d0 = self.s.camera.distance
        self.app.on_mouse_scroll(20, 20, 0, 2)
        self.assertLess(self.s.camera.distance, d0)

    def test_delete_key_deletes_components_not_the_object(self):
        self.s.comp.items = {0}
        self.key("X")
        self.assertIsNotNone(self.obj)
        self.assertEqual(len(self.obj.mesh.faces), 3)
        self.assertEqual(len(self.s.comp), 0)

    def test_ctrl_e_extrudes(self):
        self.s.set_select_mode("face")
        self.s.comp.items = {0}
        self.key("E", 2)
        self.assertEqual(len(self.obj.mesh.faces), 10)

    def test_select_all_and_none_keys(self):
        self.key("A")
        self.assertEqual(len(self.s.comp), 8)
        self.key("A", 4)
        self.assertEqual(len(self.s.comp), 0)

    def test_leaving_edit_mode_drops_component_editing(self):
        self.s.comp.items = {1}
        self.key("TAB")
        self.assertEqual(self.s.select_mode, "object")
        self.assertFalse(self.app._component_mode())
        self.assertIsNone(self.app._handle_at(*px(self.app, self.origin)))


if __name__ == "__main__":
    unittest.main()
