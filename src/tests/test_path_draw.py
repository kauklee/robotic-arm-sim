"""Create Path: the 2D canvas placed in the arm's 3D space, reach limits, shape tools, building paths."""
import math
import unittest

import numpy as np

from physics_sim.core import presets
from physics_sim.core import path_draw as pdw
from physics_sim.session import Session


def demo():
    s = Session()
    s.load_demo(presets.SQUARE_DEMO_NAME)
    return s, s.painter, s.painter.get_drawing(s.scene)


def drag(pd, a, b):
    pd.press(*a)
    pd.move(*b)
    pd.release(*b)


class TestPlacement(unittest.TestCase):
    def test_world_local_round_trip_and_rotation(self):
        pl = pdw.CanvasPlacement(cx=1.0, cy=0.5, base_z=0.1, hover=0.02, angle=30.0)
        for u, v in ((0.0, 0.0), (0.3, -0.2), (-0.5, 0.4)):
            x, y, z = pl.to_world(u, v)
            self.assertAlmostEqual(z, 0.12)
            np.testing.assert_allclose(pl.to_local(x, y), (u, v), atol=1e-12)
        x, y, _ = pl.to_world(1.0, 0.0)                           # u axis turned 30 degrees
        self.assertAlmostEqual(math.degrees(math.atan2(y - 0.5, x - 1.0)), 30.0, places=6)
        self.assertEqual(len(pl.corners()), 4)

    def test_clamp_keeps_values_in_range(self):
        pl = pdw.CanvasPlacement(width=99, height=-1, hover=5, lift=0, cx=40)
        pl.clamp()
        self.assertEqual((pl.width, pl.height, pl.hover, pl.lift, pl.cx), (2.5, 0.1, 0.15, 0.05, 3.0))

    def test_default_placement_matches_the_real_canvas(self):
        s, pt, pd = demo()
        pl = pd.placement
        self.assertAlmostEqual(pl.cx, 1.2)
        self.assertAlmostEqual(pl.base_z, pt.canvas_top(s.scene))
        self.assertAlmostEqual((pl.width, pl.height), (1.3, 1.3))


class TestShapes(unittest.TestCase):
    def test_outlines(self):
        r = pdw.shape_points("rectangle", (0, 0), (2, 1))
        self.assertEqual((len(r), r[0] == r[-1]), (5, True))
        c = pdw.shape_points("circle", (1, 1), (1.5, 1))
        self.assertTrue(all(abs(math.hypot(u - 1, v - 1) - 0.5) < 1e-9 for u, v in c))
        self.assertEqual(c[0], c[-1])
        e = pdw.shape_points("ellipse", (0, 0), (2, 1))
        self.assertAlmostEqual(max(u for u, _ in e), 2.0)
        self.assertAlmostEqual(max(v for _, v in e), 1.0)
        self.assertEqual(len(pdw.shape_points("polygon", (0, 0), (1, 0), sides=6)), 7)
        st = pdw.shape_points("star", (0, 0), (1, 0), sides=5)
        self.assertEqual(len(st), 11)
        self.assertAlmostEqual(math.hypot(*st[1]), 0.4)           # inner points sit at 40 %
        self.assertEqual(pdw.shape_points("line", (0, 0), (1, 1)), [(0, 0), (1, 1)])
        with self.assertRaises(ValueError):
            pdw.shape_points("blob", (0, 0), (1, 1))


class TestReach(unittest.TestCase):
    def test_region_follows_the_placement(self):
        s, pt, pd = demo()
        _, _, _, frac_here = pd.region()
        self.assertGreater(frac_here, 0.8)                         # the real canvas is mostly reachable
        self.assertLess(frac_here, 1.0)                            # but the far corners are not
        self.assertTrue(pd.reach.ok(0.0, 0.0))
        pd.placement.cx = 3.0                                      # moved out of the arm's reach
        self.assertEqual(pd.region()[3], 0.0)
        self.assertFalse(pd.reach.ok(0.0, 0.0))
        pd.placement.cx, pd.placement.width = 1.2, 0.5             # smaller canvas: all of it reachable
        self.assertFalse(pd.reach.ok(0.4, 0.0))                    # outside the rectangle itself
        pd.placement.height = 0.5
        self.assertEqual(pd.region()[3], 1.0)

    def test_lifted_height_also_counts(self):
        s, pt, pd = demo()
        pd.placement.lift = 0.5                                    # approaching from higher cuts the reach
        high = pd.region()[3]
        pd.placement.lift = 0.05
        self.assertGreaterEqual(pd.region()[3], high)

    def test_rotation_moves_the_reachable_region(self):
        s, pt, pd = demo()
        pd.placement.cx, pd.placement.cy = 1.8, 0.0                # far edge of the reach
        a = pd.reach.ok(0.45, 0.0)
        pd.placement.angle = 180.0                                 # now +u points back towards the arm
        self.assertNotEqual(a, pd.reach.ok(0.45, 0.0))

    def test_every_reachable_cell_is_really_reachable_for_the_arm(self):
        s, pt, pd = demo()
        pl = pd.placement
        nu, nv, runs, _ = pd.region(12)
        for iv, a, b in runs[:: max(1, len(runs) // 6)]:
            u = -pl.width / 2 + (a + 0.5) * pl.width / nu
            v = -pl.height / 2 + (iv + 0.5) * pl.height / nv
            x, y, z = pl.to_world(u, v)
            ang = pt.kin.ik((x, y, z))
            self.assertIsNotNone(ang)
            np.testing.assert_allclose(pt.kin.fk(ang), (x, y, z), atol=1e-6)


class TestDrawing(unittest.TestCase):
    def test_rectangle_drag_adds_a_shape(self):
        s, pt, pd = demo()
        pd.set_tool("rectangle")
        drag(pd, (-0.2, -0.2), (0.2, 0.2))
        self.assertEqual((len(pd.strokes), pd.strokes[0].kind, pd.message), (1, "rectangle", ""))
        self.assertEqual(pd.version, 1)

    def test_tiny_drag_is_ignored(self):
        s, pt, pd = demo()
        pd.set_tool("circle")
        drag(pd, (0, 0), (0.001, 0))
        self.assertEqual(pd.strokes, [])

    def test_shape_outside_reach_is_refused_with_a_reason(self):
        s, pt, pd = demo()
        pd.set_tool("circle")
        drag(pd, (0.55, 0.55), (0.9, 0.55))                       # sticks out of the canvas / reach
        self.assertEqual(pd.strokes, [])
        self.assertIn("reach", pd.message)
        pd.placement.cx = 3.0
        pd.set_tool("line")
        drag(pd, (-0.1, 0), (0.1, 0))
        self.assertEqual(pd.strokes, [])

    def test_preview_turns_invalid_outside_reach(self):
        s, pt, pd = demo()
        pd.set_tool("rectangle")
        pd.press(-0.2, -0.2)
        pd.move(0.2, 0.2)
        pts, valid = pd.preview()
        self.assertTrue(valid)
        pd.move(0.9, 0.9)
        self.assertFalse(pd.preview()[1])
        pd.cancel()
        self.assertIsNone(pd.preview())

    def test_freehand_keeps_only_the_reachable_part(self):
        s, pt, pd = demo()
        pd.placement.cx = 1.9                                     # the right half of the canvas is out of reach
        pd.set_tool("freehand")
        pd.press(-0.5, 0.0)
        for i in range(1, 111):
            pd.move(-0.5 + i * 0.01, 0.0)
        pd.release(0.6, 0.0)
        self.assertGreaterEqual(len(pd.strokes), 1)
        for st in pd.strokes:
            self.assertTrue(all(pd.reach.ok(*p) for p in st.points))
        self.assertLess(max(p[0] for st in pd.strokes for p in st.points), 0.6)
        self.assertIn("left out", pd.message)

    def test_polyline_refuses_unreachable_vertices(self):
        s, pt, pd = demo()
        pd.set_tool("polyline")
        pd.press(-0.2, -0.2)
        pd.press(0.2, -0.2)
        pd.press(5.0, 5.0)                                        # not on the canvas at all
        self.assertIn("outside", pd.message)
        pd.press(0.2, 0.2)
        pd.press(0.2, 0.2)                                        # a double click repeats a vertex
        pd.close_polyline = True
        pd.finish_polyline()
        self.assertEqual(len(pd.strokes), 1)
        self.assertEqual(pd.strokes[0].points[0], pd.strokes[0].points[-1])   # closed
        self.assertEqual(len(pd.strokes[0].points), 4 + 0)       # 3 vertices + the closing point

    def test_snap(self):
        s, pt, pd = demo()
        pd.snap = 0.05
        pd.set_tool("line")
        drag(pd, (-0.12, 0.0), (0.13, 0.0))
        np.testing.assert_allclose(pd.strokes[0].points, [(-0.10, 0.0), (0.15, 0.0)], atol=1e-9)

    def test_shape_list_editing(self):
        s, pt, pd = demo()
        pd.set_tool("line")
        for k in range(3):
            drag(pd, (-0.2, -0.1 + 0.1 * k), (0.2, -0.1 + 0.1 * k))
        self.assertEqual(len(pd.strokes), 3)
        pd.selected = 0
        pd.delete_selected()
        self.assertEqual(len(pd.strokes), 2)
        pd.undo_last()
        self.assertEqual(len(pd.strokes), 1)
        pd.clear()
        self.assertEqual((len(pd.strokes), pd.selected), (0, -1))


class TestBuildPath(unittest.TestCase):
    def test_rectangle_becomes_a_path_at_the_canvas_height(self):
        s, pt, pd = demo()
        pd.set_tool("rectangle")
        drag(pd, (-0.2, -0.1), (0.2, 0.1))
        path, msg = pd.build_path("Box")
        self.assertIsNotNone(path, msg)
        self.assertFalse(path.paint[0] or path.paint[-1])          # starts and ends with paint off
        self.assertAlmostEqual(path.painted_length(), 2 * (0.4 + 0.2), places=6)
        painted = np.array([p for p, on in zip(path.points, path.paint) if on])
        np.testing.assert_allclose(painted[:, 2], pd.placement.z)
        self.assertAlmostEqual(path.points[0][2], pd.placement.z + pd.placement.lift)

    def test_two_shapes_with_a_lifted_move_between(self):
        s, pt, pd = demo()
        pd.set_tool("line")
        drag(pd, (-0.3, 0.0), (-0.1, 0.0))
        pd.paint = False                                            # a dry stroke: moves but does not paint
        drag(pd, (0.1, 0.0), (0.3, 0.0))
        pd.paint = True
        path, msg = pd.build_path()
        self.assertIsNotNone(path, msg)
        self.assertAlmostEqual(path.painted_length(), 0.2, places=6)  # only the first line paints
        zs = [p[2] for p in path.points]
        self.assertAlmostEqual(max(zs), pd.placement.z + pd.placement.lift)

    def test_rotated_placement_rotates_the_path(self):
        s, pt, pd = demo()
        pd.placement.angle = 90.0
        pd.set_tool("line")
        drag(pd, (-0.2, 0.0), (0.2, 0.0))                           # along u = along world Y
        path, msg = pd.build_path()
        self.assertIsNotNone(path, msg)
        painted = np.array([p for p, on in zip(path.points, path.paint) if on])
        self.assertAlmostEqual(np.ptp(painted[:, 0]), 0.0, places=6)
        self.assertAlmostEqual(path.painted_length(), 0.4, places=6)
        self.assertAlmostEqual(np.ptp(painted[:, 1]), 0.4 - pdw.DRAW_STEP, places=6)   # first point is reached with paint off

    def test_placement_change_after_drawing_blocks_creation(self):
        s, pt, pd = demo()
        pd.set_tool("line")
        drag(pd, (-0.2, 0.0), (0.2, 0.0))
        pd.placement.cx = 3.0
        path, msg = pd.build_path()
        self.assertIsNone(path)
        self.assertIn("Shape 1", msg)
        ok, msg = pd.create("x")
        self.assertFalse(ok)
        self.assertIn("Cannot create", pt.status)

    def test_empty_drawing(self):
        s, pt, pd = demo()
        self.assertEqual(pd.build_path()[0], None)
        self.assertFalse(pd.create()[0])

    def test_create_adds_a_named_path_to_the_list(self):
        s, pt, pd = demo()
        n = len(pt.library.paths)
        pd.set_tool("star")
        drag(pd, (0.0, 0.0), (0.25, 0.0))
        ok, msg = pd.create("Star")
        self.assertTrue(ok, msg)
        ok, _ = pd.create("Star")                                   # same name again -> numbered
        self.assertEqual(pt.library.names()[n:], ["Star", "Star 2"])
        self.assertEqual(pt.library.current.name, "Star 2")
        ok, msg = pt.check_path(pt.library.current, pt.tip_position(s.scene))
        self.assertTrue(ok, msg)

    def test_every_tool_makes_a_playable_path(self):
        s, pt, pd = demo()
        for tool in ("line", "rectangle", "circle", "ellipse", "polygon", "star"):
            pd.clear()
            pd.set_tool(tool)
            drag(pd, (-0.1, -0.1), (0.15, 0.1))
            self.assertEqual(len(pd.strokes), 1, tool)
            ok, msg = pd.create(tool)
            self.assertTrue(ok, f"{tool}: {msg}")

    def test_preview_path_is_built_without_checks(self):
        s, pt, pd = demo()
        pd.set_tool("line")
        drag(pd, (-0.2, 0.0), (0.2, 0.0))
        pd.placement.cx = 3.0
        self.assertGreater(len(pd.preview_path()), 2)


class TestSimulatedDrawing(unittest.TestCase):
    def test_arm_paints_a_drawn_triangle(self):
        s, pt, pd = demo()
        pd.set_tool("polygon")
        pd.sides = 3
        drag(pd, (0.0, 0.0), (0.2, 0.0))                            # triangle around the canvas centre
        ok, msg = pd.create("Tri")
        self.assertTrue(ok, msg)
        pt.speed = 0.5
        s.play()
        ok, msg = pt.play(s.scene, s.world)
        self.assertTrue(ok, msg)
        for _ in range(60 * 25):
            s.update(1 / 60)
            if pt.player is None:
                break
        self.assertIsNone(pt.player)
        self.assertEqual(pt.status, "Finished")
        pts = np.array([p for st in pt.strokes for p in st.points])
        self.assertGreater(len(pts), 50)
        cx, cy = pd.placement.cx, pd.placement.cy
        self.assertAlmostEqual(pts[:, 0].max(), cx + 0.2, delta=0.03)          # the right-hand tip of the triangle
        self.assertAlmostEqual(pts[:, 0].min(), cx - 0.1, delta=0.03)          # the vertical left side


if __name__ == "__main__":
    unittest.main()
