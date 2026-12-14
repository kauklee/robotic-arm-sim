"""Robot arm painting: kinematics, tool paths + path files, the player, and a short physics run."""
import json
import math
import os
import tempfile
import unittest

import numpy as np

from physics_sim.core import arm_paint as ap
from physics_sim.core import presets
from physics_sim.core.scene import Scene
from physics_sim.session import Session


def demo_session():
    s = Session()
    s.load_demo(presets.SQUARE_DEMO_NAME)
    return s


class TestKinematics(unittest.TestCase):
    def setUp(self):
        self.kin = ap.ArmKinematics()

    def test_ik_fk_round_trip(self):
        for p in ([1.2, 0.0, 0.1], [0.8, -0.4, 0.1], [1.6, 0.4, 0.3], [0.0, 1.0, 0.5], [-1.0, 0.5, 0.2]):
            ang = self.kin.ik(p)
            self.assertIsNotNone(ang, p)
            np.testing.assert_allclose(self.kin.fk(ang), p, atol=1e-9)
            self.assertAlmostEqual(ang[1] + ang[2] + ang[4], 180.0, places=6)      # nozzle straight down

    def test_out_of_reach(self):
        self.assertIsNone(self.kin.ik([3.0, 0.0, 0.1]))          # too far
        self.assertIsNone(self.kin.ik([0.0, 0.0, 1.2 - self.kin.L3]))   # inside the arm's own reach hole

    def test_fk_matches_the_built_arm(self):
        """The maths agrees with the real scene geometry for another pose."""
        pose = [20, 10, 90, 0, 80, 0]
        sc = Scene()
        presets.robot_arm(sc, pose=pose, tool_parts=presets.ROBOT_NOZZLE_PARTS, tool_name=presets.ROBOT_NOZZLE_NAME)
        painter = ap.Painter(ap.square_demo_setup())
        np.testing.assert_allclose(painter.tip_position(sc), self.kin.fk(pose), atol=1e-6)

    def test_demo_starts_above_the_square_corner(self):
        s = demo_session()
        d = presets.SQUARE_DEMO
        h = d["side"] / 2
        want = [d["center"][0] - h, d["center"][1] - h, 0.06 + d["hover"] + d["lift"]]
        np.testing.assert_allclose(s.painter.tip_position(s.scene), want, atol=2e-3)

    def test_square_stays_inside_joint_limits(self):
        s = demo_session()
        path = s.painter.make_square(s.scene)
        ok, msg = s.painter.check_path(path, s.painter.tip_position(s.scene))
        self.assertTrue(ok, msg)

    def test_unreachable_path_is_refused(self):
        s = demo_session()
        far = ap.ToolPath("far", [[3.0, 0, 0.3], [3.2, 0, 0.3]], [False, True])
        ok, msg = s.painter.check_path(far, s.painter.tip_position(s.scene))
        self.assertFalse(ok)
        self.assertIn("reach", msg)


class TestPaths(unittest.TestCase):
    def test_square_path_shape(self):
        p = ap.square_path((1.0, 0.0), 0.8, 0.1, lift=0.2)
        self.assertFalse(p.paint[0])
        self.assertFalse(p.paint[-1])
        self.assertAlmostEqual(p.painted_length(), 3.2, places=6)
        painted = np.array([q for q, on in zip(p.points, p.paint) if on])
        self.assertTrue(np.allclose(painted[:, 2], 0.1))                        # constant height
        self.assertAlmostEqual(painted[:, 0].min(), 0.6, places=6)
        self.assertAlmostEqual(painted[:, 0].max(), 1.4, places=6)

    def test_names_unique_and_rename_rules(self):
        lib = ap.PathLibrary()
        a = lib.add(ap.ToolPath("Square", [[0, 0, 0], [1, 0, 0]], [False, True]))
        b = lib.add(ap.ToolPath("Square", [[0, 0, 0], [0, 1, 0]], [False, True]))
        self.assertEqual((a.name, b.name), ("Square", "Square 2"))
        self.assertFalse(lib.rename(1, "  ")[0])
        self.assertFalse(lib.rename(1, "square")[0])                           # clash ignoring case
        self.assertTrue(lib.rename(1, "Triangle")[0])
        self.assertTrue(lib.rename(1, "TRIANGLE")[0])                          # own name, other case
        self.assertEqual(lib.names(), ["Square", "TRIANGLE"])

    def test_save_and_retrieve_one_path_per_file(self):
        lib = ap.PathLibrary()
        lib.add(ap.square_path((1.0, 0.0), 0.5, 0.1, name="My square"))
        lib.add(ap.ToolPath("Line", [[0.9, 0, 0.1], [1.1, 0, 0.1]], [False, True], note="a note"))
        with tempfile.TemporaryDirectory() as d:
            sq_file, line_file = os.path.join(d, "sq" + ap.PATH_EXT), os.path.join(d, "line" + ap.PATH_EXT)
            self.assertEqual(lib.save_file(sq_file, 0).name, "My square")
            lib.selected = 1
            self.assertEqual(lib.save_file(line_file).name, "Line")               # default: the selected path
            self.assertEqual(sorted(os.listdir(d)), ["line.path.json", "sq.path.json"])   # no .tmp left behind
            with open(sq_file) as f:                                               # exactly one path in the file
                data = json.load(f)
            self.assertIn("path", data)
            self.assertNotIn("paths", data)
            other = ap.PathLibrary()
            a = other.load_file(sq_file)
            b = other.load_file(line_file)
            self.assertEqual((a.name, b.name), ("My square", "Line"))
            self.assertEqual(other.selected, 1)                                    # the one just loaded
            for mine, theirs in zip(lib.paths, other.paths):
                self.assertEqual(len(mine), len(theirs))
                np.testing.assert_allclose(np.array(mine.points), np.array(theirs.points), atol=1e-5)
                self.assertEqual(mine.paint, theirs.paint)
            self.assertEqual(other.paths[1].note, "a note")
            again = other.load_file(line_file)                                     # name clash -> renamed, not lost
            self.assertEqual(again.name, "Line 2")
            self.assertEqual(other.names(), ["My square", "Line", "Line 2"])

    def test_save_needs_a_usable_path(self):
        lib = ap.PathLibrary()
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(ValueError):
                lib.save_file(os.path.join(d, "x.path.json"))                      # nothing selected
            lib.add(ap.ToolPath("dot", [[0, 0, 0]], [False]))
            with self.assertRaises(ValueError):
                lib.save_file(os.path.join(d, "x.path.json"))                      # a single point is not a path
            self.assertEqual(os.listdir(d), [])

    def test_old_and_multi_path_files(self):
        with tempfile.TemporaryDirectory() as d:
            def write(name, data):
                f = os.path.join(d, name)
                with open(f, "w") as fh:
                    json.dump(data, fh)
                return f
            one = {"name": "A", "points": [[0, 0, 0, 0], [1, 0, 0, 1]]}
            two = {"name": "B", "points": [[0, 0, 0, 0], [0, 1, 0, 1]]}
            old = write("old.json", {"format": ap.PATH_FORMAT, "version": 1, "paths": [one]})
            self.assertEqual(ap.PathLibrary.read_file(old).name, "A")             # first-version file with one path
            many = write("many.json", {"format": ap.PATH_FORMAT, "version": 1, "paths": [one, two]})
            lib = ap.PathLibrary()
            with self.assertRaises(ValueError) as cm:
                lib.load_file(many)
            self.assertIn("2 paths", str(cm.exception))
            self.assertEqual(lib.paths, [])                                        # nothing half-loaded

    def test_bad_path_files_give_readable_errors(self):
        with tempfile.TemporaryDirectory() as d:
            head = {"format": ap.PATH_FORMAT, "version": ap.PATH_VERSION}
            bad = {"text": "not json at all", "scene": json.dumps({"objects": []}),
                   "empty": json.dumps({**head, "paths": []}),
                   "nopath": json.dumps(head),
                   "point": json.dumps({**head, "path": {"name": "x", "points": [[1, 2]]}}),
                   "nan": json.dumps({**head, "path": {"name": "x", "points": [[1, 2, float("nan"), 0]]}}),
                   "newer": json.dumps({"format": ap.PATH_FORMAT, "version": 99, "path": {"name": "x", "points": []}})}
            for name, text in bad.items():
                f = os.path.join(d, name + ".json")
                with open(f, "w") as fh:
                    fh.write(text)
                with self.assertRaises(ValueError, msg=name):
                    ap.PathLibrary().load_file(f)
            with self.assertRaises(OSError):
                ap.PathLibrary().load_file(os.path.join(d, "missing.json"))
            self.assertEqual(ap.PathLibrary().paths, [])

    def test_make_square_accepts_a_name(self):
        s = demo_session()
        a = s.painter.make_square(s.scene, "  Big one ")
        b = s.painter.make_square(s.scene, "Big one")
        c = s.painter.make_square(s.scene)
        self.assertEqual((a.name, b.name), ("Big one", "Big one 2"))
        self.assertTrue(c.name.startswith("Square"))

    def test_file_name_for(self):
        self.assertEqual(ap.file_name_for("Square 0.80 m"), "Square 0.80 m" + ap.PATH_EXT)
        self.assertNotIn("/", ap.file_name_for("a/b:c"))

    def test_player_waits_for_a_lagging_tool(self):
        path = ap.ToolPath("p", [[0, 0, 0], [1, 0, 0]], [False, True])
        pl = ap.PathPlayer(path, [0, 0, 0], speed=1.0, lag_limit=0.05)
        _, _, done = pl.advance(0.1, [0, 0, 0])
        self.assertFalse(done)
        s = pl.s
        pl.advance(0.1, [5, 5, 5])                                              # tool far away: target holds
        self.assertEqual(pl.s, s)
        for _ in range(20):
            pt, on, done = pl.advance(0.1, pl.at(pl.s)[0])
        self.assertTrue(done)
        self.assertTrue(on)
        np.testing.assert_allclose(pt, [1, 0, 0])

    def test_approach_leg_never_paints(self):
        path = ap.ToolPath("p", [[1, 0, 0], [2, 0, 0]], [True, True])
        pl = ap.PathPlayer(path, [0, 0, 0])
        self.assertFalse(pl.at(0.5)[1])                                         # on the way to the first point
        self.assertTrue(pl.at(1.5)[1])


class TestPainting(unittest.TestCase):
    def test_paint_only_when_on_and_in_reach(self):
        s = demo_session()
        pt = s.painter
        top = pt.canvas_top(s.scene)
        tip = np.array([1.2, 0.0, top + 0.03])
        pt.paint_on = False
        pt._paint(s.scene, tip)
        self.assertEqual(pt.stroke_count(), 0)                                  # switch off: nothing
        pt.paint_on = True
        pt._paint(s.scene, tip)
        self.assertEqual(pt.stroke_count(), 1)
        pt._paint(s.scene, tip + [0, 0, 0.5])                                   # too high: no paint, stroke ends
        n = sum(len(x.points) for x in pt.strokes)
        pt._paint(s.scene, np.array([5.0, 0.0, top + 0.03]))                    # off the canvas
        self.assertEqual(sum(len(x.points) for x in pt.strokes), n)
        pt._paint(s.scene, tip + [0.1, 0, 0])
        self.assertEqual(pt.stroke_count(), 2)                                  # a new stroke after the gap
        pt.clear_paint()
        self.assertEqual(pt.stroke_count(), 0)

    def test_scene_file_keeps_the_painter(self):
        s = demo_session()
        with tempfile.TemporaryDirectory() as d:
            f = os.path.join(d, "arm.physim.json")
            s.save(f)
            s2 = Session()
            s2.load(f)
            self.assertIsNotNone(s2.painter)
            self.assertEqual(s2.painter.pose0, s.painter.pose0)
            s2.new_scene()
            self.assertIsNone(s2.painter)
            plain = Session()
            plain.load_demo("Hinge door")
            self.assertIsNone(plain.painter)

    def test_other_demos_have_no_painter(self):
        s = Session()
        s.load_demo("6-axis robot arm")
        self.assertIsNone(s.painter)

    def test_play_needs_a_path_and_a_world(self):
        s = demo_session()
        ok, msg = s.painter.play(s.scene, None)
        self.assertFalse(ok)
        s.painter.library.paths.clear()                                         # the example starts with one square
        s.painter.library.selected = -1
        self.assertFalse(s.paint_play())                                        # no path -> nothing to play
        self.assertIsNone(s.painter.player)


class TestSimulation(unittest.TestCase):
    """A real (small, fast) physics run: the arm paints a square, and the tip path is recorded."""

    def test_arm_paints_the_square_and_records_it(self):
        s = demo_session()
        pt = s.painter
        pt.square.update(side=0.4)
        pt.speed = 0.5
        pt.make_square(s.scene)
        s.play()
        ok, msg = pt.play(s.scene, s.world)
        self.assertTrue(ok, msg)
        pt.start_recording("trace")
        for _ in range(60 * 20):
            s.update(1 / 60)
            if pt.player is None:
                break
        self.assertIsNone(pt.player, "the path did not finish in 20 s")
        self.assertEqual(pt.status, "Finished")
        self.assertFalse(pt.paint_on)
        rec = pt.stop_recording()
        self.assertIsNotNone(rec)
        self.assertEqual(rec.name, "trace")
        self.assertGreater(rec.painted_length(), 1.4)                           # ~1.6 m of the side is painted
        pts = np.array([p for st in pt.strokes for p in st.points])
        self.assertGreater(len(pts), 100)
        x0, x1, y0, y1 = 1.0, 1.4, -0.2, 0.2
        def off(p):
            x, y = p[0], p[1]
            cands = []
            if y0 - 0.01 <= y <= y1 + 0.01:
                cands += [abs(x - x0), abs(x - x1)]
            if x0 - 0.01 <= x <= x1 + 0.01:
                cands += [abs(y - y0), abs(y - y1)]
            return min(cands) if cands else 9.0
        err = np.array([off(p) for p in pts])
        self.assertLess(err.mean(), 0.01)                                       # mean within 1 cm of the outline
        self.assertLess(err.max(), 0.03)
        self.assertAlmostEqual(pts[:, 0].min(), x0, delta=0.03)
        self.assertAlmostEqual(pts[:, 0].max(), x1, delta=0.03)
        # the recording can be played again and is a valid path
        ok, msg = pt.check_path(rec, pt.tip_position(s.scene))
        self.assertTrue(ok, msg)


if __name__ == "__main__":
    unittest.main()
