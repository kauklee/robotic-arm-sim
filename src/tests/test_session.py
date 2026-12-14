import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.core import presets
from physics_sim.session import Session


class TestSession(unittest.TestCase):
    def test_every_demo_runs(self):
        for name in presets.DEMOS:
            s = Session()
            s.load_demo(name)
            s.play()
            for _ in range(90):
                s.update(1 / 60)
            for o in s.scene.all_objects():
                p = s.scene.world(o)[0]
                self.assertTrue(np.all(np.isfinite(p)), (name, o.name))
            s.reset()
            self.assertTrue(all(o.sim_pos is None for o in s.scene.all_objects()))

    def test_universal_joint_demo_keeps_pivot_and_locks_y(self):
        s = Session()
        s.load_demo("Universal joint (gimbal)")
        s.play()
        j = s.world.joints[0]
        worst_err, worst_y, swing = 0.0, 0.0, []
        for _ in range(60 * 5):
            s.update(1 / 60)
            worst_err = max(worst_err, j.anchor_error())
            ang = j.angles_deg()
            worst_y = max(worst_y, abs(ang[1]))
            swing.append(ang[0])
        self.assertLess(worst_err, 0.03)
        self.assertLess(worst_y, 2.5)
        self.assertGreater(max(swing) - min(swing), 30)

    def test_door_hinge_rotates_about_z(self):
        s = Session()
        s.load_demo("Hinge door")
        s.play()
        j = s.world.joints[0]
        for _ in range(60):
            s.update(1 / 60)
        self.assertLess(j.anchor_error(), 0.03)
        self.assertGreater(abs(j.angles_deg()[2]), 20)

    def test_edit_commands(self):
        s = Session()
        a = s.add("cube")
        b = s.add("sphere")
        s.selection = [a, b]
        g = s.group_selected()
        self.assertEqual(len(g.children), 2)
        s.duplicate_selected()
        self.assertEqual(len(s.scene.roots), 2)
        s.selection = [g]
        s.ungroup_selected()
        self.assertEqual(len(s.scene.roots), 3)
        s.delete_selected()
        self.assertEqual(len(s.scene.roots), 1)

    def test_constraint_helper_and_save(self):
        s = Session()
        a, b = s.add("cube"), s.add("sphere")
        s.selection = [a, b]
        e = s.add_pivot_constraint()
        self.assertEqual((e.constraint.object1, e.constraint.object2), (a.id, b.id))
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "t.json")
            s.save(p)
            s.load(p)
        con = [o for o in s.scene.all_objects() if o.constraint][0]
        names = {o.id: o.name for o in s.scene.all_objects()}
        self.assertEqual((names[con.constraint.object1], names[con.constraint.object2]), (a.name, b.name))


if __name__ == "__main__":
    unittest.main()
