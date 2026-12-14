import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.session import Session


def names(s):
    return [o.name for o in s.scene.all_objects()]


class TestHistory(unittest.TestCase):
    def setUp(self):
        self.s = Session()

    def test_nothing_to_undo_at_start(self):
        self.assertFalse(self.s.can_undo())
        self.assertIsNone(self.s.undo())
        self.assertIsNone(self.s.redo())

    def test_add_undo_redo_with_selection(self):
        s = self.s
        a = s.add("cube")
        s.commit_history()
        b = s.add("sphere")
        s.commit_history()
        self.assertEqual(len(s.undo_stack), 2)
        self.assertEqual(s.undo_label(), "Add sphere")
        self.assertEqual(s.undo(), "Add sphere")
        self.assertEqual(names(s), [a.name])
        self.assertEqual([o.name for o in s.selection], [a.name])    # selection from before the edit
        self.assertEqual(s.redo_label(), "Add sphere")
        s.redo()
        self.assertEqual(names(s), [a.name, b.name])
        self.assertEqual([o.name for o in s.selection], [b.name])
        s.undo()
        s.undo()
        self.assertEqual(names(s), [])
        self.assertFalse(s.can_undo())
        self.assertTrue(s.can_redo())

    def test_property_edits_are_steps(self):
        s = self.s
        o = s.add("cube")
        s.commit_history()
        o.position = np.array([3.0, 2.0, 1.0])                      # e.g. a Properties drag
        o.mass = 7.5
        s.commit_history()
        self.assertEqual(s.undo_label(), "Edit")
        s.undo()
        o = s.scene.all_objects().__next__()
        np.testing.assert_allclose(o.position, [0.0, 0.0, 0.5])
        self.assertEqual(o.mass, 1.0)
        s.redo()
        o = next(iter(s.scene.all_objects()))
        np.testing.assert_allclose(o.position, [3.0, 2.0, 1.0])
        self.assertEqual(o.mass, 7.5)

    def test_hold_makes_a_whole_drag_one_step(self):
        s = self.s
        o = s.add("cube")
        s.commit_history()
        s.note("Move")
        for k in range(1, 30):                                      # 29 frames of a drag
            o.position = np.array([k * 0.1, 0.0, 0.5])
            self.assertFalse(s.commit_history(hold=True))
        self.assertEqual(len(s.undo_stack), 1)
        self.assertTrue(s.commit_history(hold=False))               # mouse released
        self.assertEqual(len(s.undo_stack), 2)
        self.assertEqual(s.undo_label(), "Move")
        s.undo()
        np.testing.assert_allclose(next(iter(s.scene.all_objects())).position, [0, 0, 0.5])

    def test_unchanged_scene_makes_no_step(self):
        s = self.s
        s.add("cube")
        s.commit_history()
        n = len(s.undo_stack)
        for _ in range(10):
            self.assertFalse(s.commit_history())
        s.select(None)
        s.commit_history()
        self.assertEqual(len(s.undo_stack), n)                      # selection alone is not an edit

    def test_new_edit_clears_redo(self):
        s = self.s
        s.add("cube")
        s.commit_history()
        s.add("sphere")
        s.commit_history()
        s.undo()
        self.assertTrue(s.can_redo())
        s.add("cone")
        s.commit_history()
        self.assertFalse(s.can_redo())

    def test_undo_flushes_an_uncommitted_edit_first(self):
        s = self.s
        o = s.add("cube")
        s.commit_history()
        o.position = np.array([5.0, 0, 0.5])                        # edited this frame, not committed yet
        self.assertEqual(s.undo(), "Edit")                          # undoes that edit, not the add
        self.assertEqual(len(names(s)), 1)
        np.testing.assert_allclose(next(iter(s.scene.all_objects())).position, [0, 0, 0.5])

    def test_wheel_resize_coalesces(self):
        s = self.s
        o = s.add("cube")
        s.commit_history(now=0.0)
        for k, t in enumerate((10.0, 10.3, 10.6, 11.2)):            # gaps < 0.8 s each
            s.note("Resize", coalesce=True)
            o.scale = o.scale * 1.08
            s.commit_history(now=t)
        self.assertEqual(len(s.undo_stack), 2)                      # add + one merged resize
        s.note("Resize", coalesce=True)
        o.scale = o.scale * 1.08
        s.commit_history(now=20.0)                                  # long pause: a new step
        self.assertEqual(len(s.undo_stack), 3)
        s.undo()
        np.testing.assert_allclose(next(iter(s.scene.all_objects())).scale, 1.08 ** 4)
        s.undo()
        np.testing.assert_allclose(next(iter(s.scene.all_objects())).scale, 1.0)

    def test_history_limit(self):
        s = self.s
        o = s.add("cube")
        s.commit_history()
        for k in range(s.HISTORY_LIMIT + 25):
            o.position = np.array([k + 1.0, 0, 0])
            s.commit_history()
        self.assertEqual(len(s.undo_stack), s.HISTORY_LIMIT)

    def test_load_and_new_clear_history(self):
        s = self.s
        s.add("cube")
        s.commit_history()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.json")
            s.save(p)
            s.add("sphere")
            s.commit_history()
            s.load(p)
        self.assertFalse(s.can_undo())
        self.assertFalse(s.can_redo())
        s.add("cone")
        s.commit_history()
        s.new_scene()
        self.assertFalse(s.can_undo())
        s.load_demo("Hinge door")
        self.assertFalse(s.can_undo())


class TestStructuralUndo(unittest.TestCase):
    def test_delete_group_ungroup_duplicate_roundtrip(self):
        s = Session()
        a, b = s.add("cube"), s.add("sphere")
        s.commit_history()
        s.selection = [a, b]
        g = s.group_selected()
        s.commit_history()
        self.assertEqual(s.undo_label(), "Group")
        s.duplicate_selected()
        s.commit_history()
        self.assertEqual(len(s.scene.roots), 2)
        s.undo()
        self.assertEqual(len(s.scene.roots), 1)
        s.undo()                                                    # ungroups again
        self.assertEqual(len(s.scene.roots), 2)
        self.assertTrue(all(o.parent is None for o in s.scene.roots))
        s.redo()
        self.assertEqual(len(s.scene.roots), 1)
        self.assertEqual(len(s.scene.roots[0].children), 2)
        s.selection = [s.scene.roots[0]]
        s.delete_selected()
        s.commit_history()
        self.assertEqual(len(s.scene.roots), 0)
        s.undo()
        self.assertEqual(len(list(s.scene.all_objects())), 3)

    def test_ids_selection_and_constraints_survive_undo(self):
        s = Session()
        s.load_demo("Universal joint (gimbal)")
        ids = {o.name: o.id for o in s.scene.all_objects()}
        pivot = next(o for o in s.scene.all_objects() if o.constraint)
        anchor = s.scene.get(pivot.constraint.object1)
        arm = s.scene.get(pivot.constraint.object2)
        s.selection = [anchor]
        s.commit_history()                                          # a frame passes: selection is tracked
        s.delete_selected()
        s.commit_history()
        self.assertIsNone(next(o for o in s.scene.all_objects() if o.constraint).constraint.object1)
        s.undo()
        self.assertEqual({o.name: o.id for o in s.scene.all_objects()}, ids)     # same ids as before
        pivot = next(o for o in s.scene.all_objects() if o.constraint)
        self.assertEqual((pivot.constraint.object1, pivot.constraint.object2), (anchor.id, arm.id))
        self.assertEqual([o.id for o in s.selection], [anchor.id])
        # and the restored scene still simulates like the original
        s.play()
        for _ in range(60):
            s.update(1 / 60)
        self.assertLess(s.world.joints[0].anchor_error(), 0.05)

    def test_new_objects_never_reuse_ids_after_undo(self):
        s = Session()
        a = s.add("cube")
        s.commit_history()
        b = s.add("sphere")
        s.commit_history()
        s.undo()
        c = s.add("cone")
        s.commit_history()
        self.assertNotIn(c.id, (a.id, b.id))
        s.undo()
        s.redo()
        self.assertEqual(len({o.id for o in s.scene.all_objects()}), len(names(s)))

    def test_undo_while_simulating_returns_to_editing(self):
        s = Session()
        o = s.add("sphere")
        s.commit_history()
        o.rigid_body = True
        o.position = np.array([0.0, 0.0, 3.0])
        s.commit_history()
        s.play()
        for _ in range(30):
            s.update(1 / 60)
        self.assertTrue(s.has_world)
        s.undo()                                                    # leaves the simulation, undoes the edit
        self.assertFalse(s.has_world)
        o = next(iter(s.scene.all_objects()))
        self.assertFalse(o.rigid_body)
        self.assertEqual(s.scene.world(o)[0][2], 0.5)
        s.redo()
        o = next(iter(s.scene.all_objects()))
        self.assertTrue(o.rigid_body)
        self.assertEqual(s.scene.world(o)[0][2], 3.0)

    def test_gravity_and_ground_are_restored(self):
        s = Session()
        s.add("cube")
        s.commit_history()
        s.scene.gravity = np.array([0.0, 0.0, -1.62])
        s.scene.ground_enabled = False
        s.commit_history()
        s.undo()
        np.testing.assert_allclose(s.scene.gravity, [0, 0, -9.81])
        self.assertTrue(s.scene.ground_enabled)


if __name__ == "__main__":
    unittest.main()
