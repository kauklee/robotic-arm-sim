import math
import os
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from physics_sim.core import presets
from physics_sim.core.mathutil import rot_x, rot_y, rot_z, quat_to_matrix
from physics_sim.core.physics import PhysicsWorld
from physics_sim.core.scene import ConstraintSettings, Scene
from physics_sim.session import Session

DEMO = "6-axis robot arm"
LINKS = ["Link 1 - Turret", "Link 2 - Lower arm", "Link 3 - Upper arm", "Link 4 - Forearm",
         "Link 5 - Wrist", "Link 6 - Tool (gripper)"]


def arm():
    s = Session()
    s.load_demo(DEMO)
    return s


def by_name(s):
    return {o.name: o for o in s.scene.all_objects()}


def link_pose(s, name):
    """(origin, 3x3 rotation) of a link as the simulation currently shows it."""
    p, q, _ = s.scene.world(by_name(s)[name])
    return np.array(p), quat_to_matrix(q)


def run(s, seconds, fps=60):
    for _ in range(int(seconds * fps)):
        s.update(1 / fps)


def signed_angle(a, b, axis):
    """Signed angle (deg) turning vector a into vector b about `axis` (right-hand rule)."""
    a, b, axis = (np.asarray(x, dtype=float) for x in (a, b, axis))
    return math.degrees(math.atan2(float(np.cross(a, b) @ axis), float(a @ b)))


class TestArmStructure(unittest.TestCase):
    def setUp(self):
        self.s = arm()
        self.objs = by_name(self.s)

    def test_parts_and_joint_names(self):
        self.assertEqual(self.objs["Base (Passive)"].body_type, "passive")
        for n in LINKS:
            self.assertEqual(self.objs[n].kind, "group")
            self.assertTrue(self.objs[n].rigid_body)
            self.assertEqual(self.objs[n].body_type, "active")
        joints = [o for o in self.s.scene.all_objects() if o.constraint]
        self.assertEqual(len(joints), 6)
        for k, j in enumerate(joints, start=1):
            self.assertTrue(j.name.startswith(f"Axis {k} - "), j.name)
        self.assertEqual([j.name.split(" - ")[1].split(" (")[0] for j in joints],
                         ["Base rotation", "Shoulder pitch", "Elbow pitch", "Wrist roll", "Wrist pitch", "Tool roll"])

    def test_uses_only_existing_primitives(self):
        kinds = {o.kind for o in self.s.scene.all_objects() if o.is_shape}
        self.assertTrue(kinds <= {"cube", "sphere", "cylinder", "plane", "cone", "torus"})
        self.assertTrue({"cube", "cylinder"} <= kinds)

    def test_chain_is_base_then_links_in_order(self):
        joints = [o for o in self.s.scene.all_objects() if o.constraint]
        chain = ["Base (Passive)"] + LINKS
        for k, j in enumerate(joints):
            c = j.constraint
            self.assertEqual(self.objs[chain[k]].id, c.object1)
            self.assertEqual(self.objs[chain[k + 1]].id, c.object2)

    def test_every_joint_is_a_one_axis_servo_hinge(self):
        for o in self.s.scene.all_objects():
            c = o.constraint
            if not c:
                continue
            self.assertEqual(c.type, "GENERIC")
            self.assertEqual(c.use_limit_lin, [True, True, True])              # no pulling apart
            self.assertEqual((c.lin_lower, c.lin_upper), ([0.0] * 3, [0.0] * 3))
            self.assertEqual(c.use_limit_ang[:2], [True, True])               # X and Y locked ...
            self.assertEqual((c.ang_lower[:2], c.ang_upper[:2]), ([0.0, 0.0], [0.0, 0.0]))
            self.assertEqual(c.use_drive_ang, [False, False, True])           # ... Z driven by a servo

    def test_roll_axes_are_unlimited_360(self):
        joints = {o.name.split(" - ")[0]: o.constraint for o in self.s.scene.all_objects() if o.constraint}
        self.assertFalse(joints["Axis 4"].use_limit_ang[2])
        self.assertFalse(joints["Axis 6"].use_limit_ang[2])
        for name in ("Axis 1", "Axis 2", "Axis 3", "Axis 5"):
            self.assertTrue(joints[name].use_limit_ang[2], name)

    def test_ready_pose_is_above_ground_and_collision_free_at_start(self):
        self.s.play()
        self.assertEqual(self.s.world.log, [])
        for n in LINKS:
            self.assertGreater(link_pose(self.s, n)[0][2], 0.2, n)

    def test_builds_with_other_poses(self):
        for pose in ((0, 0, 0, 0, 0, 0), (60, -20, 30, 90, -45, 120)):
            sc = Scene()
            joints = presets.robot_arm(sc, pose)
            self.assertEqual(len(joints), 6)
            w = PhysicsWorld(sc)
            self.assertEqual((len(w.bodies), len(w.joints)), (7, 6))
            for j in w.joints:                      # joints are created assembled, whatever the pose
                self.assertLess(j.anchor_error(), 1e-6)


class TestArmMotion(unittest.TestCase):
    def test_holds_still_against_gravity(self):
        s = arm()
        s.play()
        before = {n: link_pose(s, n)[0] for n in LINKS}
        run(s, 2.0)
        for j in s.world.joints:
            self.assertLess(abs(j.angles_deg()[2]), 1.0, j.name)
            self.assertLess(j.anchor_error(), 0.005, j.name)
        for n in LINKS:
            self.assertLess(np.linalg.norm(link_pose(s, n)[0] - before[n]), 0.02, n)

    def command(self, axis, deg, seconds=3.0):
        s = arm()
        s.play()
        before = {n: link_pose(s, n) for n in LINKS}
        s.world.joints[axis - 1].target[2] = deg
        run(s, seconds)
        return s, before

    def check_settled(self, s, axis, deg):
        j = s.world.joints[axis - 1]
        self.assertLess(abs(j.angles_deg()[2] - deg), 1.5, f"axis {axis} reached {j.angles_deg()[2]:.2f}")
        for k, other in enumerate(s.world.joints, start=1):
            self.assertLess(other.anchor_error(), 0.01, f"joint {k} came apart")
            self.assertLess(max(abs(other.angles_deg()[0]), abs(other.angles_deg()[1])), 1.0,
                            f"joint {k} locked axes drifted")
            if k != axis:
                self.assertLess(abs(other.angles_deg()[2]), 1.5, f"joint {k} moved while commanding {axis}")

    def test_axis1_base_rotation_swivels_whole_arm_about_vertical(self):
        s, before = self.command(1, 45)
        self.check_settled(s, 1, 45)
        for n in LINKS[1:]:
            p0, p1 = before[n][0], link_pose(s, n)[0]
            self.assertAlmostEqual(p1[2], p0[2], delta=0.01, msg=n)           # height unchanged
            self.assertAlmostEqual(math.hypot(*p1[:2]), math.hypot(*p0[:2]), delta=0.01, msg=n)
            turned = signed_angle([*p0[:2], 0], [*p1[:2], 0], [0, 0, 1]) if math.hypot(*p0[:2]) > 0.05 else 45
            self.assertAlmostEqual(turned, 45, delta=2.0, msg=n)

    def test_axis2_shoulder_pitch_swings_the_lower_arm_in_the_vertical_plane(self):
        s, before = self.command(2, 30)
        self.check_settled(s, 2, 30)
        j2, j3_0 = before["Link 2 - Lower arm"][0], before["Link 3 - Upper arm"][0]
        expected = j2 + rot_y(math.radians(30)) @ (j3_0 - j2)                 # about world Y, positive = forward
        self.assertLess(np.linalg.norm(link_pose(s, "Link 3 - Upper arm")[0] - expected), 0.03)
        self.assertGreater(link_pose(s, "Link 3 - Upper arm")[0][0], j3_0[0])  # moved forward (+X)
        self.assertAlmostEqual(link_pose(s, "Link 3 - Upper arm")[0][1], 0.0, delta=0.01)   # stays in XZ plane
        np.testing.assert_allclose(link_pose(s, "Link 1 - Turret")[0], before["Link 1 - Turret"][0], atol=0.01)

    def test_axis3_elbow_pitch_swings_the_upper_arm_and_forearm(self):
        s, before = self.command(3, -40)
        self.check_settled(s, 3, -40)
        j3, j4_0 = before["Link 3 - Upper arm"][0], before["Link 4 - Forearm"][0]
        expected = j3 + rot_y(math.radians(-40)) @ (j4_0 - j3)
        self.assertLess(np.linalg.norm(link_pose(s, "Link 4 - Forearm")[0] - expected), 0.03)
        np.testing.assert_allclose(link_pose(s, "Link 2 - Lower arm")[0], before["Link 2 - Lower arm"][0], atol=0.01)

    def test_axis4_wrist_roll_turns_about_the_forearm_axis(self):
        s, before = self.command(4, 70)
        self.check_settled(s, 4, 70)
        p0, R0 = before["Link 4 - Forearm"]
        p1, R1 = link_pose(s, "Link 4 - Forearm")
        axis = R0[:, 2]
        np.testing.assert_allclose(R1[:, 2], axis, atol=0.02)                  # the forearm axis itself does not move
        self.assertAlmostEqual(signed_angle(R0[:, 0], R1[:, 0], axis), 70, delta=2.0)
        np.testing.assert_allclose(p1, p0, atol=0.01)

    def test_axis5_wrist_pitch_tilts_the_wrist_up_and_down(self):
        s, before = self.command(5, -35)
        self.check_settled(s, 5, -35)
        j5, j6_0 = before["Link 5 - Wrist"][0], before["Link 6 - Tool (gripper)"][0]
        expected = j5 + rot_y(math.radians(-35)) @ (j6_0 - j5)
        self.assertLess(np.linalg.norm(link_pose(s, "Link 6 - Tool (gripper)")[0] - expected), 0.03)
        a0, a1 = before["Link 5 - Wrist"][1][:, 2], link_pose(s, "Link 5 - Wrist")[1][:, 2]
        self.assertAlmostEqual(signed_angle(a0, a1, [0, 1, 0]), -35, delta=2.0)

    def test_axis6_tool_roll_turns_the_gripper_without_moving_it(self):
        s, before = self.command(6, 120)
        self.check_settled(s, 6, 120)
        p0, R0 = before["Link 6 - Tool (gripper)"]
        p1, R1 = link_pose(s, "Link 6 - Tool (gripper)")
        np.testing.assert_allclose(R1[:, 2], R0[:, 2], atol=0.02)
        self.assertAlmostEqual(signed_angle(R0[:, 0], R1[:, 0], R0[:, 2]), 120, delta=2.0)
        np.testing.assert_allclose(p1, p0, atol=0.01)

    def test_tool_roll_goes_all_the_way_round(self):
        """No limit on axis 6: sweep +170, then -170 (a 340 degree swing through zero), then on past 180."""
        s = arm()
        s.play()
        j = s.world.joints[5]
        for target in (170, -170):
            j.target[2] = target
            run(s, 3.0)
            ang = j.angles_deg()[2]
            self.assertAlmostEqual(ang, target, delta=1.5)
        j.target[2] = 179.0
        run(s, 3.5)
        self.assertLess(abs(j.angles_deg()[2] - 179.0), 1.5)

    def test_joint_limits_stop_the_motion(self):
        s = arm()
        s.play()
        s.world.joints[1].target[2] = 150          # shoulder limit is +70 (forward)
        s.world.joints[4].target[2] = -170         # wrist pitch limit is -110
        run(s, 4.0)
        self.assertAlmostEqual(s.world.joints[1].angles_deg()[2], 70, delta=3.0)
        self.assertAlmostEqual(s.world.joints[4].angles_deg()[2], -110, delta=3.0)
        for j in s.world.joints:
            self.assertLess(j.anchor_error(), 0.02)

    def test_elbow_limit(self):
        s = arm()
        s.play()
        s.world.joints[2].target[2] = 150          # elbow limit is +60
        run(s, 4.0)
        self.assertAlmostEqual(s.world.joints[2].angles_deg()[2], 60, delta=3.0)
        s.world.joints[2].target[2] = -170         # and -110 the other way
        run(s, 6.0)
        self.assertAlmostEqual(s.world.joints[2].angles_deg()[2], -110, delta=3.0)

    def test_backward_limits(self):
        s = arm()
        s.play()
        s.world.joints[1].target[2] = -150         # shoulder limit is -100
        s.world.joints[0].target[2] = -175         # base swivel limit is -170
        run(s, 6.0)
        self.assertAlmostEqual(s.world.joints[1].angles_deg()[2], -100, delta=3.0)
        self.assertAlmostEqual(s.world.joints[0].angles_deg()[2], -170, delta=3.0)

    def test_arm_cannot_be_driven_through_the_floor(self):
        """Folding the arm down onto the floor stops it there (contact), it does not pass through."""
        s = arm()
        s.play()
        s.world.joints[1].target[2] = 70
        s.world.joints[2].target[2] = 60
        s.world.joints[4].target[2] = 80
        lowest = 9.0
        for _ in range(60 * 5):
            s.update(1 / 60)
            for b in s.world.bodies:
                if b.inv_mass > 0 and len(b.sph_r):
                    lowest = min(lowest, float((b.wc[:, 2] - b.sph_r).min()))
        self.assertGreater(lowest, -0.03)
        for j in s.world.joints:
            self.assertLess(j.anchor_error(), 0.02)

    def test_max_speed_is_respected(self):
        s = arm()
        s.play()
        j = s.world.joints[0]                      # axis 1 max speed is 90 deg/s
        j.target[2] = 120
        run(s, 0.5)
        self.assertLessEqual(j.angles_deg()[2], 90 * 0.5 + 5)
        self.assertGreater(j.angles_deg()[2], 20)

    def test_demo_motion_is_stable_for_a_long_run(self):
        s = arm()
        s.play()
        s.drive_demo = True
        worst_err, worst_lock, lowest, ranges = 0.0, 0.0, 99.0, [[1e9, -1e9] for _ in range(6)]
        for f in range(60 * 14):
            s.update(1 / 60)
            if f % 6 == 0:
                for k, j in enumerate(s.world.joints):
                    a = j.angles_deg()
                    worst_err = max(worst_err, j.anchor_error())
                    worst_lock = max(worst_lock, abs(a[0]), abs(a[1]))
                    ranges[k] = [min(ranges[k][0], a[2]), max(ranges[k][1], a[2])]
                lowest = min(lowest, link_pose(s, LINKS[5])[0][2])
        self.assertLess(worst_err, 0.02)
        self.assertLess(worst_lock, 2.0)
        self.assertGreater(lowest, 0.0)                                        # the tool never goes through the floor
        for k, (lo, hi) in enumerate(ranges):
            self.assertGreater(hi - lo, 30, f"axis {k + 1} barely moved in the demo")
        for o in s.scene.all_objects():
            self.assertTrue(np.all(np.isfinite(s.scene.world(o)[0])), o.name)

    def test_runs_in_real_time(self):
        import time
        s = arm()
        s.play()
        s.drive_demo = True
        t0 = time.perf_counter()
        run(s, 2.0)
        per_frame = (time.perf_counter() - t0) / 120
        self.assertLess(per_frame, 0.05, f"{per_frame * 1000:.0f} ms per frame")      # >= 20 fps on a slow machine


class TestServoDrive(unittest.TestCase):
    """The drive itself, on a single horizontal rod hinged at one end."""

    def build(self, torque, target=0.0, mass=2.0):
        sc = Scene()
        sc.ground_enabled = False
        anchor = sc.new_object("cube", "Anchor", position=(0, 0, 3), scale=[0.3, 0.3, 0.3])
        anchor.rigid_body, anchor.body_type = True, "passive"
        rod = sc.new_object("cylinder", "Rod", position=(1, 0, 3), rotation=[0, 90, 0], scale=[0.15, 0.15, 2.0])
        rod.rigid_body, rod.body_type, rod.mass = True, "active", mass
        pivot = sc.new_object("empty", "Pivot", position=(0, 0, 3), rotation=[-90, 0, 0])   # hinge axis = world Y
        cs = ConstraintSettings()
        cs.apply_preset("HINGE")
        cs.object1, cs.object2 = anchor.id, rod.id
        cs.use_drive_ang[2] = True
        cs.drive_target[2] = target
        cs.drive_max_torque[2] = torque
        pivot.constraint = cs
        return PhysicsWorld(sc)

    def run_world(self, w, seconds):
        angles = []
        for _ in range(int(seconds * 60)):
            w.step(1 / 60, 8, 10)
            angles.append(w.joints[0].angles_deg()[2])
        return angles

    def test_strong_servo_holds_a_horizontal_rod_against_gravity(self):
        angles = self.run_world(self.build(torque=500.0), 2.0)
        self.assertLess(max(abs(a) for a in angles), 2.0)

    def test_weak_servo_cannot_hold_it(self):
        angles = self.run_world(self.build(torque=3.0), 1.5)          # gravity torque is about 20 N*m
        self.assertGreater(max(abs(a) for a in angles), 30.0)

    def test_servo_drives_to_a_target_angle(self):
        for target in (35.0, -50.0):
            angles = self.run_world(self.build(torque=500.0, target=target), 3.0)
            self.assertAlmostEqual(angles[-1], target, delta=1.5)

    def test_no_drive_means_free_swing(self):
        w = self.build(torque=500.0)
        w.joints[0].cs.use_drive_ang[2] = False
        angles = self.run_world(w, 1.5)
        self.assertGreater(max(abs(a) for a in angles), 30.0)

    def test_data_roundtrip_and_old_files(self):
        c = ConstraintSettings()
        c.use_drive_ang = [True, False, True]
        c.drive_target = [10.0, 0.0, -20.0]
        c.drive_max_torque, c.drive_max_speed = [5.0, 6.0, 7.0], [11.0, 12.0, 13.0]
        d = ConstraintSettings.from_dict(c.to_dict())
        self.assertEqual((d.use_drive_ang, d.drive_target, d.drive_max_torque, d.drive_max_speed),
                         (c.use_drive_ang, c.drive_target, c.drive_max_torque, c.drive_max_speed))
        old = ConstraintSettings.from_dict({"type": "HINGE", "use_limit_lin": [True] * 3})   # a file from before drives
        self.assertEqual(old.use_drive_ang, [False, False, False])
        self.assertEqual(old.drive_max_torque, [100.0] * 3)

    def test_scene_file_roundtrip_keeps_the_arm_working(self):
        s = arm()
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "arm.physim.json")
            s.save(p)
            t = Session()
            t.load(p)
        joints = [o.constraint for o in t.scene.all_objects() if o.constraint]
        self.assertEqual([c.use_drive_ang for c in joints], [[False, False, True]] * 6)
        t.play()
        t.world.joints[1].target[2] = 20
        run(t, 2.0)
        self.assertAlmostEqual(t.world.joints[1].angles_deg()[2], 20, delta=1.5)


class TestSessionDrives(unittest.TestCase):
    def test_driven_axes_home_demo_and_reset(self):
        s = arm()
        self.assertEqual(s.driven_axes(), [])                                  # nothing until Play
        s.play()
        self.assertEqual(len(s.driven_axes()), 6)
        s.world.joints[2].target[2] = 33.0
        s.home_drives()
        self.assertEqual([j.target[2] for j in s.world.joints], [0.0] * 6)
        s.drive_demo = True
        run(s, 1.0)
        self.assertTrue(any(abs(j.target[2]) > 1.0 for j in s.world.joints))
        s.reset()
        self.assertFalse(s.drive_demo)
        s.play()
        self.assertEqual([j.target[2] for j in s.world.joints], [0.0] * 6)     # live targets are not saved in the scene

    def test_slider_changes_do_not_touch_the_scene_or_undo_history(self):
        s = arm()
        steps = len(s.undo_stack)
        s.play()
        s.world.joints[0].target[2] = 77.0
        run(s, 0.5)
        s.commit_history()
        s.reset()
        s.commit_history()
        self.assertEqual(len(s.undo_stack), steps)
        con = [o.constraint for o in s.scene.all_objects() if o.constraint][0]
        self.assertEqual(con.drive_target[2], 0.0)

    def test_demo_loads_solver_settings_and_others_get_defaults(self):
        s = Session()
        s.load_demo(DEMO)
        self.assertEqual((s.substeps, s.iterations), (6, 20))
        self.assertEqual(s.camera.distance, 7.5)                              # the arm frames itself
        np.testing.assert_allclose(s.camera.target, [0.3, 0.0, 1.5])
        s.load_demo("Hinge door")
        self.assertEqual((s.substeps, s.iterations), (8, 10))
        self.assertEqual(s.camera.distance, 12.0)                             # other examples keep the default

    def test_servo_edits_can_be_undone(self):
        s = arm()
        con = [o.constraint for o in s.scene.all_objects() if o.constraint][1]
        con.drive_target[2] = 25.0
        con.drive_max_torque[2] = 123.0
        s.commit_history()
        s.undo()
        con = [o.constraint for o in s.scene.all_objects() if o.constraint][1]
        self.assertEqual((con.drive_target[2], con.drive_max_torque[2]), (0.0, 700.0))


if __name__ == "__main__":
    unittest.main()
