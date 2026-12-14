"""Ready-made demo scenes. `universal_joint` is the gimbal / pan-and-tilt mount recipe."""
from __future__ import annotations

import math

import numpy as np

from .mathutil import quat_from_axis_angle, quat_from_matrix, quat_to_euler_deg, quat_to_matrix, rot_x
from .scene import ConstraintSettings, Scene


def _passive(o):
    o.rigid_body, o.body_type = True, "passive"
    return o


def _active(o, mass=1.0):
    o.rigid_body, o.body_type, o.mass = True, "active", mass
    return o


def universal_joint(scene: Scene):
    """Anchor (passive) + swinging arm (active group) + Pivot empty with a Generic constraint.

    Linear X/Y/Z locked at 0; angular Y locked at 0; angular X and Z unlimited -> 2 rotation axes.
    """
    pivot = np.array([0.0, 0.0, 4.0])
    mount = scene.new_object("cube", "Anchor (Passive)", position=pivot + [0, 0, 0.3],
                             scale=[1.0, 1.0, 0.5], color=[0.6, 0.6, 0.62])
    _passive(mount)
    arm = scene.new_object("group", "Swinging Arm (Active)", position=pivot, rotation=[35.0, 0, 0])
    scene.new_object("cylinder", "Rod", position=[0, 0, -1.0], parent=arm,
                     scale=[0.25, 0.25, 2.0], color=[0.85, 0.7, 0.3]).mass = 1.0
    scene.new_object("cube", "Cross Bar", position=[0, 0, -0.25], parent=arm,
                     scale=[1.6, 0.14, 0.14], color=[0.9, 0.35, 0.3]).mass = 0.5
    scene.new_object("sphere", "Weight", position=[0, 0, -2.1], parent=arm,
                     scale=[0.9, 0.9, 0.9], color=[0.35, 0.6, 0.9]).mass = 3.0
    _active(arm)
    empty = scene.new_object("empty", "Pivot (Universal Joint)", position=pivot)
    cs = ConstraintSettings()
    cs.type = "GENERIC"
    cs.object1, cs.object2 = mount.id, arm.id
    cs.use_limit_lin = [True, True, True]                  # lock X, Y, Z movement
    cs.lin_lower, cs.lin_upper = [0.0] * 3, [0.0] * 3
    cs.use_limit_ang = [False, True, False]                # lock Y; X and Z rotate freely
    cs.ang_lower[1] = cs.ang_upper[1] = 0.0
    empty.constraint = cs
    return empty


def hinge_door(scene: Scene):
    post = _passive(scene.new_object("cube", "Post", position=[0, 0, 1.3], scale=[0.2, 0.2, 2.6],
                                     color=[0.5, 0.5, 0.55]))
    door = _active(scene.new_object("cube", "Door", position=[0.8, 0, 1.3], scale=[1.6, 0.08, 2.0],
                                    color=[0.75, 0.5, 0.3]), mass=4.0)
    door.initial_angular_velocity = np.array([0.0, 0.0, 150.0])
    hinge = scene.new_object("empty", "Hinge", position=[0, 0, 1.3])
    cs = ConstraintSettings()
    cs.object1, cs.object2 = post.id, door.id
    cs.apply_preset("HINGE")                               # rotates about the empty's Z axis
    hinge.constraint = cs


def box_stack(scene: Scene):
    for i in range(4):
        _active(scene.new_object("cube", f"Box {i + 1}", position=[0, 0, 0.5 + i * 1.02],
                                 color=[0.9 - 0.15 * i, 0.5, 0.3 + 0.15 * i]))
    ball = _active(scene.new_object("sphere", "Wrecking Ball", position=[-6, 0, 0.5],
                                    scale=[1.2, 1.2, 1.2], color=[0.3, 0.3, 0.35]), mass=8.0)
    ball.initial_velocity = np.array([9.0, 0, 0])


def forces_demo(scene: Scene):
    push = _active(scene.new_object("cube", "Pushed Box", position=[-4, -3, 0.5]), mass=2.0)
    push.force = np.array([14.0, 0, 0])
    spin = _active(scene.new_object("torus", "Spun Torus", position=[0, 0, 0.5]), mass=1.0)
    spin.torque = np.array([0.0, 0.0, 0.6])
    rocket = _active(scene.new_object("cone", "Rocket", position=[4, 3, 0.6], rotation=[8, 0, 0],
                                      color=[0.9, 0.4, 0.3]), mass=1.0)
    rocket.force, rocket.force_local = np.array([0.0, 0.0, 16.0]), True
    drum = _active(scene.new_object("cylinder", "Drum", position=[4, -3, 0.5],
                                    color=[0.4, 0.8, 0.5]), mass=1.0)
    drum.torque, drum.torque_local = np.array([0.0, 2.0, 0.0]), True


# ----------------------------------------------------------------------------------------------
# 6-axis robot arm
#
# Seven rigid bodies: a passive base and six active links, joined by six hinge joints. Each joint is an
# Empty carrying a Generic Rigid Body Constraint: linear X/Y/Z locked at 0, angular X and Y locked at 0,
# angular Z free (or limited) and driven by a servo. The Empty's Z axis is the hinge axis.
# Angles are relative to the ready pose the arm is built in, and the joint limits are relative too.

ROBOT_SCALE = 0.75
ROBOT_PEDESTAL = 0.6                                           # extra base height (m, before ROBOT_SCALE)
ROBOT_READY_POSE = (0.0, 25.0, 55.0, 0.0, 40.0, 0.0)          # degrees, axes 1..6
_I3 = np.eye(3)
_AXIS_Y = rot_x(-math.pi / 2)                                  # joint frame whose Z axis is world Y

# name, zero-pose position (metres, arm upright), joint frame, (lower, upper) limit or None, max torque, max speed
ROBOT_JOINTS = [
    ("Axis 1 - Base rotation (J1)", (0, 0, 0.30), _I3, (-170, 170), 300.0, 90.0),
    ("Axis 2 - Shoulder pitch (J2)", (0, 0, 1.00), _AXIS_Y, (-100, 70), 700.0, 70.0),
    ("Axis 3 - Elbow pitch (J3)", (0, 0, 2.10), _AXIS_Y, (-110, 60), 500.0, 90.0),
    ("Axis 4 - Wrist roll (J4)", (0, 0, 3.00), _I3, None, 150.0, 120.0),
    ("Axis 5 - Wrist pitch (J5)", (0, 0, 3.55), _AXIS_Y, (-110, 80), 120.0, 120.0),
    ("Axis 6 - Tool roll (J6)", (0, 0, 3.95), _I3, None, 60.0, 180.0),
]
_ORANGE, _GREY, _DARK = (0.95, 0.5, 0.12), (0.82, 0.83, 0.86), (0.22, 0.23, 0.27)
_Y90 = (90.0, 0.0, 0.0)                                       # turns a Z-axis cylinder to lie along Y
# per link: (shape kind, name, position, rotation deg, params, colour, mass kg), relative to the joint
ROBOT_LINKS = [
    ("Link 1 - Turret", [
        ("cylinder", "Column", (0, 0, 0.35), (0, 0, 0), dict(radius=0.40, height=0.70), _ORANGE, 6.0),
        ("cube", "Shoulder cheek L", (0, 0.32, 0.70), (0, 0, 0), dict(size=[0.30, 0.12, 0.45]), _DARK, 0.4),
        ("cube", "Shoulder cheek R", (0, -0.32, 0.70), (0, 0, 0), dict(size=[0.30, 0.12, 0.45]), _DARK, 0.4)]),
    ("Link 2 - Lower arm", [
        ("cylinder", "Shoulder hub", (0, 0, 0), _Y90, dict(radius=0.20, height=0.52), _DARK, 0.6),
        ("cylinder", "Lower arm", (0, 0, 0.55), (0, 0, 0), dict(radius=0.15, height=1.10), _GREY, 2.5),
        ("cube", "Elbow cheek L", (0, 0.28, 1.10), (0, 0, 0), dict(size=[0.26, 0.10, 0.34]), _DARK, 0.2),
        ("cube", "Elbow cheek R", (0, -0.28, 1.10), (0, 0, 0), dict(size=[0.26, 0.10, 0.34]), _DARK, 0.2)]),
    ("Link 3 - Upper arm", [
        ("cylinder", "Elbow hub", (0, 0, 0), _Y90, dict(radius=0.18, height=0.44), _DARK, 0.5),
        ("cylinder", "Upper arm", (0, 0, 0.45), (0, 0, 0), dict(radius=0.13, height=0.90), _ORANGE, 1.8),
        ("cylinder", "Roll bearing", (0, 0, 0.85), (0, 0, 0), dict(radius=0.16, height=0.10), _DARK, 0.3)]),
    ("Link 4 - Forearm", [
        ("cylinder", "Roll collar", (0, 0, 0.05), (0, 0, 0), dict(radius=0.15, height=0.10), _DARK, 0.3),
        ("cylinder", "Forearm", (0, 0, 0.275), (0, 0, 0), dict(radius=0.11, height=0.55), _GREY, 1.0),
        ("cube", "Wrist cheek L", (0, 0.20, 0.50), (0, 0, 0), dict(size=[0.20, 0.08, 0.25]), _DARK, 0.2),
        ("cube", "Wrist cheek R", (0, -0.20, 0.50), (0, 0, 0), dict(size=[0.20, 0.08, 0.25]), _DARK, 0.2)]),
    ("Link 5 - Wrist", [
        ("cylinder", "Wrist hub", (0, 0, 0), _Y90, dict(radius=0.10, height=0.32), _DARK, 0.3),
        ("cylinder", "Wrist body", (0, 0, 0.20), (0, 0, 0), dict(radius=0.085, height=0.40), _ORANGE, 0.6)]),
    ("Link 6 - Tool (gripper)", [
        ("cylinder", "Flange", (0, 0, 0.03), (0, 0, 0), dict(radius=0.12, height=0.06), _DARK, 0.2),
        ("cube", "Palm", (0, 0, 0.10), (0, 0, 0), dict(size=[0.26, 0.10, 0.08]), _GREY, 0.3),
        ("cube", "Finger A (long)", (0.10, 0, 0.25), (0, 0, 0), dict(size=[0.05, 0.07, 0.22]), _ORANGE, 0.1),
        ("cube", "Finger B (short)", (-0.10, 0, 0.22), (0, 0, 0), dict(size=[0.05, 0.07, 0.16]), _ORANGE, 0.08)]),
]


# --- painting example: the gripper is replaced by a paint nozzle, and a canvas lies in front of the arm
PEN_TIP_Z = 0.46                                   # nozzle tip distance from the tool-roll joint (unscaled)
ROBOT_NOZZLE_NAME = "Link 6 - Paint nozzle"
CANVAS_NAME = "Canvas (Passive)"
SQUARE_DEMO_NAME = "6-axis robot arm drawing a square on Z-axis"
_RED = (0.90, 0.20, 0.18)
ROBOT_NOZZLE_PARTS = [                             # same format as ROBOT_LINKS; the cone apex is the nozzle tip
    ("cylinder", "Flange", (0, 0, 0.03), (0, 0, 0), dict(radius=0.12, height=0.06), _DARK, 0.2),
    ("cylinder", "Nozzle body", (0, 0, 0.17), (0, 0, 0), dict(radius=0.07, height=0.22), _GREY, 0.4),
    ("cone", "Nozzle tip", (0, 0, 0.37), (0, 0, 0), dict(radius=0.05, height=0.18), _RED, 0.1)]
# the square is drawn at canvas top + hover (so the nozzle never touches the canvas); `lift` = approach height
SQUARE_DEMO = {"center": (1.2, 0.0), "side": 0.8, "hover": 0.03, "lift": 0.20,
               "canvas_center": (1.2, 0.0), "canvas_center_z": 0.03, "canvas_size": (1.3, 1.3, 0.06)}


def _T(pos, R):
    M = np.eye(4)
    M[:3, :3], M[:3, 3] = R, pos
    return M


def _euler(R):
    return np.array(quat_to_euler_deg(quat_from_matrix(R)))


def robot_arm(scene: Scene, pose=ROBOT_READY_POSE, tool_parts=None, tool_name=None):
    """Build the 6-axis arm in `pose` (degrees per axis). Returns the list of joint Empties.

    tool_parts / tool_name replace the gripper (link 6) with another tool."""
    S = ROBOT_SCALE
    base_h = (0.30 + ROBOT_PEDESTAL) * S                  # plinth + pedestal, so the arm can reach down without
    base = scene.new_object("cylinder", "Base (Passive)", position=[0, 0, base_h / 2], color=list(_DARK))   # touching the floor
    base.params["radius"], base.params["height"] = 0.55 * S, base_h
    _passive(base)

    G = _T(np.array([0.0, 0.0, ROBOT_PEDESTAL * S]), _I3)  # accumulated transform of everything beyond joint k
    parent_id, joints = base.id, []
    for k, (jname, pos, Rj, limit, torque, speed) in enumerate(ROBOT_JOINTS):
        J = _T(np.array(pos) * S, Rj)                     # joint frame in the upright zero pose
        frame = G @ J                                     # ... where it is in the posed arm
        Rz = _T(np.zeros(3), quat_to_matrix(quat_from_axis_angle([0, 0, 1], math.radians(pose[k]))))
        G = G @ J @ Rz @ np.linalg.inv(J)
        link_T = G @ _T(np.array(pos) * S, _I3)

        lname, parts = ROBOT_LINKS[k]
        if k == 5 and tool_parts is not None:
            lname, parts = tool_name or lname, tool_parts
        link = scene.new_object("group", lname, position=link_T[:3, 3], rotation=_euler(link_T[:3, :3]))
        for kind, sname, spos, srot, params, color, mass in parts:
            o = scene.new_object(kind, sname, position=np.array(spos) * S, rotation=list(srot), parent=link,
                                 color=list(color), mass=mass)
            for key, val in params.items():
                o.params[key] = [v * S for v in val] if isinstance(val, list) else val * S
        _active(link)
        link.angular_damping = 0.3                         # keeps the stiff chain calm

        cs = ConstraintSettings()
        cs.apply_preset("HINGE")                           # linear locked, angular X / Y locked, Z free
        cs.type = "GENERIC"                                # ... shown and editable as limits
        cs.object1, cs.object2 = parent_id, link.id
        if limit is not None:
            cs.use_limit_ang[2] = True
            cs.ang_lower[2], cs.ang_upper[2] = float(limit[0]), float(limit[1])
        cs.use_drive_ang[2] = True
        cs.drive_target[2] = 0.0
        cs.drive_max_torque[2], cs.drive_max_speed[2] = torque, speed
        empty = scene.new_object("empty", jname, position=frame[:3, 3], rotation=_euler(frame[:3, :3]))
        empty.constraint = cs
        joints.append(empty)
        parent_id = link.id
    return joints


def robot_arm_square(scene: Scene):
    """The arm with a paint nozzle, standing next to a canvas; Painter (core/arm_paint.py) drives it."""
    from .arm_paint import square_demo_pose
    d = SQUARE_DEMO
    canvas = scene.new_object("cube", CANVAS_NAME,
                              position=[d["canvas_center"][0], d["canvas_center"][1], d["canvas_center_z"]],
                              scale=list(d["canvas_size"]), color=[0.93, 0.92, 0.88])
    _passive(canvas)
    return robot_arm(scene, pose=square_demo_pose(), tool_parts=ROBOT_NOZZLE_PARTS, tool_name=ROBOT_NOZZLE_NAME)


DEMOS = {
    "Universal joint (gimbal)": universal_joint,
    "Hinge door": hinge_door,
    "Box stack + wrecking ball": box_stack,
    "Forces and torques": forces_demo,
    "6-axis robot arm": robot_arm,
    SQUARE_DEMO_NAME: robot_arm_square,
}

# Solver settings an example works best with (Session.load_demo applies them; others get the defaults).
DEMO_SETTINGS = {
    "6-axis robot arm": {"substeps": 6, "iterations": 20,
                         "camera": {"target": (0.3, 0.0, 1.5), "distance": 7.5, "yaw": -55.0, "pitch": 20.0}},
    SQUARE_DEMO_NAME: {"substeps": 6, "iterations": 20,
                       "camera": {"target": (0.9, 0.0, 0.6), "distance": 6.0, "yaw": -50.0, "pitch": 32.0}},
}
