"""Small numpy helpers: quaternions (w, x, y, z), 3x3 rotations, 4x4 matrices.

World convention: right-handed, Z up (like Blender). Euler angles are XYZ:
R = Rx(a) @ Ry(b) @ Rz(c).
"""
from __future__ import annotations

import math

import numpy as np


def vec(x=0.0, y=0.0, z=0.0) -> np.ndarray:
    return np.array([x, y, z], dtype=float)


def normalize(v, eps=1e-12):
    v = np.asarray(v, dtype=float)
    n = float(np.linalg.norm(v))
    return v / n if n > eps else np.zeros_like(v)


def quat_identity() -> np.ndarray:
    return np.array([1.0, 0.0, 0.0, 0.0])


def quat_mul(a, b) -> np.ndarray:
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return np.array([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ])


def quat_conj(q) -> np.ndarray:
    return np.array([q[0], -q[1], -q[2], -q[3]])


def quat_normalize(q) -> np.ndarray:
    q = np.asarray(q, dtype=float)
    n = float(np.linalg.norm(q))
    return q / n if n > 1e-12 else quat_identity()


def quat_from_axis_angle(axis, angle) -> np.ndarray:
    axis = normalize(axis)
    if not axis.any():
        return quat_identity()
    s = math.sin(angle * 0.5)
    return np.array([math.cos(angle * 0.5), axis[0] * s, axis[1] * s, axis[2] * s])


def quat_to_matrix(q) -> np.ndarray:
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ])


def quat_from_matrix(R) -> np.ndarray:
    t = R[0, 0] + R[1, 1] + R[2, 2]
    if t > 0:
        s = math.sqrt(t + 1.0) * 2
        q = [s / 4, (R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s]
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        q = [(R[2, 1] - R[1, 2]) / s, s / 4, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s]
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        q = [(R[0, 2] - R[2, 0]) / s, (R[0, 1] + R[1, 0]) / s, s / 4, (R[1, 2] + R[2, 1]) / s]
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        q = [(R[1, 0] - R[0, 1]) / s, (R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, s / 4]
    return quat_normalize(np.array(q))


def quat_rotate(q, v) -> np.ndarray:
    return quat_to_matrix(q) @ np.asarray(v, dtype=float)


def quat_integrate(q, w, dt) -> np.ndarray:
    """Advance orientation q by world-frame angular velocity w over dt."""
    ang = float(np.linalg.norm(w)) * dt
    if ang < 1e-12:
        return q
    return quat_normalize(quat_mul(quat_from_axis_angle(w, ang), q))


def cross_matrix(v) -> np.ndarray:
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=float)


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def euler_to_matrix(a, b, c) -> np.ndarray:
    return rot_x(a) @ rot_y(b) @ rot_z(c)


def matrix_to_euler(R) -> tuple[float, float, float]:
    """Inverse of euler_to_matrix. b is limited to [-pi/2, pi/2]."""
    sy = max(-1.0, min(1.0, float(R[0, 2])))
    b = math.asin(sy)
    if abs(sy) < 0.999999:
        a = math.atan2(-R[1, 2], R[2, 2])
        c = math.atan2(-R[0, 1], R[0, 0])
    else:
        a = math.atan2(R[2, 1], R[1, 1])
        c = 0.0
    return a, b, c


def quat_from_euler_deg(rot) -> np.ndarray:
    r = [math.radians(float(x)) for x in rot]
    return quat_from_matrix(euler_to_matrix(*r))


def quat_to_euler_deg(q) -> list[float]:
    return [math.degrees(x) for x in matrix_to_euler(quat_to_matrix(q))]


# ---- 4x4 matrices for rendering (row-vector math is avoided: column vectors) ----

def trs_matrix(pos, quat, scale) -> np.ndarray:
    M = np.eye(4)
    M[:3, :3] = quat_to_matrix(quat) * np.asarray(scale, dtype=float)[None, :]
    M[:3, 3] = pos
    return M


def perspective(fov_y_deg, aspect, near, far) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fov_y_deg) * 0.5)
    M = np.zeros((4, 4))
    M[0, 0] = f / max(aspect, 1e-6)
    M[1, 1] = f
    M[2, 2] = (far + near) / (near - far)
    M[2, 3] = 2 * far * near / (near - far)
    M[3, 2] = -1.0
    return M


def look_at(eye, target, up) -> np.ndarray:
    f = normalize(np.asarray(target, dtype=float) - eye)
    s = normalize(np.cross(f, up))
    u = np.cross(s, f)
    M = np.eye(4)
    M[0, :3], M[1, :3], M[2, :3] = s, u, -f
    M[:3, 3] = -M[:3, :3] @ eye
    return M
