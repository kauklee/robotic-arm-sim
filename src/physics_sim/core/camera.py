"""Orbit camera (Z up) and screen <-> world helpers. No GL or GUI imports."""
from __future__ import annotations

import math

import numpy as np

from .mathutil import look_at, normalize, perspective


class OrbitCamera:
    def __init__(self):
        self.target = np.array([0.0, 0.0, 1.0])
        self.distance = 12.0
        self.yaw = -50.0          # degrees around Z
        self.pitch = 28.0         # degrees above the horizon
        self.fov = 50.0

    def eye(self):
        yaw, pitch = math.radians(self.yaw), math.radians(self.pitch)
        d = np.array([math.cos(pitch) * math.cos(yaw), math.cos(pitch) * math.sin(yaw), math.sin(pitch)])
        return self.target + d * self.distance

    def view(self):
        return look_at(self.eye(), self.target, np.array([0.0, 0.0, 1.0]))

    def proj(self, aspect):
        return perspective(self.fov, aspect, 0.05, 500.0)

    def orbit(self, dx_px, dy_px, speed=0.4):
        self.yaw -= dx_px * speed
        self.pitch = max(-89.0, min(89.0, self.pitch + dy_px * speed))

    def zoom(self, wheel):
        self.distance = max(0.5, min(200.0, self.distance * (0.9 ** wheel)))

    def pan(self, dx_px, dy_px, viewport_h):
        eye = self.eye()
        fwd = normalize(self.target - eye)
        right = normalize(np.cross(fwd, [0, 0, 1.0]))
        up = np.cross(right, fwd)
        k = 2 * self.distance * math.tan(math.radians(self.fov) / 2) / max(viewport_h, 1)
        self.target = self.target - right * dx_px * k + up * dy_px * k

    def ray(self, px, py, width, height):
        """World-space ray (origin, direction) through pixel (px, py), origin top-left."""
        x = 2.0 * px / width - 1.0
        y = 1.0 - 2.0 * py / height
        inv = np.linalg.inv(self.proj(width / height) @ self.view())
        a = inv @ np.array([x, y, -1.0, 1.0])
        b = inv @ np.array([x, y, 1.0, 1.0])
        a, b = a[:3] / a[3], b[:3] / b[3]
        return a, normalize(b - a)

    def project(self, p, width, height):
        """World point -> (px, py, visible). Origin top-left."""
        c = self.proj(width / height) @ self.view() @ np.array([p[0], p[1], p[2], 1.0])
        if c[3] <= 1e-6:
            return 0.0, 0.0, False
        return (c[0] / c[3] * 0.5 + 0.5) * width, (1 - (c[1] / c[3] * 0.5 + 0.5)) * height, True

    def project_many(self, points, width, height):
        """Many world points -> (xy (N,2) pixels, origin top-left; visible mask (N,))."""
        P = np.asarray(points, dtype=float).reshape(-1, 3)
        M = self.proj(width / height) @ self.view()
        c = np.hstack([P, np.ones((len(P), 1))]) @ M.T
        ok = c[:, 3] > 1e-6
        w = np.where(ok, c[:, 3], 1.0)
        xy = np.stack([(c[:, 0] / w * 0.5 + 0.5) * width, (1 - (c[:, 1] / w * 0.5 + 0.5)) * height], axis=1)
        return xy, ok


def ray_plane(origin, direction, plane_z):
    """Intersection of a ray with the horizontal plane z = plane_z (or None)."""
    if abs(direction[2]) < 1e-9:
        return None
    t = (plane_z - origin[2]) / direction[2]
    return origin + direction * t if t > 0 else None
