"""Draws a natural-ish 3D arena (grass ground, scattered bushes, food/water,
threat) and a procedural multi-part fly mesh (head/eyes/antennae/thorax/
abdomen/wings/legs) driven by FlyBody state, including a landed/resting pose."""
import math

import numpy as np
from OpenGL.GL import (
    GL_LINES,
    GL_QUADS,
    GL_TRIANGLE_FAN,
    GL_TRIANGLE_STRIP,
    glBegin,
    glColor3f,
    glColor4f,
    glEnd,
    glNormal3f,
    glPopMatrix,
    glPushMatrix,
    glRotatef,
    glTranslatef,
    glVertex3f,
)

from fly_physics import ARENA_HALF

FOOD_COLOR = (0.35, 0.9, 0.25)
WATER_COLOR = (0.25, 0.55, 0.95)
THREAT_COLOR = (0.9, 0.15, 0.1)
GROUND_COLOR = (0.16, 0.34, 0.14)
GROUND_LINE_COLOR = (0.22, 0.42, 0.18)
BUSH_COLOR = (0.14, 0.30, 0.12)
ROCK_COLOR = (0.35, 0.34, 0.32)
HEAD_COLOR = (0.12, 0.11, 0.10)
EYE_COLOR = (0.5, 0.08, 0.09)
THORAX_COLOR = (0.20, 0.18, 0.17)
ABDOMEN_COLOR = (0.55, 0.38, 0.18)
WING_COLOR = (0.88, 0.90, 0.97, 0.35)
WING_VEIN_COLOR = (0.55, 0.55, 0.6, 0.6)
HALTERE_COLOR = (0.35, 0.28, 0.20)
LEG_COLOR = (0.08, 0.07, 0.06)

_PROP_RNG = np.random.default_rng(7)
GROUND_HALF = ARENA_HALF + 6.0
_BUSHES = [
    (
        _PROP_RNG.uniform(-1, 1) * GROUND_HALF * _PROP_RNG.uniform(0.55, 0.98),
        _PROP_RNG.uniform(-1, 1) * GROUND_HALF * _PROP_RNG.uniform(0.55, 0.98),
        _PROP_RNG.uniform(0.35, 0.85),
        _PROP_RNG.uniform(0.4, 0.8),
    )
    for _ in range(16)
]
_ROCKS = [
    (
        _PROP_RNG.uniform(-1, 1) * GROUND_HALF * _PROP_RNG.uniform(0.5, 0.95),
        _PROP_RNG.uniform(-1, 1) * GROUND_HALF * _PROP_RNG.uniform(0.5, 0.95),
        _PROP_RNG.uniform(0.1, 0.22),
    )
    for _ in range(10)
]


def draw_ground(half_extent=GROUND_HALF, step=1.0):
    glColor3f(*GROUND_COLOR)
    glBegin(GL_QUADS)
    glNormal3f(0, 1, 0)
    glVertex3f(-half_extent, 0.0, -half_extent)
    glVertex3f(half_extent, 0.0, -half_extent)
    glVertex3f(half_extent, 0.0, half_extent)
    glVertex3f(-half_extent, 0.0, half_extent)
    glEnd()

    glColor3f(*GROUND_LINE_COLOR)
    inner = ARENA_HALF
    glBegin(GL_LINES)
    x = -inner
    while x <= inner + 1e-6:
        glVertex3f(x, 0.005, -inner)
        glVertex3f(x, 0.005, inner)
        x += step
    z = -inner
    while z <= inner + 1e-6:
        glVertex3f(-inner, 0.005, z)
        glVertex3f(inner, 0.005, z)
        z += step
    glEnd()


def draw_ellipsoid(center, radii, color, slices=10, stacks=8):
    cx, cy, cz = center
    rx, ry, rz = radii
    glColor3f(*color)
    for i in range(stacks):
        lat0 = math.pi * (-0.5 + i / stacks)
        lat1 = math.pi * (-0.5 + (i + 1) / stacks)
        glBegin(GL_TRIANGLE_STRIP)
        for j in range(slices + 1):
            lng = 2 * math.pi * j / slices
            for lat in (lat0, lat1):
                x = math.cos(lat) * math.cos(lng)
                y = math.sin(lat)
                z = math.cos(lat) * math.sin(lng)
                glNormal3f(x, y, z)
                glVertex3f(cx + x * rx, cy + y * ry, cz + z * rz)
        glEnd()


def draw_cone(base, radius, height, color, sides=10):
    bx, by, bz = base
    glColor3f(*color)
    glBegin(GL_TRIANGLE_FAN)
    glNormal3f(0, 1, 0)
    glVertex3f(bx, by + height, bz)
    for i in range(sides + 1):
        a = 2 * math.pi * i / sides
        glNormal3f(math.cos(a), 0.3, math.sin(a))
        glVertex3f(bx + radius * math.cos(a), by, bz + radius * math.sin(a))
    glEnd()


def draw_environment_props():
    for x, z, radius, height in _BUSHES:
        draw_cone((x, 0.0, z), radius, height, BUSH_COLOR, sides=8)
    for x, z, radius in _ROCKS:
        draw_ellipsoid((x, radius * 0.6, z), (radius, radius * 0.6, radius), ROCK_COLOR, slices=6, stacks=5)


def draw_food_markers(foods):
    for f in foods:
        size = 0.08 + 0.12 * max(0.0, min(1.0, f["amount"]))
        color = WATER_COLOR if f["kind"] == "water" else FOOD_COLOR
        pos = f["pos"].copy()
        pos[1] = max(pos[1], size)
        draw_ellipsoid(pos, (size, size, size), color, slices=6, stacks=5)


def draw_threat_marker(pos, time):
    if pos is None:
        return
    pulse = 0.22 + 0.06 * math.sin(time * 8.0)
    draw_ellipsoid(pos, (pulse, pulse, pulse), THREAT_COLOR, slices=6, stacks=5)


_WING_OUTLINE = (
    (0.0, 0.0),
    (0.20, -0.06),
    (0.50, -0.02),
    (0.72, 0.10),
    (0.78, 0.28),
    (0.62, 0.44),
    (0.34, 0.44),
    (0.10, 0.28),
)


def _draw_wings(thorax_center, yaw, phase, landed):
    flap_deg = 0.0 if landed else 55.0 * math.sin(phase)
    for side in (-1, 1):
        glPushMatrix()
        glTranslatef(*thorax_center)
        glRotatef(math.degrees(yaw), 0, 1, 0)
        glTranslatef(0.10 * side, 0.10, 0.0)
        glRotatef(side * flap_deg, 0, 0, 1)

        glColor4f(*WING_COLOR)
        glBegin(GL_TRIANGLE_FAN)
        glNormal3f(0, 1, 0)
        glVertex3f(0, 0, 0)
        for wx, wz in _WING_OUTLINE:
            glVertex3f(side * wx, 0, wz)
        glVertex3f(side * _WING_OUTLINE[0][0], 0, _WING_OUTLINE[0][1])
        glEnd()

        glColor4f(*WING_VEIN_COLOR)
        glBegin(GL_LINES)
        glVertex3f(0, 0.002, 0)
        glVertex3f(side * 0.62, 0.002, 0.30)
        glVertex3f(side * 0.30, 0.002, 0.02)
        glVertex3f(side * 0.45, 0.002, 0.38)
        glEnd()
        glPopMatrix()


def _draw_halteres(thorax_center, yaw):
    glPushMatrix()
    glTranslatef(*thorax_center)
    glRotatef(math.degrees(yaw), 0, 1, 0)
    glColor3f(*HALTERE_COLOR)
    for side in (-1, 1):
        stalk_end = (0.09 * side, -0.02, -0.16)
        glBegin(GL_LINES)
        glVertex3f(0.04 * side, 0.0, -0.10)
        glVertex3f(*stalk_end)
        glEnd()
        draw_ellipsoid(stalk_end, (0.018, 0.018, 0.018), HALTERE_COLOR, slices=5, stacks=4)
    glPopMatrix()


def _draw_legs(thorax_center, yaw, landed):
    spread = 0.42 if landed else 0.24
    drop = 0.38 if landed else 0.16
    glPushMatrix()
    glTranslatef(*thorax_center)
    glRotatef(math.degrees(yaw), 0, 1, 0)
    glColor3f(*LEG_COLOR)
    glBegin(GL_LINES)
    for side in (-1, 1):
        for offset in (-0.16, 0.0, 0.16):
            knee = (0.10 * side, -0.04, offset)
            foot = (spread * side, -drop, offset + 0.06 * side)
            glVertex3f(0.04 * side, -0.03, offset)
            glVertex3f(*knee)
            glVertex3f(*knee)
            glVertex3f(*foot)
    glEnd()
    glPopMatrix()


def _draw_head(head_center, yaw):
    glPushMatrix()
    glTranslatef(*head_center)
    glRotatef(math.degrees(yaw), 0, 1, 0)
    draw_ellipsoid((0, 0, 0), (0.075, 0.075, 0.08), HEAD_COLOR)
    # Compound eyes dominate a real fly's head - large hemispheres wrapping the sides.
    for side in (-1, 1):
        draw_ellipsoid((0.065 * side, 0.005, 0.01), (0.075, 0.08, 0.08), EYE_COLOR, slices=8, stacks=7)
    glColor3f(*LEG_COLOR)
    glBegin(GL_LINES)
    for side in (-1, 1):
        glVertex3f(0.02 * side, 0.06, 0.06)
        glVertex3f(0.09 * side, 0.17, 0.22)
    glEnd()
    glPopMatrix()


def draw_fly(body):
    x, y, z = body.position
    thorax = (x, y, z)
    head = (x + math.sin(body.yaw) * 0.26, y + 0.02, z + math.cos(body.yaw) * 0.26)
    abdomen = (x - math.sin(body.yaw) * 0.30, y - 0.02, z - math.cos(body.yaw) * 0.30)

    draw_ellipsoid(thorax, (0.15, 0.13, 0.19), THORAX_COLOR)
    _draw_head(head, body.yaw)
    draw_ellipsoid(abdomen, (0.13, 0.12, 0.27), ABDOMEN_COLOR)
    _draw_wings(thorax, body.yaw, body.wingbeat_phase, body.landed)
    _draw_halteres(thorax, body.yaw)
    _draw_legs(thorax, body.yaw, body.landed)
