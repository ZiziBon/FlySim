"""OpenGL rendering of the live connectome: inactive neurons render gray,
active ones light up in their pathway color (intensity = firing rate), plus a
translucent anatomical "brain hull" for silhouette context and a real-time
per-pathway firing-rate line graph. Uses client-side vertex arrays (no
shaders) so it stays simple while avoiding a Python-level loop per point.
Render this pane with GL_LIGHTING disabled so colors show unlit/self-lit."""
import math

import numpy as np
from OpenGL.GL import (
    GL_COLOR_ARRAY,
    GL_FLOAT,
    GL_LINE_STRIP,
    GL_LINES,
    GL_POINTS,
    GL_TRIANGLE_STRIP,
    GL_VERTEX_ARRAY,
    glBegin,
    glColor3f,
    glColor4f,
    glColorPointer,
    glDisableClientState,
    glDrawArrays,
    glEnableClientState,
    glEnd,
    glLineWidth,
    glPointSize,
    glVertex3f,
    glVertexPointer,
)

from connectome_loader import GROUP_CENTERS, VISUAL_SIDE_X

# Per spec: green/yellow=olfactory, cyan/blue=visual, red=threat/escape,
# purple/magenta=VNC/motor. Ascending (VNC->brain feedback) shares the VNC hue family.
CATEGORY_COLORS = {
    0: (0.35, 0.95, 0.20),  # olfactory
    1: (0.25, 0.55, 0.95),  # visual
    2: (0.65, 0.25, 0.85),  # descending
    3: (0.85, 0.15, 0.75),  # motor
    4: (0.45, 0.35, 0.75),  # ascending
}
IDLE_GRAY = np.array([0.40, 0.40, 0.42], dtype=np.float32)
GIANT_FIBER_COLOR = np.array([1.0, 0.15, 0.1], dtype=np.float32)
HISTORY_LEN = 300
HULL_COLOR = (0.55, 0.55, 0.6, 0.14)
POINT_SCALE = 3.0
FIBER_SEGMENTS = 4
FIBER_START_SPREAD = 0.045
FIBER_END_SPREAD = 0.035


class BrainVisualizer:
    def __init__(self, brain):
        self.brain = brain
        self.base_colors = np.zeros((brain.n, 3), dtype=np.float32)
        for cat, color in CATEGORY_COLORS.items():
            self.base_colors[brain.category == cat] = color
        self.history = {name: np.zeros(HISTORY_LEN, dtype=np.float32) for name in brain.groups}
        self._hist_i = 0
        self._build_fiber_geometry()

    def _build_fiber_geometry(self):
        """Precompute a small tangled scribble of line segments around each
        neuron's position (no real morphology data is available) so the point
        cloud reads as a dense fibrous mesh, closer to how FlyWire's own
        renders look, rather than bare dots."""
        rng = np.random.default_rng(1234)
        base = (self.brain.positions * POINT_SCALE).astype(np.float32)
        n = base.shape[0]
        starts = base[:, np.newaxis, :] + rng.normal(
            scale=FIBER_START_SPREAD, size=(n, FIBER_SEGMENTS, 3)
        ).astype(np.float32)
        ends = starts + rng.normal(scale=FIBER_END_SPREAD, size=(n, FIBER_SEGMENTS, 3)).astype(np.float32)
        verts = np.empty((n, FIBER_SEGMENTS, 2, 3), dtype=np.float32)
        verts[:, :, 0, :] = starts
        verts[:, :, 1, :] = ends
        self._fiber_vertices = np.ascontiguousarray(verts.reshape(-1, 3))
        self._fiber_repeat = FIBER_SEGMENTS * 2

    def update_history(self):
        for name, sl in self.brain.groups.items():
            self.history[name][self._hist_i % HISTORY_LEN] = self.brain.activation[sl].mean()
        self._hist_i += 1

    def _point_colors(self):
        act = np.clip(self.brain.activation, 0.0, 1.0)
        t = act[:, np.newaxis]
        colors = IDLE_GRAY[np.newaxis, :] * (1 - t) + self.base_colors * t
        colors = np.clip(colors * (0.7 + 0.5 * t), 0.0, 1.0)
        gf = self.brain.giant_fiber_mask
        if gf.any():
            gt = np.clip(act[gf] * 1.5, 0.0, 1.0)[:, np.newaxis]
            colors[gf] = colors[gf] * (1 - gt) + GIANT_FIBER_COLOR[np.newaxis, :] * gt
        return np.ascontiguousarray(colors, dtype=np.float32)

    def draw_activity(self, scale=POINT_SCALE):
        """Draws the fibrous tangle (volume/texture) plus a bright core point
        per neuron (so active ones still pop) in one pass over shared colors."""
        colors = self._point_colors()

        fiber_colors = np.repeat(colors, self._fiber_repeat, axis=0)
        glLineWidth(1.0)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(3, GL_FLOAT, 0, self._fiber_vertices)
        glColorPointer(3, GL_FLOAT, 0, fiber_colors)
        glDrawArrays(GL_LINES, 0, len(self._fiber_vertices))
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)

        positions = np.ascontiguousarray(self.brain.positions * scale, dtype=np.float32)
        glPointSize(3.5)
        glEnableClientState(GL_VERTEX_ARRAY)
        glEnableClientState(GL_COLOR_ARRAY)
        glVertexPointer(3, GL_FLOAT, 0, positions)
        glColorPointer(3, GL_FLOAT, 0, colors)
        glDrawArrays(GL_POINTS, 0, len(positions))
        glDisableClientState(GL_COLOR_ARRAY)
        glDisableClientState(GL_VERTEX_ARRAY)

    def draw_line_graph(self, x0, y0, width, height):
        """Screen-space overlay; caller must set up an orthographic projection first."""
        idxs = (self._hist_i + np.arange(HISTORY_LEN)) % HISTORY_LEN
        xs = x0 + width * np.arange(HISTORY_LEN, dtype=np.float32) / (HISTORY_LEN - 1)
        names = list(self.brain.groups)
        glLineWidth(2.0)
        glEnableClientState(GL_VERTEX_ARRAY)
        for cat_idx, name in enumerate(names):
            hist = self.history[name]
            ys = y0 + hist[idxs] * height
            verts = np.column_stack([xs, ys]).astype(np.float32)
            glColor3f(*CATEGORY_COLORS[cat_idx])
            glVertexPointer(2, GL_FLOAT, 0, verts)
            glDrawArrays(GL_LINE_STRIP, 0, len(verts))
        glDisableClientState(GL_VERTEX_ARRAY)


def _translucent_ellipsoid(center, radii, rgba, scale, slices=12, stacks=10):
    cx, cy, cz = (c * scale for c in center)
    rx, ry, rz = (r * scale for r in radii)
    glColor4f(*rgba)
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
                glVertex3f(cx + x * rx, cy + y * ry, cz + z * rz)
        glEnd()


def draw_brain_hull(scale=3.0):
    """Faint anatomical context shell so the point cloud reads as a brain, not
    a scatter plot: central brain, paired optic lobes, paired antennal lobes,
    and the VNC chain."""
    central = GROUP_CENTERS["descending"]
    _translucent_ellipsoid(central, (0.42, 0.32, 0.42), HULL_COLOR, scale)
    for side in (-1, 1):
        _translucent_ellipsoid(
            (side * VISUAL_SIDE_X, GROUP_CENTERS["visual"][1], GROUP_CENTERS["visual"][2]),
            (0.30, 0.45, 0.35),
            HULL_COLOR,
            scale,
        )
    olf = GROUP_CENTERS["olfactory"]
    for side in (-1, 1):
        _translucent_ellipsoid((side * 0.22, olf[1], olf[2]), (0.16, 0.16, 0.16), HULL_COLOR, scale)
    vnc_cz = (GROUP_CENTERS["motor"][2] + GROUP_CENTERS["ascending"][2]) / 2.0 - 0.3
    _translucent_ellipsoid((0.0, -0.55, vnc_cz), (0.22, 0.75, 0.65), HULL_COLOR, scale)
