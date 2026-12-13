"""3D arena: food/water sources, a threat entity, wind, and swat detection,
converted into sensory-neuron input currents for the BrainModel."""
import numpy as np

from fly_physics import ARENA_HALF

MAX_SOURCES = 10
SWAT_RADIUS = 1.2
FEED_RADIUS = 0.55


class World:
    def __init__(self):
        self.foods = []  # list of {"pos": np.array, "kind": "food"|"water", "amount": float}
        self.threat_pos = None
        self.threat_prev_pos = None
        self.wind = np.zeros(3, dtype=np.float64)
        self.time = 0.0

    def spawn_food(self, pos, kind="food"):
        self.foods.append({"pos": np.array(pos, dtype=np.float64), "kind": kind, "amount": 1.0})
        if len(self.foods) > MAX_SOURCES:
            self.foods.pop(0)

    def nearest_source(self, position, radius=FEED_RADIUS):
        best, best_d = None, radius
        for f in self.foods:
            d = float(np.linalg.norm(f["pos"] - position))
            if d < best_d:
                best, best_d = f, d
        return best

    def consume(self, source, rate, dt):
        source["amount"] -= rate * dt
        if source["amount"] <= 0.0 and source in self.foods:
            self.foods.remove(source)

    def set_threat(self, pos):
        self.threat_prev_pos = self.threat_pos
        self.threat_pos = None if pos is None else np.array(pos, dtype=np.float64)

    def clear_threat(self):
        self.threat_pos = None
        self.threat_prev_pos = None

    def set_wind(self, vec):
        self.wind = np.clip(np.array(vec, dtype=np.float64), -ARENA_HALF, ARENA_HALF)

    def update(self, dt):
        self.time += dt

    def odor_concentration(self, position):
        c = 0.0
        for f in self.foods:
            d2 = float(np.sum((f["pos"] - position) ** 2))
            c += np.exp(-d2 / 4.0)
        return min(c, 1.0)

    def looming_signal(self, fly_position, dt):
        """(magnitude in [0,1], unit direction fly->threat) for visual/giant-fiber drive."""
        if self.threat_pos is None:
            return 0.0, np.zeros(3)
        to_threat = self.threat_pos - fly_position
        dist = float(np.linalg.norm(to_threat)) + 1e-6
        direction = to_threat / dist
        closing_speed = 0.0
        if self.threat_prev_pos is not None and dt > 0:
            prev_dist = float(np.linalg.norm(self.threat_prev_pos - fly_position)) + 1e-6
            closing_speed = max(0.0, (prev_dist - dist) / dt)
        proximity = max(0.0, 1.0 - dist / 5.0)
        loom = min(1.0, proximity * 0.6 + closing_speed * 0.15)
        return loom, direction

    def sensory_input(self, brain, fly, dt):
        ext = brain.zero_input()

        odor = self.odor_concentration(fly.position)
        ext[brain.groups["olfactory"]] += odor * 3.0

        loom, _ = self.looming_signal(fly.position, dt)
        ext[brain.groups["visual"]] += loom * 3.5
        if loom > 0.5 and brain.giant_fiber_mask.any():
            ext[brain.giant_fiber_mask] += (loom - 0.5) * 6.0

        wind_mag = float(np.linalg.norm(self.wind))
        ext[brain.groups["ascending"]] += min(1.0, wind_mag / 3.0) * 2.5

        return ext
