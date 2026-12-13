"""Rate-based neural dynamics over the curated real connectome subgraph."""
import numpy as np

TAU = 0.05  # seconds, membrane/firing-rate time constant
SUBSTEPS = 4


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class BrainModel:
    def __init__(self, subgraph):
        self.node_ids = subgraph["node_ids"]
        self.positions = subgraph["positions"]
        self.category = subgraph["category"]
        self.giant_fiber_mask = subgraph["giant_fiber_mask"]
        self.weights = subgraph["weights"]
        self.n = len(self.node_ids)

        self.groups = {}
        for name, start, end in zip(
            subgraph["group_names"], subgraph["group_starts"], subgraph["group_ends"]
        ):
            self.groups[str(name)] = slice(int(start), int(end))

        self.activation = np.zeros(self.n, dtype=np.float32)

    def zero_input(self):
        return np.zeros(self.n, dtype=np.float32)

    def step(self, dt, external_input):
        sub_dt = dt / SUBSTEPS
        r = self.activation
        w = self.weights
        for _ in range(SUBSTEPS):
            drive = w @ r + external_input
            r = r + sub_dt / TAU * (-r + sigmoid(drive))
        self.activation = np.clip(r, 0.0, 1.0)
        return self.activation

    def group_mean(self, name):
        return float(self.activation[self.groups[name]].mean())

    def giant_fiber_activation(self):
        if not self.giant_fiber_mask.any():
            return 0.0
        return float(self.activation[self.giant_fiber_mask].max())

    def motor_readout(self):
        """Left/right wing drive and leg drive, split by hemisphere via node position."""
        sl = self.groups["motor"]
        act = self.activation[sl]
        xs = self.positions[sl, 0]
        left_mask = xs < 0
        right_mask = ~left_mask
        left_wing = float(act[left_mask].mean()) if left_mask.any() else 0.0
        right_wing = float(act[right_mask].mean()) if right_mask.any() else 0.0
        leg_drive = float(act.mean())
        return left_wing, right_wing, leg_drive
