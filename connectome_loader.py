"""Builds a curated real-connectome subgraph from FlyWire CSV exports and caches it.

Source data (not shipped with this project): D:\\Fly Brain\\neurons.csv and
D:\\Fly Brain\\connections_princeton.csv (FlyWire/Codex export). Selects a real
subgraph of ~1500-2200 neurons spanning olfactory, visual-motion, descending,
motor and ascending pathways, resolves a signed synaptic weight matrix from the
real synapse counts, assigns a synthetic-but-anatomically-grouped 3D layout
(the source CSVs carry no coordinates), and caches the result so later runs
never re-parse the ~220MB source files.
"""
import argparse
import csv
import os

import numpy as np

NEURON_CSV = r"D:\Fly Brain\neurons.csv"
CONN_CSV = r"D:\Fly Brain\connections_princeton.csv"
CACHE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "subgraph_cache.npz")

GROUP_CAPS = {
    "olfactory": 250,
    "visual": 400,
    "descending": 300,
    "motor": 400,
    "ascending": 250,
}
GROUP_NAMES = list(GROUP_CAPS.keys())

VISUAL_KEYWORDS = ("lptc", "lplc", "lc4", "lc6", "hs", "vs")
GIANT_FIBER_KEYWORDS = ("giant fiber", "dnp01")
INHIBITORY_NT = {"gaba", "glut"}
RNG_SEED = 42


def _classify(row, idx):
    """Return group name (or None) and whether this row looks giant-fiber-like."""
    super_class = row[idx["Super Class"]]
    cls = row[idx["Class"]]
    pct = row[idx["Primary Cell Type"]].lower()

    if cls == "olfactory_receptor_neuron":
        return "olfactory", False
    if super_class in ("visual_projection", "visual_centrifugal") and any(
        k in pct for k in VISUAL_KEYWORDS
    ):
        return "visual", False
    if super_class == "descending":
        return "descending", any(k in pct for k in GIANT_FIBER_KEYWORDS)
    if super_class == "motor":
        return "motor", False
    if super_class == "ascending":
        return "ascending", False
    return None, False


def _scan_neurons(neuron_csv):
    """Single pass over neurons.csv: bucket candidate ids per group, keep metadata."""
    candidates = {name: [] for name in GROUP_NAMES}
    giant_fiber_ids = set()
    meta = {}  # root_id -> dict(super_class, soma_side, nerve, nt)
    with open(neuron_csv, encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        idx = {h: i for i, h in enumerate(header)}
        for row in r:
            group, is_gf = _classify(row, idx)
            if group is None:
                continue
            rid = row[idx["Root ID"]]
            candidates[group].append(rid)
            if is_gf:
                giant_fiber_ids.add(rid)
            meta[rid] = {
                "super_class": row[idx["Super Class"]],
                "soma_side": row[idx["Soma side"]],
                "nerve": row[idx["Nerve"]],
                "nt": row[idx["Predicted NT type"]].lower(),
            }
    return candidates, giant_fiber_ids, meta


def _select_final_ids(candidates, giant_fiber_ids, rng):
    """Cap each group, guaranteeing giant-fiber-like descending neurons survive."""
    selected = {}
    for name, ids in candidates.items():
        cap = GROUP_CAPS[name]
        if len(ids) <= cap:
            selected[name] = list(ids)
            continue
        forced = [i for i in ids if i in giant_fiber_ids] if name == "descending" else []
        pool = [i for i in ids if i not in forced]
        n_sample = max(cap - len(forced), 0)
        if n_sample >= len(pool):
            picked = pool
        else:
            picked_idx = rng.choice(len(pool), size=n_sample, replace=False)
            picked = [pool[i] for i in picked_idx]
        selected[name] = forced + picked
    return selected


NERVE_Z_KEYWORDS = (
    ("prothoracic", 0.0),
    ("wing", 0.15),
    ("mesothoracic", 0.15),
    ("metathoracic", 0.3),
    ("leg", 0.35),
    ("first_abdominal", 0.55),
    ("second_abdominal", 0.65),
    ("third_abdominal", 0.75),
    ("fourth_abdominal", 0.85),
    ("fifth_abdominal", 0.95),
    ("abdominal", 0.6),
)

# Cluster centers for the stylized (non-anatomical) brain/VNC layout, in arbitrary
# world units. X = left/right, Y = dorsal/ventral, Z = anterior/posterior.
# Chosen to read as a recognizable fly-brain silhouette: paired lateral optic
# lobes, paired anterior-ventral antennal lobes, a compact central brain the
# descending neurons funnel through, and a segmented VNC chain hanging behind/
# below it (real relative topology; exact shape/coords remain synthetic).
GROUP_CENTERS = {
    "olfactory": (0.0, -0.05, 0.75),   # antennal lobes, anterior-ventral
    "visual": (0.0, 0.05, 0.15),       # optic lobes, lateral (side offset below)
    "descending": (0.0, 0.10, 0.05),   # central brain -> neck connective
    "motor": (0.0, -0.55, -0.55),      # thoracic/VNC motor pools
    "ascending": (0.0, -0.45, -0.35),  # VNC -> brain feedback, thoracic-ish
}
# Anisotropic jitter (x, y, z) per group so clusters read as lobe-shaped rather
# than spherical blobs: optic lobes bulge outward, VNC stays a narrow chain.
GROUP_JITTER = {
    "olfactory": (0.10, 0.10, 0.10),
    "visual": (0.16, 0.32, 0.24),
    "descending": (0.20, 0.16, 0.20),
    "motor": (0.14, 0.09, 0.13),
    "ascending": (0.12, 0.08, 0.13),
}
VISUAL_SIDE_X = 0.85
OLFACTORY_SIDE_X = 0.22
VNC_SIDE_X = 0.16


def _position_for(name, meta_row, rng):
    cx, cy, cz = GROUP_CENTERS[name]
    side = meta_row["soma_side"] if meta_row else ""
    side_sign = -1.0 if side == "left" else (1.0 if side == "right" else 0.0)

    if name == "visual":
        cx = side_sign * VISUAL_SIDE_X
    elif name == "olfactory":
        cx = side_sign * OLFACTORY_SIDE_X
    elif name in ("motor", "ascending"):
        nerve = (meta_row["nerve"] if meta_row else "").lower()
        z_frac = 0.6
        for kw, frac in NERVE_Z_KEYWORDS:
            if kw in nerve:
                z_frac = frac
                break
        cz = -0.15 - z_frac * 1.5
        cx = side_sign * VNC_SIDE_X
    jitter_scale = np.asarray(GROUP_JITTER[name])
    jitter = rng.normal(scale=jitter_scale)
    return (cx + jitter[0], cy + jitter[1], cz + jitter[2])


def build_subgraph(neuron_csv=NEURON_CSV, conn_csv=CONN_CSV, seed=RNG_SEED):
    rng = np.random.default_rng(seed)

    candidates, giant_fiber_ids, meta = _scan_neurons(neuron_csv)
    selected = _select_final_ids(candidates, giant_fiber_ids, rng)

    node_ids = []
    category = []  # int index into GROUP_NAMES
    giant_fiber_mask = []
    positions = []
    nt_sign = []
    for gi, name in enumerate(GROUP_NAMES):
        for rid in selected[name]:
            m = meta.get(rid)
            node_ids.append(rid)
            category.append(gi)
            giant_fiber_mask.append(rid in giant_fiber_ids)
            positions.append(_position_for(name, m, rng))
            nt = m["nt"] if m else ""
            nt_sign.append(-1.0 if nt in INHIBITORY_NT else 1.0)

    n = len(node_ids)
    id_to_idx = {rid: i for i, rid in enumerate(node_ids)}
    id_set = set(node_ids)

    raw_w = np.zeros((n, n), dtype=np.float32)  # raw_w[post, pre]
    with open(conn_csv, encoding="utf-8") as f:
        r = csv.reader(f)
        header = next(r)
        idx = {h: i for i, h in enumerate(header)}
        pre_i, post_i, syn_i = idx["pre_root_id"], idx["post_root_id"], idx["syn_count"]
        for row in r:
            pre, post = row[pre_i], row[post_i]
            if pre not in id_set or post not in id_set:
                continue
            raw_w[id_to_idx[post], id_to_idx[pre]] += float(row[syn_i])

    nt_sign = np.asarray(nt_sign, dtype=np.float32)
    signed_w = raw_w * nt_sign[np.newaxis, :]  # sign depends on presynaptic neuron
    row_abs_sum = np.abs(signed_w).sum(axis=1)
    scale = 5.0 / (row_abs_sum.max() + 1e-6)
    signed_w *= scale

    group_bounds = []
    start = 0
    for name in GROUP_NAMES:
        end = start + len(selected[name])
        group_bounds.append((name, start, end))
        start = end

    return {
        "node_ids": np.asarray(node_ids, dtype=np.int64),
        "positions": np.asarray(positions, dtype=np.float32),
        "category": np.asarray(category, dtype=np.int8),
        "giant_fiber_mask": np.asarray(giant_fiber_mask, dtype=bool),
        "weights": signed_w,
        "group_names": np.asarray(GROUP_NAMES),
        "group_starts": np.asarray([b[1] for b in group_bounds], dtype=np.int64),
        "group_ends": np.asarray([b[2] for b in group_bounds], dtype=np.int64),
        "edge_count": int(np.count_nonzero(raw_w)),
    }


def save_cache(data, path=CACHE_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    np.savez_compressed(path, **data)


def load_subgraph(path=CACHE_PATH, neuron_csv=NEURON_CSV, conn_csv=CONN_CSV, rebuild=False):
    if rebuild or not os.path.exists(path):
        data = build_subgraph(neuron_csv, conn_csv)
        save_cache(data, path)
        return data
    with np.load(path, allow_pickle=False) as f:
        return {k: f[k] for k in f.files}


def _print_stats(data):
    print(f"Total nodes: {len(data['node_ids'])}")
    print(f"Real synaptic edges kept: {data['edge_count']}")
    for name, s, e in zip(data["group_names"], data["group_starts"], data["group_ends"]):
        print(f"  {name:10s}: {e - s:4d} nodes")
    print(f"Giant-fiber-like neurons: {int(data['giant_fiber_mask'].sum())}")
    print(f"Weight matrix: {data['weights'].shape}, |W| max={np.abs(data['weights']).max():.3f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--neuron-csv", default=NEURON_CSV)
    parser.add_argument("--conn-csv", default=CONN_CSV)
    args = parser.parse_args()

    result = load_subgraph(
        neuron_csv=args.neuron_csv, conn_csv=args.conn_csv, rebuild=args.rebuild_cache
    )
    _print_stats(result)
