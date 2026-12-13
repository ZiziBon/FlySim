# 3D Fly Brain Interactive Simulation

A real-time simulation where a 3D fly's flight/escape/foraging behavior is
driven by a rate-based neural model running over a **real Drosophila
connectome subgraph** (FlyWire/Codex export), with a live "Brain UI" showing
which neurons are firing.

## Setup

Dependencies (already present in this environment): `numpy`, `pygame-ce`,
`PyOpenGL`, `PyOpenGL-accelerate`. To install elsewhere:

```
pip install numpy pygame-ce PyOpenGL PyOpenGL-accelerate
```

Source connectome data is expected at `D:\Fly Brain\neurons.csv` and
`D:\Fly Brain\connections_princeton.csv` (FlyWire Codex export format). To use
a different location, pass `--neuron-csv` / `--conn-csv` to the loader, or
edit `NEURON_CSV` / `CONN_CSV` in `connectome_loader.py`.

## Run

```
python connectome_loader.py --rebuild-cache   # one-time: build & cache the subgraph (~5s)
python main.py                                # launch the simulation
```

On later runs `main.py` reuses `data/subgraph_cache.npz` automatically and
never re-touches the large source CSVs (delete that file to force a rebuild).

## Controls

The world pane uses a free-fly camera (independent of the fly itself) so you
can view the scene from any angle.

| Input | Effect |
|---|---|
| Mouse | Look around |
| W / A / S / D | Move camera |
| E / Q | Camera up / down |
| Left Shift | Camera sprint |
| Left click | Spawn a food source on the ground where you're looking |
| Shift + Left click | Spawn a water source instead |
| Right click (hold) | A threat follows your crosshair (looming stimulus -> visual/giant-fiber escape) |
| Space | Swat at the fly (knockback + nociceptive-proxy/escape burst) |
| Arrow keys | Adjust the wind vector (drives the ascending/mechanosensory pathway and physically pushes the fly) |
| Tab | Cycle view: split (world + brain) / world-only / brain-only |
| Esc | Quit |

### Landing, eating and drinking

When the fly's wingbeat drive drops low near the ground or near a food/water
source, `FlyBody` switches to a `landed` state (wings stop flapping, legs
splay into a resting stance). While landed next to a source it enters an
`eating` state and consumes that source over time (its marker shrinks); once
depleted the marker disappears. Any rise in motor thrust, or a giant-fiber
escape trigger, takes the fly airborne again.

## How the data maps to behavior

`connectome_loader.py` selects ~1,600 real FlyWire neurons across 5 pathways
(olfactory receptor neurons, visual motion-detecting projection neurons,
descending neurons including giant-fiber-like escape cells, VNC motor
neurons, and ascending mechanosensory-feedback neurons), keeps only the real
synaptic edges between them (signed by each presynaptic neuron's predicted
neurotransmitter: GABA/glutamate inhibitory, else excitatory), and assigns
each neuron a synthetic-but-anatomically-grouped 3D position (the source CSVs
carry no coordinates, so this is a stylized layout, not true morphology).

`brain_model.py` runs a leaky firing-rate model over that real weight matrix.
`world_sim.py` converts food/threat/wind into input current on the matching
sensory groups; `brain_model.motor_readout()` reads the motor group back out
(split left/right by node position) into wingbeat/steering/leg drive that
`fly_physics.py` turns into forces on the fly. Descending-neuron influence on
motor output is not hardcoded — it's an emergent effect of the real synaptic
connections in the weight matrix.

## Known simplifications

- No true nociceptor cell type exists in the source metadata, so "swat" reuses
  the giant-fiber/escape and ascending pathways as a stand-in.
- Neuron 3D positions are a stylized layout grouped by pathway/hemisphere/VNC
  segment (with a translucent "brain hull" drawn for anatomical silhouette
  context), not real morphology — no coordinates are present in the source CSVs.
- The subgraph is a random-but-seeded sample within each pathway category
  (not a hand-curated circuit), so connectivity is real but sparse.
- The fly mesh, ground/bushes/rocks, and landed pose are stylized procedural
  geometry, not imported 3D assets or terrain data.
