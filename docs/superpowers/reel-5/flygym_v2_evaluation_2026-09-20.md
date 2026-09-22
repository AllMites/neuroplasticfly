# Should we move to flygym v2.1.0? No — not before reel 5

We run flygym **1.2.1**. Upstream is **2.1.0**, two majors ahead, with a full rewrite.
Evaluated 2026-09-20 by reading the v2.1.0 tag directly (no install). Verdict: **stay on
1.2.1 and pin it.** One real benefit, one hard blocker, and a large rewrite bill.

## The blocker: v2 has no olfaction

Scanned all 59 Python/YAML files under `src/flygym/` at the v2.1.0 tag for `odor` or
`olfact`. **One hit**, and it is not a feature:

```
src/flygym/assets/model/neuromechfly/legacy/flygym1_config.yaml
```

That file is v1 compatibility *data* — it still uses v1 body names (`parent: Rostrum`,
`LMaxillaryPalp_sensor`). No v2 module reads it for olfaction. There is no
`enable_olfaction`, no `get_olfaction`, no `odor_intensity` observation anywhere in v2.

Reel 5's entire sensory return path is `obs["odor_intensity"]` -> ORN drive. On v2 that
path does not exist, so phases 3-5 could not be built at all until we reimplemented
olfaction ourselves: four sensor sites on the new skeleton plus the diffusion maths, on
an API we do not yet know.

Vision survived the rewrite (`src/flygym/vision/retina.py`). Olfaction did not.

## The real benefit: GPU-parallel physics

`src/flygym/warp/simulation.py` adds `GPUSimulation`, "GPU-accelerated parallel simulation
using MuJoCo-Warp... Runs `n_worlds` copies of the same simulation in parallel on the GPU.
State queries return Warp arrays of shape `(n_worlds, ...)`".

This is exactly the "vectorized arenas" capability the reel-5 PRD lists as a *Should* for
phase 5, and it would arrive for free. Our measured bottleneck is the body at ~750 MuJoCo
steps/s, about 13x slower than realtime, which is what makes the phase-5 control set
(learn + lesion + shuffle x 5 seeds) cost roughly 30 hours. Batching the arms across
`n_worlds` would largely remove that.

It is a genuine draw. It is also the *only* one, and it pays off in a phase we could not
reach without olfaction.

## What the migration would actually cost

| Change | Impact on us |
|---|---|
| **`dm_control` removed** (0 references in v2's `pyproject.toml`; migrated to native MjSpec, upstream issue #282) | Every `physics.bind(...)`, `physics.named.data...`, `root_element.add(...)` and `find("joint", ...)` call is rewritten. That is all of `arena_wheel.py`, `wheel_smoke.py` and the readout. |
| **Body names all change** | `src/flygym/utils/api1to2.py` maps `LFTarsus5` -> `lf_tarsus5`, `Thorax` -> `c_thorax`. Our 36-entry `CONTACT_SENSORS` list, the `Tarsus5` lookups, and `sim_body.py`'s DN readout naming all break. The helper is a name map only, not a migration guide. |
| **`Ball` deleted** | Confirmed absent from the v2.1.0 tree — no `class Ball`, no `treadmill`. Our `OdorBall` loses its base class, and the phase-2 calibration (`BALL_POS_Z = -4.75`, the drive curve) is void and must be redone on the new arena. |
| **New composition API** | `NeuroMechFly`, `Skeleton`, `JointPreset`, `ActuatedDOFPreset`, `ActuatorType`, `GeomFittingOption`, `KinematicPosePreset`, `fly.add_joints(...)`. Nothing like v1's `Fly(...)` constructor. |
| **CPG controllers moved** | `flygym.examples.locomotion` -> `flygym_demo.complex_terrain.{turning,hybrid,cpg}_controller`. Survives, but the import path and probably the interface change. |
| **Python >= 3.12, < 3.15** | The flygym venv is Python **3.11.9**, so a new venv is required regardless. (flychess's own venv is 3.14.4 and would qualify.) |
| **numpy >= 2.0, mujoco 3.9** | We have numpy 2.0.2 / mujoco **3.2.7**. Mujoco is a significant jump. |

## Verdict

Migrating now means paying a large rewrite — new arena, new readout, new naming, new venv,
recalibration — to gain a speedup on **phase 5**, while losing the olfaction that **phase 3**
depends on. The order is wrong: we would break the thing we need next to optimise the thing
we need last.

**Decision: stay on flygym 1.2.1 for reel 5.** Pin it. The `Ball` inertia fix stays local in
`flywatch/arena_wheel.py`.

Revisit after the reel ships, when:

1. Upstream may have reimplemented olfaction in the v2 API — worth re-checking rather than
   writing our own.
2. GPU batching would pay off for a larger experiment, where 30 h of control arms is the
   binding constraint rather than a one-off cost.
3. The rewrite can be done deliberately instead of mid-project.

## Related: the v1 `Ball` inertia bug is not worth reporting upstream

`Ball` in v1.2.1 pins its rotational inertia at MuJoCo's 1e-12 floor (see
`wheel_arena_2026-09-20.md`). Confirmed still present at the `v1.2.1` tag,
`flygym/arena/tethered.py:134`. But the class no longer exists on `main` or at `v2.1.0`, and
a search of the repo's issues (open and closed) found no prior report. Filing a defect
against a class that upstream has already deleted would be noise, so it was not filed.
