# Wheel arena: the rig exists, and it had a broken inertia tensor

Phase 2 of the reel-5 PRD. **PASSES**, after fixing a bug in flygym.

Reproduce: `../flygym/.venv/Scripts/python.exe flywatch/wheel_smoke.py` (~107 s).
Code: `flywatch/arena_wheel.py`. Raw: `flywatch/data/wheel_smoke.json`.
Runs in the **flygym** venv (`fly/flygym/.venv`, flygym 1.2.1 / mujoco 3.2.7), not flychess's.

## The arena was already written

`flygym.arena.tethered.Ball` is a tethered fly on a free-rotating ball -- the standard
Drosophila spherical treadmill, and what the reel calls the hamster wheel. No arena
needed building. It is dead code in the package: not exported from `flygym.arena`, no
example, no test, referenced nowhere. Three things were wrong with it.

## 1. The fly floats above the ball

On the defaults with `spawn_pos` z = 0.5 the tarsi span z 0.533-0.720 while the ball top
is at 0.188. `ncon = 0`. The 48 leg/treadmill collision pairs are built correctly -- the
surfaces simply never meet.

Raising the spawn does not help: tested at z 0.50 / 0.60 / 0.688 / 0.75, all `ncon = 0`.
`Tethered.spawn_entity` welds the fly through `prismatic_support_1` with
`range=(0, 1e-10)`, so it cannot settle onto anything. `_get_max_floor_height` looks like
it should adjust the spawn but is read only by `camera.render`. **The ball has to come up.**

## 2. `ncon` is a trap as a contact test

MuJoCo reports 2 contacts at *every* ball height, including heights where the ball is
nowhere near the fly, because the default `self_collisions="legs"` puts the legs in
contact with each other. A first pass selected the calibration height on `ncon > 0`,
picked a floating fly, and produced a smoke curve that was zero at every drive level.
Peak tarsal contact force is the honest test: 0.000 with no contact, 0.001 grazing,
~42 bearing.

## 3. The ball is rotationally massless (the real bug)

`Ball.__init__` ends with:

```python
treadmill_body.add("inertial", pos=[0, 0, 0], mass=mass)
```

An explicit `<inertial>` **overrides** the inertia MuJoCo would derive from the sphere
geom, and this one supplies no `diaginertia`. The compiled model pins the ball's
rotational inertia at MuJoCo's floor:

| requested mass | compiled body mass | compiled body inertia |
|---|---|---|
| 0.05456 | 0.05456 | **1e-12, 1e-12, 1e-12** |
| 0.00005456 | 0.00005456 | **1e-12, 1e-12, 1e-12** |

Every symptom follows from that:

- Undamped, the ball spun to a mean 68 rad/s and coasted at 58 rad/s after the legs
  stopped -- a kicked ball, not a rolled one.
- Any damping at all killed it. 0.001 dropped mean speed from 29.5 to 0.008 rad/s, a
  3700x collapse from a negligible term.
- Rotation was invariant to a **1000x** change in ball mass, to 4 decimal places.
- Rotation was invariant to a **12x** increase in contact count (ncon 2.65 -> 31.9 as the
  ball was raised; speed stayed ~0.01 rad/s).

Fix, in `OdorBall.__init__`: set `diaginertia` to the solid-sphere value,
`I = 2/5 m r^2 = 0.634` for the defaults. After it, the ball behaves: no runaway, no
free-spin, and **identical results at damping 0.0, 0.001 and 0.01**, which is the
signature of dynamics governed by leg forces rather than by a fudge term.

Damping was chased first and was a dead end. `BALL_DAMPING` is kept at 0.0 -- MuJoCo's
default, and right for an air-bearing treadmill -- only to record that.

## Calibration

3000 steps at full drive per height. Rotation is the ball's total rotation from rest.

| `ball_pos_z` | ball top | peak contact force | ncon peak | rotation (rad) |
|---|---|---|---|---|
| -4.900 | 0.491 | 0.078 | 2 | 0.0001 |
| -4.858 | 0.533 | 0.479 | 2 | 0.0031 |
| -4.820 | 0.571 | 41.7 | 6 | 0.0420 |
| -4.780 | 0.611 | 42.3 | 7 | 0.1086 |
| **-4.750** | **0.641** | **42.9** | **10** | **0.1225** |
| -4.700 | 0.691 | 43.2 | 18 | 0.0428 |
| -4.650 | 0.741 | 43.9 | 36 | 0.0585 |
| -4.600 | 0.791 | 49.7 | 38 | 0.0692 |
| -4.550 | 0.841 | 47.4 | 38 | 0.0696 |

`BALL_POS_Z = -4.75`. Note that deeper is **not** better: past -4.70 the extra contacts
are the fly being pressed into the ball, and rotation falls. Selecting the *first* height
over the force threshold is also wrong -- it gives a marginal footing the legs miss at
short stride, and half the drive curve reads zero. Select on rotation.

## Smoke curve at `ball_pos_z = -4.75`

5000 steps per amplitude, 2 seeds, then 1000 steps of zero drive to check for coasting.

| CPG amplitude | 0.0 | 0.2 | 0.4 | 0.6 | 0.8 | 1.0 |
|---|---|---|---|---|---|---|
| mean run speed (rad/s) | 0.0000 | 0.0000 | +0.0006 | -0.0867 | -0.2443 | -0.2945 |
| abs mean (rad/s) | 0.0000 | 0.0000 | 0.0026 | 0.1027 | 0.2915 | 0.4382 |
| mean ncon | 0.0 | 0.0 | 0.2 | 1.2 | 3.0 | 5.0 |
| coast after drive stops | 0.0000 | 0.0000 | 0.0155 | 0.0157 | 0.8248 | 0.9017 |

Monotone, non-saturating, no free-spin at zero drive, and the sign is consistent:
negative means the ball rolls backwards under a fly walking forwards.

**Usable drive range is 0.4-1.0.** Below 0.4 the stride is too short for the legs to
reach the ball at all (`ncon` 0.0), so the bottom of the range is a dead zone. Phases 3-5
must keep the CPG above ~0.4, and a learned effect has to move drive *within* 0.4-1.0
rather than from 0 to something.

## Readout

`treadmill_joint` is a **ball** joint: `qvel` is a 3-vector of angular velocity and `qpos`
a quaternion. `RUN_AXIS = 1` (y, the lateral axis) is what forward running rolls.
`norm(qvel)` would count turning as running and must not be used. `total_rotation()` reads
the quaternion and is a short-run sanity check only -- it saturates at pi and wraps.

## Olfaction

`Ball` inherits `BaseArena.get_olfaction`, which returns `np.zeros((0, 2))`, so
`obs["odor_intensity"]` comes back empty. `OdorArena.get_olfaction` is pure geometry over
three attributes and carries no dependency on that class's ground plane, so it transplants
verbatim. `OdorBall` does not inherit from both -- both call `BaseArena.__init__`, and
`OdorArena` adds a ground plane that would sit inside the ball.

Measured, source on the x axis, shape `(1, 4)` throughout:

| source distance | 1.0 | 2.0 | 5.0 | 10.0 |
|---|---|---|---|---|
| mean intensity | 1.068 | 0.433 | 0.055 | 0.012 |

Clean inverse-square gradient. The fly is tethered, so the source moves, not the fly.

## Cost

**107 s** for the whole script: 9 calibration heights x 3000 steps, 6 amplitudes x 2 seeds
x 6000 steps, 4 odour probes. About 750 MuJoCo steps/s, ~13x slower than realtime,
unchanged from the earlier measurement. The PRD's ~30 h phase-5 estimate stands.

## Review fixes, 2026-09-20

A code-review pass found three guards in this phase that looked like protection and were
not. All are fixed and the numbers above are unchanged (`BALL_POS_Z = -4.75` is still the
pick, now for a defensible reason).

1. **The inertia fix could silently no-op.** The loop that sets `diaginertia` had no check
   that it found an `<inertial>` element. If flygym ever drops it, `OdorBall` would still
   construct, `ball_inertia` would still read 0.634, and the ball would quietly be back on
   the 1e-12 floor. Now asserts exactly one element; verified by removing the element and
   watching it fire.
2. **The penetration guard rejected nothing, and was measuring the wrong thing.** It capped
   peak contact force at 2x the median of the contacting heights - but those cluster at
   41.7-49.7, so the cap was 86 and unreachable. Worse, force cannot detect penetration
   here at all: it is dominated by the adhesion force (40) and barely moves while `ncon`
   runs 6 to 38 over the same range. The bound is now on contact COUNT, at 2x the
   lightest real contact, and it rejects -4.70, -4.65, -4.60 and -4.55.
3. **Height ranking used a metric that wraps.** `total_rotation()` is `2*arccos(|q0|)`,
   which saturates at pi - and the pre-inertia-fix runs already hit 3.116 rad. Ranking now
   uses the integral of the signed run speed. Note it must be SIGNED: integrating
   `|speed|` rewards a ball being shaken rather than driven, and on the first attempt it
   selected -4.650, where the fly is buried (ncon 36) and the drive curve is non-monotone
   with a 1.7 rad/s free-spin at zero drive.

A fourth item was documentation: the `RUN_AXIS` comment claimed `wheel_smoke.py` verified
the axis empirically, and it did not. It does now (`check_run_axis`), and the gate line
carries an `axis=` field. Measured margin over the runner-up axis is 2.99x.

## Open

1. The dead zone below CPG amplitude 0.4. Worth knowing whether a slightly deeper ball or
   a longer stride removes it before phase 4 tunes the DN -> CPG mapping against it.
2. Coast of 0.82-0.90 rad/s after high-amplitude drive, against a signal of 0.29-0.44.
   Not free-spin (zero at zero drive) but it means the readout has a lag; phase 5 should
   measure over windows long enough that it washes out, or subtract it.
3. Whether to report the flygym `Ball` inertia bug upstream. It is a genuine defect and
   the fix is one attribute.
