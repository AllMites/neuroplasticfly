# Closed loop: it runs, and it shows the descending pathway is nearly severed

Phase 3 of the reel-5 PRD. The loop is built and mechanically correct. The headline is
not the plumbing, it is what the plumbing revealed: **the regime that buys odour
separation leaves almost nothing coming out of the descending neurons.**

Code: `gpu_sim.py` (state carry-over), `flywatch/body_worker.py`, `loop/bridge.py`.
Tests: `regime/test_carry.py`, `loop/test_bridge.py`.
Brain runs in `flychess/.venv`; bodies run under `../flygym/.venv`.

## What was built

    odour sensors -> ORN drive -> brain -> DN rates -> CPG -> physics -> ball turns
        -> virtual displacement -> odour sensors ...

N body processes step MuJoCo in parallel, then block while the coordinator makes **one**
batched `run_batch` call for all arms. Independent per-arm loops were rejected: the body
parallelises across processes (10.2x at 15) but the brain does not, costing 1.72 s per
sim at batch 1 against 0.119 s at batch 32, so N independent loops would serialise on
the GPU and make the brain the bottleneck.

## 1. The brain had no memory between calls

`run_batch` rebuilt `v, g, r, a` **and both delay deques** on every call, so a tick loop
would have restarted the brain from rest several times a second, re-running its ignition
transient each time. Carry-over is now opt-in (`state=`, `return_state=`) and **exact**:
three chained 100 ms calls give byte-identical counts to one 300 ms call.

Two traps, both caught by tests rather than by luck:

- **It is six pieces of state, not four.** `pending` and `apl_pending` are the 1.8 ms
  synaptic delay lines. Dropping them deletes every in-flight spike at each tick
  boundary, which reads as a slightly quieter brain rather than as a bug.
  `test_carry.py` has a negative test that resumes with the delay line cleared and
  asserts the result *diverges* -- so the equality check above cannot pass vacuously.
- **The counter RNG derives its stream from the step index**, restarting at 0 each call.
  Resuming without a cumulative offset replays identical Poisson draws every tick: a
  periodic artefact at exactly the tick frequency, which is the worst possible confound
  for a rhythmic locomotion experiment. The state carries a step offset and a test
  asserts two consecutive ticks are not bit-identical.

## 2. A tethered fly cannot smell its own movement

Found by reading the worker's own self-test output: the odour reading was
`0.0508, 0.0512, 0.0589, 0.0591` on every tick, whatever the fly did. Obvious in
hindsight -- a tethered fly never translates, so a world-fixed odour source is at a
constant distance forever. The PRD's environment-loop argument ("running increases the
odour, so running is reinforced") cannot work on a fixed rig.

Fixed the way real tethered closed-loop experiments do it: integrate ball rotation into
a **virtual displacement** and move the world relative to the animal.
`OdorBall.set_odor_source` moves the odour geometry only -- the MJCF, the physics and
the contact set are untouched. Verified: source at 5.0 reads 0.05, moved to 2.0 reads
0.41.

## 3. The finding: ELN_NEGATE nearly severs the descending pathway

Measured under the phase-1 operating point (`ELN_NEGATE` on, `PN_KC_GAIN = 8.0`),
driving both CS channels, 300 ms:

| ORN drive | KC active | MBON active | DN mean | DN active |
|---|---|---|---|---|
| 20 Hz | 0.0655 | 4 | **0.000 Hz** | **0 of 1317** |
| 40 Hz | 0.0881 | 11 | **0.000 Hz** | **0 of 1317** |
| 80 Hz | 0.1055 | 24 | 0.223 Hz | 56 of 1317 |
| 150 Hz | 0.1122 | 33 | 0.959 Hz | 74 of 1317 |

Below ~80 Hz of ORN drive there is **no descending output at all**, and at the top of
the range it is 0.96 Hz mean from 74 of 1317 neurons. This is consistent with what phase
1 already measured but did not follow downstream: `ELN_NEGATE` drops central-brain
activity from 0.157 to 0.007-0.022. Un-merging the antennal lobe also removes a large
excitatory broadcast, and the mushroom body output has very little left to drive.

The first `DN_HZ_REF` in `bridge.py` was 12.0, an order of magnitude above anything
achievable, which pinned the CPG at its floor on every tick. It is now 1.0, set from the
table above. The odour -> ORN gain was likewise recalibrated from 120 to 2000 so the
fly's working range of intensities reaches the band where descending output exists at
all.

**This is the phase-4 question arriving early and in a sharper form.** The PRD asked
whether the DN -> CPG mapping is sensitive enough to carry a learned shift. The real
question is now whether there is enough descending signal in this regime to carry
anything. The trade-off `ELN_NEGATE` represents -- odour separation bought at the cost
of the descending pathway -- is not one the PRD had confronted.

No gains were cranked further to force visible motion. That is the failure mode this
project has caught twice already.

## 3b. Endless corridor, and why the odour map had to go logarithmic

The first virtual world let the fly approach the source, pass it, and then watch it
recede for the rest of the trial -- so the reward contingency ("running gets you more
odour") only held for the first few seconds of a 20 s run. Replaced with an endless
corridor (user's suggestion): within `CORRIDOR_NEAR` the source respawns at
`CORRIDOR_FAR` and an **arrival** is counted.

Two things fall out of it, both good. The arrival is the natural place for phase 5 to
deliver the US. And the arrival COUNT is a much more legible behavioural readout than
radians of ball rotation -- "it reached the smell six times" beats "the ball turned
0.44 rad/s".

The corridor immediately exposed a fault in the odour map. Intensity spans **36x** across
the corridor (0.028 at the far end to 1.0 at arrival), but the usable ORN window in this
regime is only **1.9x**: below ~80 Hz there is no descending output at all, and above
~150 Hz Kenyon-cell recruitment has saturated. A linear map cannot fit 36 into 1.9, and
the first one did not -- it pinned the drive at the ceiling for the whole second half of
every approach, so the fly got no gradient information over exactly the stretch where
the contingency needs it:

| virtual x | 0.5 | 1.5 | 2.5 | 3.5 | 4.5 | 5.0 |
|---|---|---|---|---|---|---|
| linear map, ORN Hz | 65.6 | 97.6 | **150.0** | **150.0** | **150.0** | **150.0** |

Replaced with a logarithmic map, which is also the more faithful one: real ORNs encode
concentration log-linearly at roughly 30-60 Hz per decade, and this uses 42.

| distance (mm) | 6.0 | 5.0 | 4.0 | 3.0 | 2.0 | 1.5 | 1.0 |
|---|---|---|---|---|---|---|---|
| log map, ORN Hz | 84.9 | 91.5 | 99.6 | 110.1 | 124.9 | 135.4 | 150.0 |

Monotone across the whole corridor, saturating only at the last millimetre.

**The wrap is still a sensory discontinuity** and should be treated as one. Under the log
map it is a 150 -> 84.9 Hz step (1.77x) rather than the 24x the linear map would have
given, but it recurs at a frequency set by how fast the fly runs, and anything periodic
at a behaviour-linked frequency is a confound -- the same species as the RNG-restart trap
above. Analysis should drop the tick after an arrival, or verify the effect is not
carried by it. A periodic lattice of sources, several spaced a corridor apart and all
shifting together, would remove the step entirely and is the obvious upgrade if it bites.

## 4. Mechanical correctness

`loop/test_bridge.py`:

- **Deterministic**: the same seed twice gives an identical trajectory.
- **Arms isolated**: arm 0 at seed 0 behaves identically alone and alongside three other
  arms in the same batched call. This is the test that matters. If arms leaked through
  the batch, every control arm in phase 5 would be worthless, and the failure is
  invisible in any single-arm test.
- **Seeds distinct**: arms differ from each other, so the isolation check is not vacuous.

## 5. Lock-step cost

| | steps/s |
|---|---|
| bare body, 1 process | 837 |
| bare body, 8 processes | 6,163 |
| bare body, 15 processes | 8,541 |
| **closed loop, 4 arms** | **2,357 aggregate (589/arm)** |

Lock-step retains about **70%** of single-process per-arm throughput. That is the
synchronisation overhead the PRD flagged as unmeasured. It is a real cost but not a
disqualifying one; the parallel win survives.

## Open

1. **Whether there is enough descending signal to carry a learned effect.** Phase 4's
   question, now the project's central risk. If a learned `dw` cannot move a DN
   population that is 56-74 neurons firing under 1 Hz, the behavioural claim fails
   regardless of how good the plasticity is.
2. Whether a middle regime exists -- partial `ELN_NEGATE`, or negating fewer eLNs --
   that keeps enough odour separation while leaving the descending pathway intact. The
   two properties currently trade off and nothing has looked for the knee.
3. The authored maps in `bridge.py` (odour -> ORN Hz, DN -> CPG, virtual-displacement
   gain) all need disclosing in the pinned comment beside the VNC stand-in, the fly-hash
   graft's replacement, and `PN_KC_GAIN`.
4. Tick length is 100 ms, chosen because per-step cost is flat (~500 us/step regardless
   of `t_run`) so it is free relative to 300 ms. Sensorimotor latency is therefore
   100 ms, better than the 300 ms the PRD assumed.
