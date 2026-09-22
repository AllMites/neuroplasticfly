# Phase 4 — DN → CPG sensitivity

Date: 2026-09-20
Script: `flychess/loop/dn_sensitivity.py` (brain only, no body, ~3 min)
Regime: `ELN_NEGATE = True`, `PN_KC_GAIN = 8.0`, CS = `ORN_DC2` + `ORN_D`, 5 seeds,
300 ms per arm, ORN rate from the bridge's log map at three corridor positions.

## Verdict

**PASS, with two constraints that reshape phase 5 and one that reshapes the reel's copy.**

The readout is alive: a KC→MBON weight change moves whole-brain DN mean by up to
0.95 Hz — the full 0.4–1.0 CPG band — and clears 2 seed standard deviations at all
three corridor positions. The mapping does **not** need re-deriving.

But:

1. **Condition v1's `dw` does not transfer.** It is flat (0/3 positions).
2. **The usable depression band is narrow.** Graded to f ≈ 0.25, then a cliff.
3. **Only punishment is visible.** Reward conditioning produces nothing.

## A. Does any `dw` move the descending output?

| pos | ORN Hz | arm | DN mean Hz (sd/5) | ΔDN | amp | Δamp |
|---|---|---|---|---|---|---|
| far | 85.0 | none | 0.5432 (0.2255) | — | 0.726 | — |
| far | 85.0 | max | 0.0202 (0.0000) | −0.5229 | 0.412 | −0.314 |
| far | 85.0 | cs | 0.0202 (0.0000) | −0.5229 | 0.412 | −0.314 |
| far | 85.0 | v1 | 0.6338 (0.1799) | +0.0906 | 0.780 | +0.054 |
| mid | 110.3 | none | 0.8540 (0.0660) | — | 0.912 | — |
| mid | 110.3 | max | 0.0314 (0.0047) | −0.8226 | 0.419 | −0.494 |
| mid | 110.3 | cs | 0.0314 (0.0047) | −0.8226 | 0.419 | −0.494 |
| mid | 110.3 | v1 | 0.8150 (0.0532) | −0.0390 | 0.889 | −0.023 |
| near | 150.0 | none | 1.0190 (0.0673) | — | 1.000 | — |
| near | 150.0 | max | 0.0704 (0.0109) | −0.9486 | 0.442 | −0.558 |
| near | 150.0 | cs | 0.0704 (0.0109) | −0.9486 | 0.442 | −0.558 |
| near | 150.0 | v1 | 0.9881 (0.0315) | −0.0309 | 0.993 | −0.007 |

`max` floors all 18,674 plastic edges; `cs` floors only the 1,916 whose presynaptic
KC fires to the odour. **They are identical to four decimals at every position.**

That is the expected result, not a bug — and it was worth checking, because
"identical to four decimals across a 10× change in the thing being varied" is exactly
the signature that exposed the flygym ball-inertia bug in phase 2. Here it is correct:
the rule is `dw = -eta · KC_rate · DAN_rate · w0`, so a silent KC's edges never move
however long you train, and a weight change on an edge carrying no spikes changes
nothing downstream. **The realistic ceiling for odour conditioning equals the absolute
ceiling.** 570 of 5,177 KCs fire (11.0%, consistent with phase 1's 5.4% at a lower
drive), touching 1,916 of 18,674 plastic edges.

## B. Why v1 is flat — wrong edges, not too small

v1 moved 1,366 edges to a mean of −0.743 of `w0`. That is deep. But only **151 of them
(11.1%) are CS-driven**, i.e. 7.9% of the 1,916 edges this odour can reach.

v1 was learned on the **song** paradigm — JO drive plus an authored KC fingerprint.
The KCs it depressed are almost entirely silent under `ORN_DC2` + `ORN_D`. Scaling v1
up to `max`'s magnitude (arm `v1big`, run during investigation) stayed flat at
|ΔDN| ≤ 0.051, confirming magnitude is not the problem.

**Consequence for phase 5: it must train on the odour CS itself. Reusing `brain_state/v1`
would produce a null result that looks like "learning does not work" and is actually
"learning was done on a different cue."**

## C. Dose-response — graded, then a cliff

Mid corridor, 110.3 Hz ORN, CS edges floored by fraction f:

| f | DN mean Hz (sd) | amp |
|---|---|---|
| 0.00 | 0.8540 (0.0660) | 0.912 |
| 0.10 | 0.7993 (0.0512) | 0.880 |
| 0.25 | 0.6560 (0.1133) | 0.794 |
| 0.50 | 0.0309 (0.0040) | 0.419 |
| 0.75 | 0.0289 (0.0034) | 0.417 |
| 1.00 | 0.0314 (0.0047) | 0.419 |

Usable, graded range is **f ∈ [0, ~0.35]**. Somewhere between 0.25 and 0.50 the
descending pathway shuts off and the CPG pins at `AMP_MIN`. Past that point more
training buys nothing and the readout is saturated.

The fly does not stop — `AMP_MIN = 0.4` still walks — but every further increment of
learning is invisible.

**Consequence for phase 5: `eta × trials` must be tuned to land depression below ~1/3
of full. Overtraining flattens the very effect the reel is about.** Verify by running
the dose curve against the achieved `dw` before committing to a trial count.

## D. The sign problem — only punishment is visible

1,016 of the CS edges land on approach-MBONs, 900 on avoid-MBONs. A punish US
depresses approach-MBON edges; a reward US depresses avoid-MBON edges.

| sel | f | DN mean Hz (sd) | ΔDN | amp |
|---|---|---|---|---|
| none | — | 0.8540 (0.0660) | — | 0.912 |
| approach | 0.25 | 0.4561 (0.2562) | −0.3979 | 0.674 |
| approach | 0.50 | 0.1919 (0.3179) | −0.6621 | 0.515 |
| approach | 1.00 | 0.1999 (0.3379) | −0.6540 | 0.520 |
| avoid | 0.25 | 0.8206 (0.0372) | −0.0334 | 0.892 |
| avoid | 0.50 | 0.8646 (0.0363) | +0.0106 | 0.919 |
| avoid | 1.00 | 0.8524 (0.0406) | −0.0015 | 0.911 |

**The entire effect is carried by approach-MBON edges.** Avoid-MBON depression is
inside noise at every dose, and its sign is not even consistent (−0.033, +0.011,
−0.002). In this regime those MBONs have no measurable descending influence, so no
re-derived readout can extract a reward signal that is not present in DN at all.

Note also the variance: approach at f ≥ 0.25 has sd 0.26–0.34 against a 0.066 baseline.
The effect is **bistable across seeds** — some collapse, some hold. At n = 5 the SEM is
0.115 and ΔDN/SEM ≈ 3.5, so it is detectable **as a group difference across seeds, not
per fly**. Phase 5 should keep 5 seeds minimum and report the per-seed spread, not just
the mean.

### What this does to the reel

The working direction is: **the fly learns the odour predicts punishment and slows
down.** Learning *reduces* descending drive.

"I taught a fly to run in a hamster wheel for dopamine" — reward making it run harder —
is **not supported by this measurement**. The reward pathway is silent in DN.

Two honest options, both a narrative call rather than a technical one:

- **Reframe to the punishment direction.** "I taught a fly that a smell meant trouble,
  and it slowed down." Fully supported, strong effect, clean controls.
- **Keep the running-harder story only if phase 5 finds it in the body.** The steering
  channel was checked (section E) and is silent for reward too, so the remaining place
  it could hide is arrival count via a route this brain-only probe does not see. That is
  a new hypothesis, not a result.

The "misery escape signal drove the fly to run harder" joke sits on the reward framing
and would need rewriting or a punishment-flavoured equivalent.

## What was NOT measured

- ~~The turn term.~~ Measured after the fact -- see section E.
- **Anything through the body.** No physics ran. The Δamp column is the bridge's
  `dn_to_amp` arithmetic, not measured ball rotation. Phase 2's drive curve maps amp to
  ball speed; the two have not been composed end to end.
- **Whether attractive odour raises forward drive pre-training** (in the PRD's phase-4
  scope). The `none` rows do show DN mean rising monotonically with proximity —
  0.543 → 0.854 → 1.019 Hz from far to near — so the fly does drive harder as the source
  approaches, before any learning. That is the baseline approach behaviour the reel
  needs, and it is present.

## E. The turn term — same story, plus a defect

Measured after the first draft of this doc flagged it as the one gap that could
overturn D. It does not: DNa mean − DNp mean, mid corridor, 110.3 Hz ORN.

| sel | f | turn Hz (sd) | Δ vs none |
|---|---|---|---|
| none | — | +3.6649 (0.4191) | — |
| approach | 0.25 | +1.6958 (1.3040) | −1.9691 |
| approach | 0.50 | +0.5157 (1.1491) | −3.1491 |
| approach | 1.00 | +0.6865 (1.4803) | −2.9784 |
| avoid | 0.25 | +3.5437 (0.1990) | −0.1211 |
| avoid | 0.50 | +3.9305 (0.3114) | +0.2657 |
| avoid | 1.00 | +3.6608 (0.5791) | −0.0041 |

Approach-MBON depression moves the turn term by −1.97 to −3.15 Hz against a 0.419
baseline sd. Avoid-MBON depression moves it by −0.12, +0.27, −0.00 — inside noise, sign
inconsistent, exactly as in the forward channel. **The reward pathway is silent in both
channels. The sign verdict in D stands.**

### The defect it exposed

The resting turn term is **+3.665 Hz, not zero**. `bridge.dn_to_amp` divided it by
`DN_HZ_REF = 1.0` and clipped to [−1, 1], so it was **pinned at the clip on every tick**:
the untrained fly steered hard over for the entire trial instead of running straight.
Every phase-3 trajectory has this in it.

Fixed in `loop/bridge.py`:

- `TURN_HZ_BASE = 3.665` subtracted, so zero means straight ahead and the term can swing
  both ways.
- `TURN_HZ_REF = 2.0` sets how many Hz of asymmetry counts as full lock.
- The term is **gated on the forward drive**. A silent brain reads 0 Hz asymmetry, which
  is −`TURN_HZ_BASE` from rest and would otherwise lock the steering hard the other way
  — the first version of the fix did exactly that. No descending drive, no steering
  command.

`loop/test_bridge.py` still passes (determinism, arm isolation under batching, seed
distinctness, throughput); its assertions are relative, so they never caught this.

Both constants are properties of *this* brain under *this* drive. Re-measure if the
regime constants change.

## F. Phase 5 must settle the far end first

The bridge selftest runs the corridor from `CORRIDOR_FAR = 6.0` mm, where the log map
gives ~85–91 Hz ORN. At that drive DN mean is **0.5432 Hz with sd 0.2255 over 5 seeds** —
the largest relative spread anywhere in this probe.

**Correction, added after the phase-4 code review.** This section originally also cited
the bridge selftest, whose two arms sat at 0.00 Hz DN and never started moving. That was
not the knee — it was a bug. The selftest constructed `Loop` with a one-column peak table,
so only `ORN_DC2` was ever driven and `ORN_D`, half the CS pair, was dark;
`odour_to_drive` skipped it silently. With both channels live the same selftest runs at
0.6–1.3 Hz DN and the amplitude climbs 0.40 → 0.64 over six ticks. The deadlock evidence
is withdrawn.

What survives is the measured spread: at 85 Hz the sd is 0.226 against 0.066 at 110 Hz, so
the far end is still noisier and still nearer the knee than the rest of the corridor. That
is a reason to check `ORN_HZ_AT_REF`, not a reason to expect a stall.

`ORN_HZ_AT_REF = 85.0` was chosen as "just above the descending-output threshold". It is
too close to it: at mid corridor (110.3 Hz) the sd collapses to 0.066, an order of
magnitude tighter. The far end is on the knee.

This is a deadlock risk, not a cosmetic one — a fly that produces no descending output at
the corridor's start never approaches, so it never reaches the drive where the brain
works. **Phase 5's first action should be to raise `ORN_HZ_AT_REF` until the far end sits
in the reliable band and re-run the dose curve there**, not to start collecting arms.
Not changed here: picking a new value without measuring the resulting curve is guessing,
and the measurement belongs with the protocol that depends on it.

## G. Why the reward channel is dead, and whether it can be fixed

Asked after phase 4 closed: can the severed reward pathway be repaired rather than
written around? Traced it to a cause, attempted the principled fix, and the fix failed.

### The cause: APL crushes the avoid-MBONs

| group | n | rate (none) | firing | arriving exc | arriving inh | **net** |
|---|---|---|---|---|---|---|
| approach | 39 | 28.74 Hz | 20/39 | +14,644 | 8,030 | **+6,614** |
| avoid | 18 | 0.81 Hz | 7/18 | +33,011 | 58,662 | **−25,651** |

The avoid group is not disconnected and not under-driven. It holds **2.5× the net
excitatory weight per cell** and receives **2.25× the arriving excitation**, mostly from
KCs (28,566 vs 12,193). It is drowned: **72% of its inhibition — 41,990 of 58,662 — comes
from APL**, against 5,119 onto the approach group. An 8.2× asymmetry.

Depression does reach them (flooring their CS edges takes 0.81 → 0.00 Hz, complete). There
is simply almost no output to remove, so nothing downstream registers it.

Ruled out along the way:
- **not wiring to DN** — direct MBON→DN reach is comparable (4 edges |w| 22 approach,
  3 edges |w| 16 avoid)
- **not homeostatic normalisation** — `norm_scale` is exactly 1.0 for every MBON in both
  groups (`NORM_TOTAL_TARGET` is 0.0)
- **not only opponency** — silencing the approach group lifts avoid from 0.81 to 2.07 Hz,
  a real 2.5× effect but nowhere near the 35× gap

### The attempted fix: make APL biological

The default APL here **spikes**, at ~338 Hz. Real APL is non-spiking, and `gpu_sim`
already carries the graded forms. So the more faithful model was also the candidate
rescue — not a fudge.

A first 5-seed screen looked like a rescue: `dDN avoid = +0.2106` under graded
subtractive APL, **positive**, i.e. reward depression *raising* descending drive, which is
the direction the original "ran harder" story needs. At 8 seeds with a dose curve it does
not survive:

| APL | KC% | Jaccard | DN base (sd) | f | ΔDN approach | ΔDN avoid |
|---|---|---|---|---|---|---|
| spiking (current) | 11.0 | 0.060 | 0.836 (0.073) | 0.25 | −0.400, 4.0 SEM | −0.028, 0.8 SEM |
| | | | | 0.50 | −0.705, 7.3 SEM | −0.002, 0.1 SEM |
| | | | | 1.00 | −0.701, 6.9 SEM | −0.010, 0.3 SEM |
| graded subtractive | 10.6 | 0.056 | 0.417 (0.298) | 0.25 | −0.386, 3.7 SEM | +0.138, 1.1 SEM |
| | | | | 0.50 | −0.386, 3.7 SEM | +0.134, 1.0 SEM |
| | | | | 1.00 | −0.386, 3.7 SEM | +0.134, 1.0 SEM |

**Reward stays inside noise at 1.0–1.1 SEM, and it is not graded** — +0.138, +0.134, +0.134
is a flat line, not a dose-response. The 5-seed +0.2106 was a fluctuation.

Graded subtractive is also worse everywhere else that matters:

- baseline DN **halves** (0.836 → 0.417), cutting the dynamic range
- baseline noise **quadruples** (sd 0.073 → 0.298)
- the approach effect **loses its dose-response** — identical to 3 dp at f = 0.25, 0.50
  and 1.00, where spiking APL still grades −0.400 → −0.705

Graded divisive was screened too: at `APL_DIV_SCALE = 11.75` reward reaches only +0.039,
and at 6.0 the whole brain goes quiet (DN 0.022 Hz).

Phase 1's gates survive either way — KC active 10.6–11.0%, pairwise Jaccard 0.056–0.060 —
so this is not a sparsity trade-off. Graded APL simply does not buy the reward channel.

**Decision: stay on spiking APL.**

### Is the APL asymmetry a data bug?

Checked, and it does not look like one. Two APL cells, 26 edges onto approach-MBONs
(|w| 603, ~23 per edge) and 21 onto avoid-MBONs (|w| 2,277, ~108 per edge). The per-synapse
weight is 4.7× heavier onto the avoid group and the per-cell total 8.4×, which matches the
arriving-current asymmetry exactly. These are connectome synapse counts on small edge
sets, and that much variation is ordinary. Not the pipeline.

Flagging rather than chasing: confirming it against the raw Zenodo export would settle it,
and it belongs with the existing open item on ALPN degrees (DA3 recruits zero KCs, DA2
only five) — same family, same check.

### Consequence

The reward direction is not recoverable by any knob tested. **Punishment framing is not a
fallback, it is the only supported direction**, and section D's copy guidance stands.

## H. An authored strength lever on APL → MBON

Asked after G: if APL is what silences the avoid-MBONs, can a strength lever on those
synapses restore the reward channel? There is precedent — `PN_KC_GAIN = 8.0` is exactly
this move, an authored multiplier on one edge class, introduced in phase 1 because the
ALPN→KC pathway was too weak to function.

Script: `flychess/loop/apl_mbon_gain_probe.py`, 8 seeds, mid corridor, spiking APL.

Two design choices make the answer trustworthy rather than manufactured:

- The gain is applied **uniformly to every APL→MBON edge**, not selectively to the avoid
  group. A knob tuned only on the cells whose silence is the problem would produce a
  finding about the knob. A uniform gain is a falsifiable claim about APL's MBON output
  strength in general. (The avoid-selective version is run last, labelled, for contrast.)
- The lever is scoped to **MBON targets only**; APL→KC is untouched, so phase 1's sparsity
  gate is insulated by construction. KC% is reported to confirm it, and it holds at
  11.0–11.1% across the whole sweep.

| APL→MBON gain | KC% | appr Hz | avoid Hz | DN base | ΔDN approach f=.25 | ΔDN avoid f=.25 | ΔDN avoid f=1.0 |
|---|---|---|---|---|---|---|---|
| 1.00 (current) | 11.0 | 28.70 | 0.86 | 0.836 | **−0.400** 4.0σ | −0.028 0.8σ | −0.009 0.3σ |
| 0.50 | 11.1 | 36.07 | 18.31 | 1.045 | −0.051 2.3σ | −0.011 0.4σ | −0.099 2.1σ |
| 0.25 | 11.1 | 37.29 | 36.04 | 1.040 | −0.084 4.2σ | +0.051 1.9σ | −0.029 0.9σ |
| 0.10 | 11.1 | 37.29 | 44.42 | 1.012 | −0.105 8.6σ | +0.011 0.9σ | +0.062 3.3σ |
| 0.00 | 11.1 | 37.12 | 49.24 | 0.980 | −0.065 3.0σ | +0.060 2.4σ | **+0.136** 5.6σ |
| avoid-only 0.00 (cooked) | 11.1 | 25.64 | 52.45 | 0.848 | −0.031 1.3σ | +0.043 2.1σ | +0.081 2.6σ |

### It works on the cells

**Only 47 APL→MBON edges exist, 21 of them onto the avoid group, and those 21 gate the
entire reward channel.** Halving them takes the avoid group from 0.86 to 18.31 Hz;
removing them, to 49.24 Hz. That is worth recording independently of the decision: a
21-synapse bottleneck is a fragile place for a whole behavioural direction to live, and
it is the first thing to re-check if the connectome build is ever rerun.

### Three reasons it is not a win

**1. The baseline saturates the CPG.** DN base climbs 0.836 → 0.980 against
`DN_HZ_REF = 1.0`, putting amp at 0.988 against a 1.0 ceiling — the +0.136 reward gain is
clipped to nothing behaviourally. Comparing fairly means retuning `DN_HZ_REF` in each
regime so the baseline sits mid-band. Doing that arithmetic:

| regime | DN base | `DN_HZ_REF` for mid-band | effect | Δamp |
|---|---|---|---|---|
| gain 1.00, punishment | 0.836 | 1.67 | −0.400 | **−0.144** |
| gain 0.00, reward | 0.980 | 1.96 | +0.136 | **+0.042** |
| gain 0.00, punishment | 0.980 | 1.96 | −0.065 | −0.020 |

Punishment as it stands is **3.4× stronger** than the best reward effect the lever buys.

**2. It costs the punishment arm.** ΔDN approach collapses −0.400 → −0.065, a 6× loss.
The lever does not add a channel, it trades one for a weaker one.

**3. It is a lesion, not a strength setting.** Only 0.00 and 0.10 behave coherently. At
0.25 and 0.50 the reward effect is non-monotone and sign-flipping (+0.051 then −0.029;
−0.011 then −0.099) — noise dressed as a trend. A knob that works only at near-total
ablation of a real pathway is not tuning.

The cooked avoid-selective version is also **weaker** than the honest uniform one
(+0.081 vs +0.136), so selectivity would not even pay for the credibility it costs.

### The one genuine upside

At gain 0.00 the readout is **bidirectional**: punishment −0.065 at 3.0σ and reward +0.136
at 5.6σ, opposite signs, both significant. That is a cleaner experimental design than a
one-directional readout — reward and punishment become each other's controls, which is
a stronger design than a shuffle arm alone. The price is roughly 3.4× less signal.

Worth reconsidering only if phase 5's controls turn out weak and the bidirectional
structure would rescue them. Not worth it for the narrative alone.

### On actually *training* the lever

Making APL→MBON weights plastic and learning them was considered and rejected. KC→MBON is
the dopamine-gated synapse in this animal; APL→MBON is not. Learning it would be fitting
parameters until the desired answer appears, which is not simulated plasticity and could
not be disclosed as such. The authored-constant route is the defensible one, and it is
what was tested.

### Decision

**Keep `APL→MBON` gain at 1.0. Ship punishment.** The lever is real, reproducible and
documented; it trades a strong effect for a weak bidirectional one and requires ablating
a pathway that appears to be genuine connectome data.
