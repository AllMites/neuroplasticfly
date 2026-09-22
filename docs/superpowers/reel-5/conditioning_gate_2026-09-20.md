# Phase 5 gates: the far-end knee, and where a real trained dw lands

Two cheap brain-only gates before the behavioural arms, in the spirit of phase 4.
Scripts: `loop/orn_knee_probe.py`, `loop/conditioning_probe.py`.

## Gate 1 -- far-end ORN knee: PASS, no change

Phase 4 left this as the thing to settle first: DN mean 0.543 Hz with sd 0.226 at the
corridor's far end (85 Hz ORN), the widest spread in that probe, against sd 0.066
mid-corridor. A fly with no descending output where the corridor *starts* never
approaches, and the arms would collect trials that never began.

| ORN Hz | dist mm | DN mean (sd) | live seeds |
|---|---|---|---|
| 85 | 6.00 | 0.492 (0.216) | 8/8 |
| 95 | 4.56 | 0.696 (0.136) | 8/8 |
| 105 | 3.47 | 0.815 (0.077) | 8/8 |
| 115 | 2.64 | 0.908 (0.067) | 8/8 |
| 150 | 1.01 | 0.998 (0.068) | 8/8 |

All eight seeds drive at 85 Hz; the lowest single seed is 0.17 Hz, above the
0.1 * `DN_HZ_REF` floor below which the CPG sits at `AMP_MIN` regardless. The far end
is **noisy, not dead** -- cv 0.44 there against 0.05-0.08 further in. The fly starts at
amp 0.695 and accelerates as the odour rises, so no trial stalls. `ORN_HZ_AT_REF`
stays 85.0. The phase 4 warning was over-cautious.

## Gate 2 -- does a real trained dw land in the graded band: PASS at eta = 5e-6

Phase 4's dose curve floored a *fraction* of CS-driven edges outright. The learning
rule does something different: it depresses **all 1,916** of them partially. At equal
total depression budget those are not the same intervention, and the spread one is
worth about **3x** the floored one -- at eff f = 0.207 the artificial curve forecast
dDN ~ -0.20 and the trained dw delivers **-0.659**. Every edge contributes instead of
a subset doing all the work.

So the risk inverted. Not "the learned effect is too small to see" but "it saturates,
and the usable eta window is narrow".

Protocol: CS = DC2 + D at 110.3 Hz (3.0 mm, mid corridor), US = 12 punish DANs at
60 Hz, 10 trials, 5 seeds, `T_RUN` 300 ms. Lesion = same US, rule off (measured once;
it is eta-independent by construction, and asserted to move zero edges).

| eta | eff f | learn DN (sd) | dDN | SEM | shuffle | per-seed learn DN |
|---|---|---|---|---|---|---|
| 1e-6 | 0.021 | 0.843 (0.106) | -0.011 | 0.2 | 48% | 0.89 0.95 0.84 0.90 0.64 |
| 2e-6 | 0.041 | 0.761 (0.088) | -0.093 | 2.4 | 5% | 0.79 0.79 0.66 0.89 0.67 |
| 3e-6 | 0.062 | 0.745 (0.116) | -0.109 | 2.1 | 0% | 0.75 0.76 0.85 0.84 0.53 |
| **5e-6** | **0.104** | **0.536 (0.162)** | **-0.318** | **4.4** | **0%** | **0.64 0.80 0.43 0.44 0.37** |
| 7e-6 | 0.145 | 0.418 (0.246) | -0.436 | 4.0 | 3% | 0.27 0.71 0.61 0.03 0.47 |
| 1e-5 | 0.207 | 0.195 (0.324) | -0.659 | 4.5 | 0% | 0.04 0.84 0.04 0.03 0.03 |

**Read the per-seed column, not the mean.** At 1e-5 four seeds are pinned at the floor
and one is untouched: the mean of 0.195 describes no fly in the set. 7e-6 is still
ragged. Only at 5e-6 is every seed intermediate -- none floored, none at baseline --
which is what "graded" has to mean at the level of an individual animal.

Paired against the same seeds' unpaired controls (0.79 0.96 0.85 0.89 0.77), the
per-seed deltas at 5e-6 are **-0.15, -0.16, -0.42, -0.45, -0.40: five of five
negative.**

### Correction to the PRD amendment

Earlier in this phase the PRD's "learn effect in 5 of 5 seeds" success signal was
amended to say it was unreachable, generalising from phase 4's per-seed spread under
an *artificial* dw. That was wrong. The real rule at a correctly chosen eta gives 5 of
5. The original success signal stands and the amendment is reverted.

### Controls

Shuffle (CS and US on alternating trials) is flat at every eta: -0.005, -0.005, +0.000,
+0.000, -0.014, +0.003 -- 0-5% of the learn effect against a <= 30% bar, except at
1e-6 where learn itself is noise so the ratio is meaningless. Lesion is identical
across all six etas (0.854, sd 0.066), which is the check that the rule is genuinely
off in that arm rather than merely small.

## For the behavioural arms

- **eta = 5e-6**, 10 trials. Not `plastic.ETA` (1e-3), which saturates by a factor of
  200 -- at 1e-4 and above DN pins at 0.031 with sd 0.004 for every seed.
- The eta window is a real experimental parameter, not a default to inherit. 3e-6 is
  under 3 SEM and 7e-6 is already going bimodal; the usable span is roughly a factor
  of two wide.
- Effect direction is **down**: descending drive falls, so the fly slows. Punishment
  only -- see the phase 4 doc for why the reward direction is silent.
