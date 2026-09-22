# Plastic mushroom body: song conditioning on the whole-brain fly (design)

Date 2026-09-19. Approved by user same day. Evidence in
`fly/.claude/PRPs/reports/plasticity-exploration-2026-09-19.md`.

## Goal

One whole-brain FlyWire v783 LIF fly whose KC->MBON synapses change under a dopamine-gated
rule, so that after pairing a song with punishment or reward its measured behaviour toward
that song changes, and stops changing when the dopamine neurons are lesioned. The brain's
synaptic state persists across sessions and reels: one brain that accumulates experience.

Deliverable next week: reel 4 ("I taught the fly to hate Misery") plus the repo state that
produced it. Later (approach A): replace the authored song->KC path with the real sensory
path once the ignition problem is solved.

## Non-goals

- No gradient training of any weight (Wang 2026 route rejected).
- No plasticity outside KC->MBON.
- No fix for brain-wide ignition under olfactory drive (separate project).
- No body simulation (flypet/flybody) in this iteration; readout is neural.

## Substrate

- Matrix: `flychess/data/brain_gpu_v783fix.npz` becomes `brain_gpu.npz`. Old file renamed
  `brain_gpu_badbuild_2026-09-16.npz`, kept only to reproduce reels 1-3.
- `gpu_sim.py`: nnz assert becomes a check against the value stored in the npz
  (`n_edges` field added to the blob). `verify_gpu.py` re-run once; result logged.
- `WHAT_IS_REAL.md` gets a dated correction paragraph: what was wrong in the old matrix,
  what changed, that reels 1-3 numbers are superseded. Same text goes into a reply under
  each reel's pinned comment (phase 5 of the reel, not this spec).
- Neuron order = annotations sorted by root_id; `data/root_ids_sorted.npy` maps index->id.

## Components

### 1. `learn/fingerprint.py` — song to Kenyon cell drive (AUTHORED, disclosed)

Input: the per-frame 12-band log-spectrum already produced by `flywatch/sim_song.py`
(`audio_drives` path). Output: per frame, a (kc_idx, rate) drive.

Method: fly hash (Dasgupta, Stevens, Navlakha 2017). A fixed random binary projection
M [12 x 5177], each KC samples 4 of the 12 bands (seeded, saved to
`data/fingerprint_M.npz`, never regenerated). Per frame: y = M^T x, keep the top 5%
(259 KCs), drive them at `KC_HZ` (default 50 Hz, authored). All other KCs undriven.
Frames update every 20 ms as in `sim_song.py`.

Why: the real ALPN->KC->APL path erases stimulus identity in this LIF (Jaccard 0.94-0.996)
and audio never reaches KCs at all. Fly hash is the fly's own sparse-coding algorithm, gives
5% sparsity by construction, and makes similar songs overlap (generalisation is testable).

Check: KC active fraction per frame in [0.04, 0.06]; Jaccard(Misery, Sky High) reported;
no ignition (central active fraction < 0.10 with fingerprint + audio drive on).

### 2. `learn/plastic.py` — the rule and the state

Plastic set: the 18,674 KC->MBON edges (row = KC, col = MBON) located once by cell_class
and stored as flat offsets into `sim.data` (`data/plastic_offsets.npy`).

Compartment table (AUTHORED, from Aso et al. 2014, ~40 rows): MBON type -> compartment,
DAN type -> compartment, DAN valence (PAM = reward, PPL1 = punishment). Stored as
`learn/compartments.json`. MBONs or DANs missing from the table get no plasticity.

Rule, applied once per trial (300 ms window) from that trial's spike counts:

```
e[kc, mbon]   = KC_rate[kc] * (KC->MBON edge exists)            # eligibility
d[mbon]       = DAN_rate in that MBON's compartment, by valence   # dopamine
dw[kc, mbon]  = -eta * e * d                                      # depression only
w             = clip(w + dw, W_MIN * w0, w0)                      # never above baseline
w            += lam * (w0 - w)                                    # slow recovery
```

Depression-only with recovery is the standard model (Bennett 2021, Hige 2015). eta, lam,
W_MIN authored; defaults eta 1e-3 per Hz*Hz, lam 0.01 per trial, W_MIN 0.1. Two flags:
`lesion="none"|"pam"|"ppl1"|"all"` zeroes the corresponding d; `frozen=True` skips the
update (baseline arm).

State: `brain_state/<name>/dw.npy` (18,674 float32 deltas vs w0), `log.jsonl` (one row per
trial: song, US, lesion, eta, KC/MBON/DAN summary rates, readout values, sha of dw). Loading
a state = w0 + dw written into `sim.data` at the offsets. `w0` is recomputed from the npz,
never stored. State names are dated (`v1_2026-09-2x`); a reel records which state it used.

### 3. `learn/condition.py` — protocol runner

One trial = one 300 ms `run_batch` with drives: song fingerprint + song audio (JO drive as
in `sim_song.py`) + optional US. Batch dimension = arms run in parallel with different
seeds and different dw tensors (arms are independent; loop over arms if VRAM says so).

US first tries the real pathway: sugar GRNs (`cell_sub_class=sugar/water`) at 150 Hz for
reward, bitter GRNs at 150 Hz for punishment; check that PAM (reward) / PPL1 (punishment)
rates rise above baseline in the same trial. If either does not, fall back to driving PAM or
PPL1 directly at 100 Hz, and the fallback is recorded in the log and disclosed.

Protocol (defaults, all CLI flags):

```
baseline   : 5 trials each song, frozen
train      : N=30 trials alternating Misery+punish, SkyHigh+reward
test       : 5 trials each song alone, frozen
controls   : (a) lesion=all, same train; (b) reversed pairing; (c) novel song
             (Mozart) test after train; (d) frozen throughout
```

Readout per trial: MBON avoidance index = mean rate of avoidance-compartment MBONs minus
approach-compartment MBONs (compartment table gives the sign); DN rates for DNp01 (escape),
DNg29/DNg84 (grooming), DNa02 (walk) per side. Which DN goes on screen is decided from the
data, not before.

Outputs: `results/condition_<state>.json` (curves per arm), `results/condition_<state>.png`
(dose-response), and the updated brain state.

### 4. `gpu_sim.py` changes

- nnz assert reads `n_edges` from the npz.
- Arms with different dw run as separate `run_batch` calls after writing dw into
  `sim.data` via one new `set_plastic(offsets, values)` helper. Everything else untouched.

## Data flow

```
song.wav -> bands (sim_song) -> fingerprint (KC drive) + JO drive
                                        v
   sugar/bitter GRN drive ------> run_batch (300 ms) -> counts
                                        v
                 plastic.update(counts) -> dw -> sim.data     (unless frozen/lesion)
                                        v
                 readout(counts) -> log.jsonl / curves
```

## Error handling

- Fingerprint drive that ignites the brain (central > 10%) aborts the run with the number.
- dw hitting W_MIN on > 50% of edges aborts (eta too high).
- State load refuses a dw whose length or sha does not match the log.
- Real-US check failing falls back, never silently: log field `us_path = "grn"|"dan"`.

## Testing

- `learn/test_plastic.py` (single file, no framework): (1) rule on a 3-KC/2-MBON toy with
  hand-computed dw; (2) lesion arm produces dw == 0; (3) clip and recovery bounds; (4)
  fingerprint sparsity 4-6% and determinism across calls.
- End-to-end acceptance (the one assert in `condition.py --check`): after train, avoidance
  index for Misery rises and for Sky High falls relative to baseline by more than the
  baseline SD, and the lesion arm moves by less than the baseline SD.

## Disclosure (goes in the pinned comment, mirrors gain-3 disclosure)

Authored: song->KC fingerprint (fly hash, not the fly's ear), KC_HZ, eta/lam/W_MIN,
compartment table, US fallback if used. Real: the 139,248-neuron wiring (corrected v783),
the LIF dynamics, the 18,674 KC->MBON synapses that change, the PAM/PPL1 gating, every
readout rate.

## Schedule

Day 1: matrix adoption, verify_gpu, fingerprint + ignition check. Day 2: plastic.py +
test file. Day 3: condition.py, real-US check, first curves. Day 4: controls, pick DN,
freeze state v1. Day 5: reel 4 render (existing pipeline, HANDOFF-reel3 rules). Preprint
outline and repo README are after the reel.

## Open after this spec

- Which DN carries the behaviour: decided Day 3 from data.
- Whether generalisation to a novel song is shown in reel 4 or reel 5.
