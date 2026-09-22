# Plastic Mushroom Body: Song Conditioning Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A whole-brain FlyWire v783 LIF fly whose 18,674 KC->MBON synapses depress under PAM/PPL1 dopamine gating, so that pairing Misery with punishment and Sky High with reward changes its MBON/descending-neuron response to each song, with a dopamine-lesion arm that does not change.

> **Correction, during execution (2026-09-19):** this plan was first written with
> **26,841** plastic edges. That figure was KC -> *any* MBON type counted on the
> superseded `brain_gpu_badbuild_2026-09-16.npz`. On the corrected matrix that Task 0
> installs, restricted to the 19 MBON types in `learn/compartments.json` as the table's
> own rule requires, the count is **18,674** (measured; KC -> any MBON on the corrected
> matrix is 21,438, so 26,841 is unreachable). Every occurrence has been updated.

**Architecture:** Existing GPU LIF (`gpu_sim.GpuSim`, weights live in one flat CUDA tensor `sim.data`) is unchanged except the nnz assert. New package `learn/`: `fingerprint.py` turns a song's 12-band vector into a sparse KC drive (fly hash), `plastic.py` holds the plastic offsets, the three-factor rule and the persisted `dw` state, `condition.py` runs trials/arms and writes curves. Spec: `docs/superpowers/specs/2026-09-19-plastic-mb-song-conditioning-design.md`.

**Tech Stack:** Python 3.13 in `flychess/.venv` (torch 2.11 cu128, numpy, scipy), RTX 5070 Ti. Run every command from the repository root with `P=.venv/Scripts/python.exe`. No test framework: each test file is a plain script with asserts, run with `$P learn/test_x.py`. Venv stdout is cp1252: never print non-ASCII.

---

## Conventions used below

- `N = 139248` neurons. Neuron index order = FlyWire annotations sorted by root_id (`data/root_ids_sorted.npy`).
- `meta = np.load("data/neuron_meta.npz")`: `cell_type`, `cell_class`, `side`, `super_class`, `cell_sub_class` (bytes arrays; use `.astype(str)`).
- Rates: spike counts / 0.3 s (300 ms trial).
- `sim.run_batch(drives, seeds, t_run=300.0)` takes a list of `(idx int64[], prob float64[])` where `prob = hz * G.DT / 1000`; returns int32 counts `[B, N]` on CUDA.
- Commit after each task with the trailer `Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>`.
- `.gitignore` excludes `data/` and `results/`: commit code, `learn/*.json`, `brain_state/`, and `docs/`; never `git add -f` a data file. Where a step below lists a `data/` or `results/` path in `git add`, skip that path.
- matplotlib is not in the venv. Before Task 5: `uv add matplotlib` (or `.venv/Scripts/pip install matplotlib`).

## File map

| file | responsibility |
|---|---|
| `data/brain_gpu.npz` | corrected v783 matrix (was `brain_gpu_v783fix.npz`) |
| `data/brain_gpu_badbuild_2026-09-16.npz` | old matrix, reproduction of reels 1-3 only |
| `gpu_sim.py` | nnz check from npz field; `set_plastic` helper |
| `learn/__init__.py` | empty |
| `learn/fingerprint.py` | song bands -> sparse KC drive (fly hash) |
| `learn/compartments.json` | MBON/DAN -> compartment, valence (authored, Aso 2014) |
| `learn/plastic.py` | plastic offsets, rule, state load/save |
| `learn/condition.py` | trials, arms, protocol, curves, `--check` |
| `learn/test_fingerprint.py`, `learn/test_plastic.py` | assert scripts |
| `results/condition_<state>.json/.png`, `brain_state/<state>/` | outputs |
| `WHAT_IS_REAL.md` | correction paragraph |

---

### Task 0: Adopt the corrected matrix

**Files:**
- Modify: `gpu_sim.py:318-320` (asserts), add `set_plastic` after `_deliver`
- Rename: `data/brain_gpu.npz` -> `data/brain_gpu_badbuild_2026-09-16.npz`; `data/brain_gpu_v783fix.npz` -> `data/brain_gpu.npz`

- [ ] **Step 1: Add `n_edges` to the corrected npz and rename files**

```bash
P=.venv/Scripts/python.exe
$P - <<'EOF'
import numpy as np
b = np.load("data/brain_gpu_v783fix.npz"); blob = {k: b[k] for k in b.files}
blob["n_edges"] = np.int64(len(blob["W_data"]))
np.savez("data/brain_gpu_v783fix.npz", **blob); print("n_edges", int(blob["n_edges"]))
EOF
mv data/brain_gpu.npz data/brain_gpu_badbuild_2026-09-16.npz
mv data/brain_gpu_v783fix.npz data/brain_gpu.npz
```
Expected: `n_edges 2700429`.

- [ ] **Step 2: Relax the assert in `gpu_sim.py`**

Replace lines 318-320:
```python
        assert N == 139248, "unexpected neuron count %d" % N
        assert len(self.net.W_data) == 3532411, \
            "unexpected nnz %d" % len(self.net.W_data)
```
with
```python
        assert N == 139248, "unexpected neuron count %d" % N
        assert len(self.net.W_data) == self.net.n_edges, \
            "nnz %d != n_edges %d in npz" % (len(self.net.W_data), self.net.n_edges)
```
and in `Brain.__init__` after `self.W_data = blob["W_data"]` add
```python
        # corrected v783 build (2026-09-19) records its own edge count; the
        # 2026-09-16 bad build (3,532,411 edges) has no such field.
        self.n_edges = int(blob["n_edges"]) if "n_edges" in blob.files else 3532411
```

- [ ] **Step 3: Add `set_plastic` to `GpuSim` (after `_deliver`)**

```python
    # ------------------------------------------------------------ plasticity
    def set_plastic(self, offsets, values):
        """Overwrite weights at flat CSR offsets. `values` are already signed,
        already multiplied by W_SYN (mV). learn/plastic.py owns the bookkeeping."""
        self.data[torch.as_tensor(offsets, device=self.device, dtype=torch.int64)] = \
            torch.as_tensor(values, device=self.device, dtype=torch.float32)
```

- [ ] **Step 4: Determinism + batch-invariance on the new matrix** (verify_gpu.py checks 1,4-7 compare to a CPU dump made with the old matrix and will fail by design; only checks 2-3 apply)

```bash
$P - <<'EOF'
import numpy as np, gpu_sim as G
sim = G.GpuSim(); import chess
b = chess.Board(); d = G.drive_of(b, sim.net)
c1 = sim.run_batch([d]*4, [0,1,2,3]).cpu().numpy(); c2 = sim.run_batch([d]*4, [0,1,2,3]).cpu().numpy()
assert (c1 == c2).all(), "not deterministic"
c3 = sim.run_batch([d], [2]).cpu().numpy()
assert (c1[2] == c3[0]).all(), "not batch invariant"
print("ok nnz", len(sim.net.W_data), "central>1Hz %.3f" % ((c1[0][np.load('data/neuron_meta.npz')['super_class'].astype(str)=='central']/0.3 > 1).mean()))
EOF
```
Expected: `ok nnz 2700429 central>1Hz 0.xxx` (record the number; it replaces the 28.0% in `results/timing.json` later).

- [ ] **Step 5: Commit**

```bash
git add gpu_sim.py data/brain_gpu.npz data/root_ids_sorted.npy
git commit -m "fix: adopt corrected v783 connectome (2,700,429 edges), nnz from npz, set_plastic helper" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```
(If `data/*.npz` is gitignored, commit only code and note the file hashes in the message.)

---

### Task 1: Fingerprint (song bands -> sparse KC drive)

**Files:**
- Create: `learn/__init__.py` (empty), `learn/fingerprint.py`, `learn/test_fingerprint.py`
- Creates on first run: `data/fingerprint_M.npz`

- [ ] **Step 1: Write the failing test**

`learn/test_fingerprint.py`:
```python
"""Fly-hash fingerprint: sparse, deterministic, similar inputs overlap."""
import os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learn import fingerprint as F

rng = np.random.default_rng(0)
x = rng.random(12).astype(np.float32)
idx1, hz1 = F.kc_drive(x)
idx2, hz2 = F.kc_drive(x)
assert np.array_equal(idx1, idx2), "not deterministic"
n_kc = len(F.kc_indices())
assert 0.04 <= len(idx1) / n_kc <= 0.06, "sparsity %.3f" % (len(idx1) / n_kc)
assert np.all(hz1 == F.KC_HZ)
y = x + 0.05 * rng.random(12).astype(np.float32)          # similar song
z = rng.random(12).astype(np.float32)                      # different song
def jac(a, b): a, b = set(a), set(b); return len(a & b) / len(a | b)
assert jac(idx1, F.kc_drive(y)[0]) > jac(idx1, F.kc_drive(z)[0]), "similar inputs must overlap more"
assert set(idx1) <= set(F.kc_indices()), "drives non-KC"
print("ok fingerprint: %d KCs driven, jac(sim)=%.2f jac(diff)=%.2f" % (
    len(idx1), jac(idx1, F.kc_drive(y)[0]), jac(idx1, F.kc_drive(z)[0])))
```

- [ ] **Step 2: Run it, expect failure**

Run: `$P learn/test_fingerprint.py`
Expected: `ModuleNotFoundError: No module named 'learn'` (create empty `learn/__init__.py`, rerun) then `ImportError ... fingerprint`.

- [ ] **Step 3: Implement `learn/fingerprint.py`**

```python
"""Song -> Kenyon-cell drive by fly hash (Dasgupta, Stevens, Navlakha 2017).

AUTHORED, disclosed in the pinned comment: the fly's ear never reaches its
Kenyon cells in this LIF (0 of 5,177 KCs spike under any song drive, measured
2026-09-19), so the song's 12-band spectrum is projected onto the KCs by a fixed
sparse random matrix and the top 5% are driven. Same algorithm the real MB uses
for odours (random projection + winner-take-all), different input.

REAL: which neurons are Kenyon cells, everything downstream of them.
"""
import os
import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(_HERE, "data", "neuron_meta.npz")
M_PATH = os.path.join(_HERE, "data", "fingerprint_M.npz")

N_BANDS = 12
BANDS_PER_KC = 4     # each KC samples 4 of 12 bands (fly: ~6 of 50 glomeruli)
SPARSITY = 0.05      # fraction of KCs driven per input (fly: 5-10%)
KC_HZ = 50.0         # authored drive rate for a winning KC
SEED = 20260919

_kc = None
_M = None


def kc_indices():
    global _kc
    if _kc is None:
        meta = np.load(META, allow_pickle=False)
        _kc = np.flatnonzero(meta["cell_class"].astype(str) == "Kenyon_Cell").astype(np.int64)
    return _kc


def projection():
    """Fixed binary [N_BANDS, n_kc] matrix. Built once, saved, never regenerated."""
    global _M
    if _M is None:
        if os.path.exists(M_PATH):
            _M = np.load(M_PATH)["M"]
        else:
            n_kc = len(kc_indices())
            rng = np.random.default_rng(SEED)
            M = np.zeros((N_BANDS, n_kc), np.float32)
            for j in range(n_kc):
                M[rng.choice(N_BANDS, BANDS_PER_KC, replace=False), j] = 1.0
            np.savez(M_PATH, M=M, seed=SEED, bands_per_kc=BANDS_PER_KC)
            _M = M
    return _M


def kc_drive(bands, hz=KC_HZ):
    """bands: float[12] in [0,1] -> (kc_idx int64[k], rate float32[k]), k = 5% of KCs."""
    x = np.asarray(bands, np.float32)
    assert x.shape == (N_BANDS,), x.shape
    y = x @ projection()
    k = int(round(SPARSITY * y.shape[0]))
    win = np.argpartition(-y, k)[:k]
    win = win[np.argsort(-y[win], kind="stable")]     # deterministic order
    return kc_indices()[win], np.full(k, hz, np.float32)


def song_bands(wav, seconds=3.0, offset=0.0):
    """Mean 12-band vector of a clip, same band definition as flywatch/sim_song.py."""
    import sys
    sys.path.insert(0, os.path.join(_HERE, "flywatch"))
    from sim_song import band_energy
    return band_energy(wav, seconds, offset).mean(0)
```

- [ ] **Step 4: Run test, expect pass**

Run: `$P learn/test_fingerprint.py`
Expected: `ok fingerprint: 259 KCs driven, jac(sim)=0.xx jac(diff)=0.yy` with xx > yy.

- [ ] **Step 5: Ignition check with fingerprint + JO drive on the real songs**

```bash
$P - <<'EOF'
import os, sys, numpy as np, gpu_sim as G
sys.path.insert(0, "flywatch"); from sim_song import audio_drives
from learn import fingerprint as F
meta = np.load("data/neuron_meta.npz", allow_pickle=True)
cc = meta["cell_class"].astype(str); cen = meta["super_class"].astype(str) == "central"
kc = cc == "Kenyon_Cell"
sim = G.GpuSim(); drives = []; names = []
for name, wav, off in [("misery", "flywatch/raw/misery.wav", 0.0), ("skyhigh", "flywatch/raw/skyhigh.wav", 55.0), ("mozart", "flywatch/raw/mozart.wav", 85.0)]:
    if not os.path.exists(wav): print("missing", wav); continue
    b = F.song_bands(wav, 3.0, off)
    jo_idx, jo_hz = audio_drives(b[None, :], meta)[0]
    k_idx, k_hz = F.kc_drive(b)
    idx = np.concatenate([jo_idx, k_idx]); hz = np.concatenate([jo_hz * 3.0, k_hz])   # gain 3 as reel 3
    drives.append((idx, hz * G.DT / 1000.0)); names.append(name)
c = sim.run_batch(drives, list(range(len(drives)))).cpu().numpy() / 0.3
for n, h in zip(names, c):
    print("%-8s KC active %.3f central %.3f MBON>1Hz %d" % (n, (h[kc] > 1).mean(), (h[cen] > 1).mean(), (h[cc == "MBON"] > 1).sum()))
    assert (h[cen] > 1).mean() < 0.10, "IGNITION"
EOF
```
Expected: KC active ~0.05, central < 0.10 for every song, MBON > 0. If `raw/skyhigh.wav` has a different name, use whatever `flywatch/raw/` holds (see HANDOFF-reel3). If ignition: halve `KC_HZ` and rerun; record the value used.

- [ ] **Step 6: Commit**

```bash
git add learn/__init__.py learn/fingerprint.py learn/test_fingerprint.py data/fingerprint_M.npz
git commit -m "feat(learn): fly-hash song fingerprint onto Kenyon cells" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 2: Compartment table

**Files:**
- Create: `learn/compartments.json`

- [ ] **Step 1: Write the table** (Aso et al. 2014 eLife 3:e04577 nomenclature; hemibrain/FlyWire type numbers. Valence = what the MBON's output promotes when driven; DAN valence = what its dopamine signals.)

```json
{
  "_source": "Aso et al. 2014 eLife 3:e04577 Fig 1 / Table 1; type numbers as in hemibrain v1.2 and FlyWire v783 cell_type. AUTHORED lookup. Rows not in this file get no plasticity.",
  "mbon": {
    "MBON01": {"compartment": "g5b'2a", "valence": "avoid"},
    "MBON02": {"compartment": "b2b'2a", "valence": "avoid"},
    "MBON03": {"compartment": "b'2mp", "valence": "avoid"},
    "MBON04": {"compartment": "b'2mp", "valence": "avoid"},
    "MBON05": {"compartment": "g4", "valence": "avoid"},
    "MBON06": {"compartment": "b1", "valence": "avoid"},
    "MBON07": {"compartment": "a1", "valence": "avoid"},
    "MBON09": {"compartment": "g3b'1", "valence": "approach"},
    "MBON10": {"compartment": "b'1", "valence": "approach"},
    "MBON11": {"compartment": "g1pedc", "valence": "approach"},
    "MBON12": {"compartment": "g2a'1", "valence": "approach"},
    "MBON13": {"compartment": "a'2", "valence": "approach"},
    "MBON14": {"compartment": "a3", "valence": "approach"},
    "MBON15": {"compartment": "a'1", "valence": "approach"},
    "MBON16": {"compartment": "a'3", "valence": "approach"},
    "MBON17": {"compartment": "a'3", "valence": "approach"},
    "MBON18": {"compartment": "a2", "valence": "approach"},
    "MBON19": {"compartment": "a2", "valence": "approach"},
    "MBON21": {"compartment": "g4g5", "valence": "avoid"}
  },
  "dan": {
    "PAM01": {"compartment": "g5", "valence": "reward"},
    "PAM02": {"compartment": "b'2a", "valence": "reward"},
    "PAM03": {"compartment": "b2b'2a", "valence": "reward"},
    "PAM04": {"compartment": "b2", "valence": "reward"},
    "PAM05": {"compartment": "b'2p", "valence": "reward"},
    "PAM06": {"compartment": "b'2m", "valence": "reward"},
    "PAM07": {"compartment": "g4", "valence": "reward"},
    "PAM08": {"compartment": "g4", "valence": "reward"},
    "PAM09": {"compartment": "b1", "valence": "reward"},
    "PAM10": {"compartment": "b1", "valence": "reward"},
    "PAM11": {"compartment": "a1", "valence": "reward"},
    "PAM12": {"compartment": "g3", "valence": "reward"},
    "PAM13": {"compartment": "b'1", "valence": "reward"},
    "PAM14": {"compartment": "b'1", "valence": "reward"},
    "PAM15": {"compartment": "g5b'2a", "valence": "reward"},
    "PPL101": {"compartment": "g1pedc", "valence": "punish"},
    "PPL102": {"compartment": "g2a'1", "valence": "punish"},
    "PPL103": {"compartment": "a'2a2", "valence": "punish"},
    "PPL104": {"compartment": "a3", "valence": "punish"},
    "PPL105": {"compartment": "a'3", "valence": "punish"},
    "PPL106": {"compartment": "a'3", "valence": "punish"}
  },
  "rule": "punish depresses KC->MBON onto approach MBONs; reward depresses KC->MBON onto avoid MBONs. Default pools DANs by valence (all PAM vs all PPL1); --compartment restricts each MBON to DANs sharing its compartment string prefix."
}
```

- [ ] **Step 2: Sanity-check names against the connectome**

```bash
$P - <<'EOF'
import json, numpy as np
t = json.load(open("learn/compartments.json")); ct = np.load("data/neuron_meta.npz")["cell_type"].astype(str)
for k in list(t["mbon"]) + list(t["dan"]):
    n = (ct == k).sum(); print("%-8s %3d neurons" % (k, n)); assert n > 0, k
EOF
```
Expected: every row > 0 neurons (PPL107/108 and MBON08/20/22-35 are deliberately absent).

- [ ] **Step 3: Commit**

```bash
git add learn/compartments.json
git commit -m "feat(learn): authored MBON/DAN compartment and valence table (Aso 2014)" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 3: Plasticity rule and state

**Files:**
- Create: `learn/plastic.py`, `learn/test_plastic.py`
- Creates on first run: `data/plastic_offsets.npz`

- [ ] **Step 1: Write the failing test** (`learn/test_plastic.py`)

```python
"""Three-factor KC->MBON rule on a toy and on the real offsets."""
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from learn import plastic as PL

# --- toy: 3 KCs, 2 MBONs (mbon0 approach, mbon1 avoid), 2 DANs (dan0 punish, dan1 reward)
P = PL.Plastic.toy()
w0 = P.w0.copy()
rates = np.zeros(P.n_neurons, np.float32)
rates[P.kc_of_edge] = 10.0                     # every KC at 10 Hz
rates[P.dan_idx["punish"]] = 20.0              # punishment DAN at 20 Hz, reward DAN silent
dw = P.update(rates, eta=1e-3, lam=0.0)
# punish depresses edges onto approach MBONs only: dw = -eta * 10 * 20 * w0 = -0.2 w0
onto_appr = P.mbon_valence_of_edge == "approach"
assert np.allclose(dw[onto_appr], -0.2 * w0[onto_appr]), dw
assert np.all(dw[~onto_appr] == 0), "reward edges moved with no reward"
# floor and recovery
for _ in range(50): P.update(rates, eta=1e-3, lam=0.0)
assert np.all(P.w()[onto_appr] >= PL.W_MIN * w0[onto_appr] - 1e-6), "below floor"
rates[:] = 0.0
before = P.w()[onto_appr].copy()
P.update(rates, eta=1e-3, lam=0.5)
assert np.all(P.w()[onto_appr] > before), "no recovery"
# lesion arm: no change
P2 = PL.Plastic.toy(); rates[:] = 10.0
assert np.all(P2.update(rates, eta=1e-3, lam=0.0, lesion="all") == 0)
# --- state round trip
d = tempfile.mkdtemp(); P.save(d); P3 = PL.Plastic.toy(); P3.load(d)
assert np.allclose(P3.dw, P.dw)
# --- real offsets exist and are all KC->MBON
R = PL.Plastic.real()
assert R.n_edges == 18674, R.n_edges
assert np.all(R.w0 > 0), "KC->MBON must be excitatory"
print("ok plastic: toy rule, floor, recovery, lesion, state; real edges", R.n_edges)
```

- [ ] **Step 2: Run, expect failure**

Run: `$P learn/test_plastic.py`
Expected: `ImportError: cannot import name 'plastic'`.

- [ ] **Step 3: Implement `learn/plastic.py`**

```python
"""The only synapses that change: KC->MBON, dopamine-gated depression.

Rule (Bennett, Philippides, Nowotny 2021; Hige et al. 2015), once per trial:
    e[edge]  = KC_rate[pre]                          eligibility (Hz)
    d[edge]  = DAN_rate pooled by the valence that opposes the MBON's valence
               (punish -> approach MBONs, reward -> avoid MBONs)          (Hz)
    dw       = -eta * e * d * w0                     depression only, scaled by w0
    w        = clip(w + dw, W_MIN*w0, w0) ; w += lam * (w0 - w)   floor, slow recovery

AUTHORED: eta, lam, W_MIN, the compartment table. REAL: the 18,674 edges, their
baseline counts, the KC/MBON/DAN identities, every rate that feeds the rule.
State = dw (w - w0) per edge, saved with a log; w0 is recomputed from the npz.
"""
import hashlib
import json
import os

import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
META = os.path.join(_HERE, "data", "neuron_meta.npz")
BRAIN = os.environ.get("FLYCHESS_BRAIN", os.path.join(_HERE, "data", "brain_gpu.npz"))
OFFSETS = os.path.join(_HERE, "data", "plastic_offsets.npz")
TABLE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compartments.json")

ETA = 1e-3          # per Hz*Hz per trial
LAM = 0.01          # recovery fraction per trial
W_MIN = 0.1         # floor as fraction of baseline
OPPOSES = {"approach": "punish", "avoid": "reward"}


class Plastic:
    def __init__(self, w0, kc_of_edge, mbon_of_edge, mbon_valence_of_edge,
                 mbon_comp_of_edge, dan_idx, dan_comp, n_neurons, offsets=None):
        self.w0 = w0.astype(np.float32)
        self.dw = np.zeros_like(self.w0)
        self.kc_of_edge = kc_of_edge
        self.mbon_of_edge = mbon_of_edge
        self.mbon_valence_of_edge = mbon_valence_of_edge
        self.mbon_comp_of_edge = mbon_comp_of_edge
        self.dan_idx = dan_idx            # {"punish": int64[], "reward": int64[]}
        self.dan_comp = dan_comp          # {"punish": str[], "reward": str[]} parallel to dan_idx
        self.n_neurons = n_neurons
        self.offsets = offsets            # flat CSR offsets (real only)
        self.n_edges = len(self.w0)

    # ------------------------------------------------------------ construction
    @classmethod
    def real(cls, brain=BRAIN):
        meta = np.load(META, allow_pickle=False)
        ct = meta["cell_type"].astype(str); cc = meta["cell_class"].astype(str)
        table = json.load(open(TABLE))
        b = np.load(brain, allow_pickle=False)
        ip, ix, w = b["W_indptr"], b["W_indices"], b["W_data"]
        n = len(ip) - 1
        if os.path.exists(OFFSETS):
            off = np.load(OFFSETS)["offsets"]
        else:
            rows = np.repeat(np.arange(n), np.diff(ip))
            kc = cc == "Kenyon_Cell"; mb = np.isin(ct, list(table["mbon"]))
            off = np.flatnonzero(kc[rows] & mb[ix]).astype(np.int64)
            np.savez(OFFSETS, offsets=off)
        rows = np.repeat(np.arange(n), np.diff(ip))
        kc_e, mb_e = rows[off], ix[off]
        val = np.array([table["mbon"][ct[i]]["valence"] for i in mb_e])
        comp = np.array([table["mbon"][ct[i]]["compartment"] for i in mb_e])
        dan_idx, dan_comp = {}, {}
        for v in ("punish", "reward"):
            types = [k for k, r in table["dan"].items() if r["valence"] == v]
            idx = np.flatnonzero(np.isin(ct, types)).astype(np.int64)
            dan_idx[v] = idx; dan_comp[v] = np.array([table["dan"][ct[i]]["compartment"] for i in idx])
        return cls(np.abs(w[off]), kc_e, mb_e, val, comp, dan_idx, dan_comp, n, off)

    @classmethod
    def toy(cls):
        # neurons 0-2 KC, 3 approach MBON, 4 avoid MBON, 5 punish DAN, 6 reward DAN
        kc = np.array([0, 1, 2, 0, 1, 2]); mb = np.array([3, 3, 3, 4, 4, 4])
        val = np.array(["approach"] * 3 + ["avoid"] * 3); comp = np.array(["a"] * 3 + ["b"] * 3)
        return cls(np.full(6, 8.0, np.float32), kc, mb, val, comp,
                   {"punish": np.array([5]), "reward": np.array([6])},
                   {"punish": np.array(["a"]), "reward": np.array(["b"])}, 7)

    # ------------------------------------------------------------ rule
    def w(self):
        return self.w0 + self.dw

    def update(self, rates, eta=ETA, lam=LAM, lesion="none", compartment=False):
        """rates: float[n_neurons] Hz for the trial just run. Returns dw applied this call."""
        rates = np.asarray(rates, np.float32)
        e = rates[self.kc_of_edge]
        d = np.zeros(self.n_edges, np.float32)
        for mv, dv in OPPOSES.items():
            if lesion in (dv, "all"):
                continue
            sel = self.mbon_valence_of_edge == mv
            if compartment:
                for c in np.unique(self.mbon_comp_of_edge[sel]):
                    dans = self.dan_idx[dv][np.char.startswith(self.dan_comp[dv].astype(str), c[:2])]
                    m = sel & (self.mbon_comp_of_edge == c)
                    d[m] = rates[dans].mean() if len(dans) else 0.0
            else:
                d[sel] = rates[self.dan_idx[dv]].mean()
        step = -eta * e * d * self.w0
        w_new = np.clip(self.w() + step, W_MIN * self.w0, self.w0)
        w_new = w_new + lam * (self.w0 - w_new)
        applied = w_new - self.w()
        self.dw = (w_new - self.w0).astype(np.float32)
        return applied

    # ------------------------------------------------------------ sim binding
    def signed_values(self, w_syn):
        """Values to write into sim.data (KC->MBON are excitatory: positive)."""
        return (self.w() * np.float32(w_syn)).astype(np.float32)

    def push(self, sim):
        import gpu_sim as G
        sim.set_plastic(self.offsets, self.signed_values(G.W_SYN))

    # ------------------------------------------------------------ state
    def sha(self):
        return hashlib.sha256(self.dw.tobytes()).hexdigest()[:16]

    def save(self, d):
        os.makedirs(d, exist_ok=True)
        np.save(os.path.join(d, "dw.npy"), self.dw)
        json.dump({"n_edges": self.n_edges, "sha": self.sha()}, open(os.path.join(d, "state.json"), "w"))

    def load(self, d):
        dw = np.load(os.path.join(d, "dw.npy")); meta = json.load(open(os.path.join(d, "state.json")))
        assert len(dw) == self.n_edges == meta["n_edges"], "state/edge mismatch"
        assert hashlib.sha256(dw.tobytes()).hexdigest()[:16] == meta["sha"], "state sha mismatch"
        self.dw = dw.astype(np.float32)

    def summary(self):
        f = self.dw / self.w0
        return {"mean_frac": float(f.mean()), "min_frac": float(f.min()),
                "n_at_floor": int((self.w() <= W_MIN * self.w0 + 1e-6).sum()), "sha": self.sha()}
```

- [ ] **Step 4: Run test, expect pass**

Run: `$P learn/test_plastic.py`
Expected: `ok plastic: toy rule, floor, recovery, lesion, state; real edges 18674`.

- [ ] **Step 5: Push to the GPU and read back**

```bash
$P - <<'EOF'
import numpy as np, gpu_sim as G
from learn import plastic as PL
sim = G.GpuSim(); P = PL.Plastic.real()
before = sim.data[P.offsets].cpu().numpy()
assert np.allclose(before, P.w0 * G.W_SYN), "offsets do not address KC->MBON weights"
P.dw[:] = -0.5 * P.w0; P.push(sim)
assert np.allclose(sim.data[P.offsets].cpu().numpy(), 0.5 * P.w0 * G.W_SYN)
print("ok push/readback")
EOF
```

- [ ] **Step 6: Commit**

```bash
git add learn/plastic.py learn/test_plastic.py data/plastic_offsets.npz
git commit -m "feat(learn): dopamine-gated KC->MBON depression rule with persisted state" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 4: Trial runner with real-pathway US check

**Files:**
- Create: `learn/condition.py` (part 1: drives, `trial`, `readout`, US check)

- [ ] **Step 1: Write `learn/condition.py`**

```python
"""Song conditioning protocol on the whole-brain fly.

One trial = 300 ms run_batch with: song JO drive (gain 3, as reel 3) + song KC
fingerprint (authored) + optional US. US tries the real gustatory path first
(sugar GRNs -> PAM, bitter GRNs -> PPL1); if PAM/PPL1 do not rise above baseline
it falls back to driving the DANs directly, and says so in the log.

Usage:
  python learn/condition.py --state v1 --train 30
  python learn/condition.py --state v1 --check          # acceptance assert on the saved curves
"""
import argparse
import json
import os
import sys
import time

import numpy as np

_HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, _HERE); sys.path.insert(0, os.path.join(_HERE, "flywatch"))
import gpu_sim as G
from learn import fingerprint as F
from learn import plastic as PL

SONGS = {   # name: (wav, offset s)  -- same clips as reel 3 (HANDOFF-reel3.md)
    "misery": ("flywatch/raw/misery.wav", 0.0),
    "skyhigh": ("flywatch/raw/skyhigh.wav", 55.0),
    "mozart": ("flywatch/raw/mozart.wav", 85.0),
}
AUDIO_GAIN = 3.0
GRN_HZ = 150.0
DAN_HZ = 100.0
T_RUN = 300.0
RESULTS = os.path.join(_HERE, "results")
STATES = os.path.join(_HERE, "brain_state")

meta = np.load(os.path.join(_HERE, "data", "neuron_meta.npz"), allow_pickle=True)
ct = meta["cell_type"].astype(str); cc = meta["cell_class"].astype(str)
csc = meta["cell_sub_class"].astype(str); side = meta["side"].astype(str)
cen = meta["super_class"].astype(str) == "central"
SUGAR = np.flatnonzero(csc == "sugar/water").astype(np.int64)
BITTER = np.flatnonzero(csc == "bitter").astype(np.int64)
DN = {k: np.flatnonzero(ct == k) for k in ["DNp01", "DNg29", "DNg84", "DNa02", "DNp04"]}


def song_drive(name, bands_cache={}):
    from sim_song import audio_drives
    if name not in bands_cache:
        wav, off = SONGS[name]
        bands_cache[name] = F.song_bands(os.path.join(_HERE, wav), 3.0, off)
    b = bands_cache[name]
    jo_idx, jo_hz = audio_drives(b[None, :], meta)[0]
    k_idx, k_hz = F.kc_drive(b)
    return np.concatenate([jo_idx, k_idx]), np.concatenate([jo_hz * AUDIO_GAIN, k_hz])


def us_drive(us, path):
    """us: None|'punish'|'reward'; path: 'grn'|'dan'."""
    if us is None:
        return np.zeros(0, np.int64), np.zeros(0, np.float32)
    if path == "grn":
        idx = BITTER if us == "punish" else SUGAR
        return idx, np.full(len(idx), GRN_HZ, np.float32)
    P = PL.Plastic.real()
    idx = P.dan_idx[us]
    return idx, np.full(len(idx), DAN_HZ, np.float32)


def to_prob(idx, hz):
    return idx.astype(np.int64), (hz * G.DT / 1000.0).astype(np.float64)


def trial(sim, song, us=None, us_path="grn", seed=0):
    i1, h1 = song_drive(song); i2, h2 = us_drive(us, us_path)
    idx, hz = np.concatenate([i1, i2]), np.concatenate([h1, h2])
    counts = sim.run_batch([to_prob(idx, hz)], [seed], t_run=T_RUN)
    return counts[0].cpu().numpy().astype(np.float32) / (T_RUN / 1000.0)


def readout(rates, P):
    appr = np.unique(P.mbon_of_edge[P.mbon_valence_of_edge == "approach"])
    avoid = np.unique(P.mbon_of_edge[P.mbon_valence_of_edge == "avoid"])
    r = {"avoid_index": float(rates[avoid].mean() - rates[appr].mean()),
         "mbon_approach_hz": float(rates[appr].mean()), "mbon_avoid_hz": float(rates[avoid].mean()),
         "pam_hz": float(rates[P.dan_idx["reward"]].mean()), "ppl1_hz": float(rates[P.dan_idx["punish"]].mean()),
         "kc_active": float((rates[cc == "Kenyon_Cell"] > 1).mean()), "central_active": float((rates[cen] > 1).mean())}
    for k, v in DN.items():
        r["dn_" + k] = float(rates[v].mean())
    return r


def check_us_path(sim, P):
    """Real gustatory path or direct DAN drive? Decided by measurement, logged."""
    base = readout(trial(sim, "misery"), P)
    out = {}
    for us, dan in (("punish", "ppl1_hz"), ("reward", "pam_hz")):
        r = readout(trial(sim, "misery", us=us, us_path="grn"), P)
        out[us] = {"grn": r[dan], "baseline": base[dan], "ok": r[dan] > base[dan] + 1.0}
    path = "grn" if all(v["ok"] for v in out.values()) else "dan"
    return path, out
```

- [ ] **Step 2: Smoke it**

```bash
$P - <<'EOF'
import gpu_sim as G
from learn import condition as C, plastic as PL
sim = G.GpuSim(); P = PL.Plastic.real(); P.push(sim)
path, detail = C.check_us_path(sim, P); print("US path:", path, detail)
r = C.readout(C.trial(sim, "misery", us="punish", us_path=path), P); print({k: round(v, 3) for k, v in r.items()})
assert r["central_active"] < 0.10, "ignition"
assert r["ppl1_hz"] > 1.0, "punishment never reached PPL1 even by direct drive"
EOF
```
Expected: prints the path decision with numbers; PPL1 > 1 Hz under punishment; central < 10%. Record whether `grn` or `dan` was chosen: it goes in the pinned comment.

- [ ] **Step 3: Commit**

```bash
git add learn/condition.py
git commit -m "feat(learn): trial runner, readout, real-vs-direct US path check" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 5: Protocol, arms, curves, acceptance check

**Files:**
- Modify: `learn/condition.py` (append part 2)

- [ ] **Step 1: Append protocol runner and CLI**

```python
# ---------------------------------------------------------------- protocol
ARMS = {
    "learn":    {"lesion": "none", "pair": {"misery": "punish", "skyhigh": "reward"}},
    "lesion":   {"lesion": "all",  "pair": {"misery": "punish", "skyhigh": "reward"}},
    "reversed": {"lesion": "none", "pair": {"misery": "reward", "skyhigh": "punish"}},
    "frozen":   {"lesion": "none", "pair": {"misery": None, "skyhigh": None}},
}


def run_arm(sim, name, arm, n_train, n_probe, us_path, eta, lam, log, seed0=0):
    P = PL.Plastic.real(); P.push(sim)
    rows = []
    def probe(phase, k):
        for s in ("misery", "skyhigh", "mozart"):
            for j in range(n_probe):
                r = readout(trial(sim, s, seed=seed0 + 1000 * k + j), P)
                r.update(arm=name, phase=phase, trial=k, song=s, us=None)
                rows.append(r); log.write(json.dumps(r) + "\n")
    probe("baseline", 0)
    for k in range(1, n_train + 1):
        for s in ("misery", "skyhigh"):
            us = arm["pair"][s]
            rates = trial(sim, s, us=us, us_path=us_path, seed=seed0 + 7 * k)
            if us is not None:
                P.update(rates, eta=eta, lam=lam, lesion=arm["lesion"]); P.push(sim)
            r = readout(rates, P); r.update(arm=name, phase="train", trial=k, song=s, us=us, **{"w_" + a: b for a, b in P.summary().items()})
            rows.append(r); log.write(json.dumps(r) + "\n")
        if k % 5 == 0 or k == n_train:
            probe("test", k)
    return P, rows


def curves(rows):
    """phase=='test' or 'baseline' avoid_index per (arm, song, trial)."""
    out = {}
    for r in rows:
        if r["phase"] in ("baseline", "test"):
            out.setdefault(r["arm"], {}).setdefault(r["song"], {}).setdefault(r["trial"], []).append(r["avoid_index"])
    return {a: {s: {int(t): [float(np.mean(v)), float(np.std(v))] for t, v in d.items()} for s, d in sd.items()} for a, sd in out.items()}


def plot(cv, path):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, len(cv), figsize=(4 * len(cv), 3), sharey=True)
    for ax, (arm, sd) in zip(np.atleast_1d(axes), cv.items()):
        for song, d in sd.items():
            t = sorted(d); m = [d[k][0] for k in t]; s = [d[k][1] for k in t]
            ax.errorbar(t, m, yerr=s, label=song, marker="o")
        ax.set_title(arm); ax.set_xlabel("training trials"); ax.set_ylabel("avoid index (Hz)")
    axes[0].legend() if len(cv) else None
    fig.tight_layout(); fig.savefig(path, dpi=120)


def check(cv):
    """Acceptance: learn arm moves misery up and skyhigh down beyond baseline SD; lesion arm does not."""
    L = cv["learn"]; Z = cv["lesion"]
    last = max(L["misery"]); sd = max(L["misery"][0][1], L["skyhigh"][0][1], 1e-3)
    d_mis = L["misery"][last][0] - L["misery"][0][0]
    d_sky = L["skyhigh"][last][0] - L["skyhigh"][0][0]
    z_mis = abs(Z["misery"][max(Z["misery"])][0] - Z["misery"][0][0])
    print("learn: misery %+.3f skyhigh %+.3f (baseline sd %.3f); lesion: misery %+.3f" % (d_mis, d_sky, sd, z_mis))
    assert d_mis > sd, "misery avoidance did not rise"
    assert d_sky < -sd, "skyhigh avoidance did not fall"
    assert z_mis < sd, "lesion arm learned"
    print("ACCEPT")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", required=True)
    ap.add_argument("--train", type=int, default=30)
    ap.add_argument("--probe", type=int, default=5)
    ap.add_argument("--arms", default="learn,lesion,reversed,frozen")
    ap.add_argument("--eta", type=float, default=PL.ETA)
    ap.add_argument("--lam", type=float, default=PL.LAM)
    ap.add_argument("--us-path", default="auto", choices=["auto", "grn", "dan"])
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    out_json = os.path.join(RESULTS, "condition_%s.json" % a.state)
    if a.check:
        check(json.load(open(out_json))["curves"]); return
    sim = G.GpuSim(); P0 = PL.Plastic.real()
    us_path, us_detail = (a.us_path, None) if a.us_path != "auto" else check_us_path(sim, P0)
    print("US path", us_path, us_detail, flush=True)
    os.makedirs(RESULTS, exist_ok=True); rows = []; t0 = time.time()
    with open(os.path.join(RESULTS, "condition_%s.jsonl" % a.state), "w") as log:
        for name in a.arms.split(","):
            P, r = run_arm(sim, name, ARMS[name], a.train, a.probe, us_path, a.eta, a.lam, log)
            rows += r
            if name == "learn":
                P.save(os.path.join(STATES, a.state))
                json.dump({"song_pairs": ARMS[name]["pair"], "us_path": us_path, "eta": a.eta, "lam": a.lam,
                           "n_train": a.train, "kc_hz": F.KC_HZ, "audio_gain": AUDIO_GAIN, "brain": G.BRAIN,
                           "summary": P.summary()}, open(os.path.join(STATES, a.state, "provenance.json"), "w"), indent=1)
            print("arm %s done %.0fs" % (name, time.time() - t0), flush=True)
    cv = curves(rows)
    json.dump({"curves": cv, "us_path": us_path, "us_detail": us_detail, "args": vars(a)}, open(out_json, "w"), indent=1)
    plot(cv, out_json.replace(".json", ".png"))
    print("wrote", out_json)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: Short run to shake out the loop**

Run: `$P learn/condition.py --state smoke --train 3 --probe 2 --arms learn,lesion`
Expected: finishes in a few minutes, writes `results/condition_smoke.json/.png/.jsonl`, `brain_state/smoke/{dw.npy,state.json,provenance.json}`. `w_n_at_floor` should be 0 after 3 trials; if `w_mean_frac` is below -0.5 already, eta is too high: rerun with `--eta 1e-4`.

- [ ] **Step 3: Full run**

Run: `$P learn/condition.py --state v1 --train 30 --probe 5`
Expected: ~4 arms x (30x2 + 7x3x5) trials ~ 660 sims, well under an hour. Then:

Run: `$P learn/condition.py --state v1 --check`
Expected: `ACCEPT`. If `misery avoidance did not rise`: raise `--eta` by 3x and repeat (log every value tried in `results/condition_v1_notes.md`). If the lesion arm moves: bug in `lesion` handling, check `PL.update`.

- [ ] **Step 4: Decide the on-screen behaviour**

```bash
$P - <<'EOF'
import json, numpy as np
rows = [json.loads(l) for l in open("results/condition_v1.jsonl")]
for k in ["dn_DNp01", "dn_DNg29", "dn_DNg84", "dn_DNa02", "dn_DNp04", "avoid_index"]:
    for song in ["misery", "skyhigh"]:
        b = [r[k] for r in rows if r["arm"] == "learn" and r["phase"] == "baseline" and r["song"] == song]
        t = [r[k] for r in rows if r["arm"] == "learn" and r["phase"] == "test" and r["trial"] == 30 and r["song"] == song]
        print("%-12s %-8s baseline %.2f -> trained %.2f  (sd %.2f)" % (k, song, np.mean(b), np.mean(t), np.std(b)))
EOF
```
Pick the DN with the largest song-specific shift in SD units. Write the choice into `results/condition_v1_notes.md`.

- [ ] **Step 5: Commit**

```bash
git add learn/condition.py results/condition_v1.json results/condition_v1.png results/condition_v1_notes.md brain_state/v1
git commit -m "feat(learn): conditioning protocol with lesion/reversed/frozen arms; brain state v1" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 6: Novel-song generalisation and dose curve (data for the reel)

**Files:**
- Modify: nothing; uses `learn/condition.py` outputs

- [ ] **Step 1: Generalisation number**

Mozart is probed in every test block already. Report its avoid_index shift vs Jaccard of its KC fingerprint to Misery's and Sky High's:
```bash
$P - <<'EOF'
import json, numpy as np
from learn import fingerprint as F, condition as C
cv = json.load(open("results/condition_v1.json"))["curves"]["learn"]
fp = {s: set(F.kc_drive(F.song_bands(C.SONGS[s][0], 3.0, C.SONGS[s][1]))[0]) for s in C.SONGS}
j = lambda a, b: len(fp[a] & fp[b]) / len(fp[a] | fp[b])
for s in C.SONGS:
    last = max(cv[s]); print("%-8s avoid shift %+.3f  jac(misery) %.2f jac(skyhigh) %.2f" % (s, cv[s][last][0] - cv[s][0][0], j(s, "misery"), j(s, "skyhigh")))
EOF
```
Expected: Mozart's shift has the sign of whichever trained song it overlaps more, and is smaller than either.

- [ ] **Step 2: Add the numbers to `results/condition_v1_notes.md`** (shift per song, Jaccards, chosen DN, US path, eta) and commit.

```bash
git add results/condition_v1_notes.md
git commit -m "docs(learn): v1 conditioning results and generalisation" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 7: Truth docs

**Files:**
- Modify: `WHAT_IS_REAL.md` (add section), `results/timing.json` (central-active figure)

- [ ] **Step 1: Correction paragraph** (insert after the "Real" list, before "Authored")

```markdown
## Correction, 2026-09-19: the connectome file was a bad build

Every number in this file dated before 2026-09-19, and reels 1-3, ran on
`data/brain_gpu_badbuild_2026-09-16.npz`. Checked against the raw FlyWire v783
release (Zenodo 10676866) and Shiu et al.'s own connectivity table, that file had
3,532,411 neuron pairs where the 5-synapse floor gives 2,700,429; its weights were
25% too high on median; it kept 854,098 pairs below the floor; and it dropped every
input onto the two APL neurons and several other giant cells (22,638 edges). The
cause sits in the Docker volume that built it and is not resolved. Shiu et al. 2024
applied no synapse threshold at all; "as in Shiu" above was wrong.

`data/brain_gpu.npz` is now built on the host from the Zenodo file (loader logic
identical to flypoke's). The central-brain activation figure and every result in
`results/` marked `_v1` or later use it. Older results are kept, not re-run.
```

- [ ] **Step 2: New "Trained" bullet**

Under `## Trained`, add:
```markdown
- **18,674 KC->MBON synapses, and only those**, via dopamine-gated depression
  (`learn/plastic.py`). No gradient. The song reaches the Kenyon cells through an
  authored fly-hash fingerprint (`learn/fingerprint.py`), not the fly's ear.
  Brain state (the synapse deltas) lives in `brain_state/<name>/` and carries
  over between reels.
```

- [ ] **Step 3: Update `results/timing.json`** with the central-active fraction measured in Task 0 step 4 (key `central_active_v783fix`), keep the old key.

- [ ] **Step 4: Commit**

```bash
git add WHAT_IS_REAL.md results/timing.json
git commit -m "docs: correction note for the 2026-09-16 bad connectome build; plastic MB is now Trained" -m "Co-Authored-By: Claude Fable 5.1 <noreply@anthropic.com>"
```

---

### Task 8: Handoff for reel 4

**Files:**
- Create: `.claude/HANDOFF-reel4.md` (in `fly/.claude/`)

- [ ] **Step 1: Write the handoff** (state, commands, numbers, disclosure list). Contents:

```markdown
# Handoff: reel 4 ("I taught the fly to hate Misery")

Spec: flychess/docs/superpowers/specs/2026-09-19-plastic-mb-song-conditioning-design.md
Plan: flychess/docs/superpowers/plans/2026-09-19-plastic-mb-song-conditioning.md
Results: flychess/results/condition_v1.{json,png,jsonl}, notes in condition_v1_notes.md
Brain state used: flychess/brain_state/v1 (provenance.json has every authored value)

Rebuild: cd flychess; P=.venv/Scripts/python.exe; $P learn/condition.py --state v1 --train 30 --probe 5; $P learn/condition.py --state v1 --check

Disclose in pinned comment: fingerprint (fly hash, KC_HZ), US path (grn|dan from provenance.json),
eta/lam/W_MIN, compartment table, corrected connectome (link WHAT_IS_REAL correction).
Reel rules: read ~/.claude/skills/learned/*.md and HANDOFF-reel3.md first, as CLAUDE.md says.
Numbers on screen come from condition_v1.json, never typed.
```

- [ ] **Step 2: Commit** (fly root is not a git repo; the handoff lives outside flychess, no commit).

---

## Self-review

- Spec coverage: substrate (T0, T7), fingerprint (T1), rule + state (T3), compartment table (T2), US path (T4), protocol + controls + readout + curves + check (T5), generalisation (T6), disclosure (T7, T8), error handling: ignition abort (T1 step 5, T4 step 2 assert; add to `trial()` if wanted), floor abort (T5 step 2 note), state sha (T3). `verify_gpu.py` deliberately not re-run: its reference dump is from the bad matrix.
- Names consistent: `Plastic.real/toy/update/push/save/load/summary`, `kc_drive`, `song_bands`, `set_plastic`, `trial`, `readout`, `check_us_path`, `run_arm`, `curves`, `check`.
- Known simplification (ponytail): one 300 ms trial with the clip's mean band vector, not the streamed 3 s clip. Upgrade path: replace `trial()` with `flywatch/sim.run_stream` over the frames if MBON responses are too weak.
