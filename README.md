# RoboPianist

Bimanual Shadow Hands (left + right) on independent 6-DOF gantries play MusicXML scores in MuJoCo under full Earth gravity (`-9.81 m/s²`), from Bach minuets to Chopin Études and 3-staff Pletnev transcriptions.

## End-to-End Pipeline

1. **Expressive MusicXML & MIDI Ingestion (`src/ingest/parse_musicxml.py`)**:
   - Supports both MusicXML (`.mxl`, `.musicxml`) and direct Standard MIDI (`.mid`) via `parse_score()`.
   - Tempo-mapped events with expressive rubato (`rit.`, `rall.`, `allargando`, `accel.`, `a tempo`), dynamic markings (`ppp`–`fff`) with crescendo/diminuendo hairpin interpolation, articulations (`staccato`, `staccatissimo`, `tenuto`, `accent`), trill/mordent ornament expansion, staggered grace-note runs, polyphonic top-voice melody voicing, explicit `<arpeggiate/>` flags, tied-note duration extension, and raw MusicXML `<pedal type="start|stop|change"/>` extraction.
   - Dynamic 3-staff hand redistribution for Liszt/Pletnev/Rachmaninoff notation.
2. **Kinematics-Grounded Bimanual Fingering (`src/fingering/`)**:
   - Joint 2-staff bimanual chord hand-sharing (`redistribute_two_staff_chords`), automatically rescuing unplayable wide-chord inner tones with the opposite hand.
   - Bottom-to-top wide-chord and explicit `<arpeggiate/>` rolling (`expand_rolled_chords`).
   - Cached Viterbi DP solver for right and left hands grounded in exact Shadow Hand kinematics and polyphonic `held_pitches` voice-leading (**97.3%** exact note agreement on the pedagogy benchmark, 100% biomechanical legality).
3. **MuJoCo Physics & Bimanual Control (`src/control/player.py`, `assets/scene_shadow.xml`, `assets/scene_shadow_hinged.xml`, `assets/scene_dual_arm.xml`)**:
   - Full Earth gravity (`0 0 -9.81 m/s²`) with active RNE `qfrc_bias` gravity-compensation feedforward and counterweighted key spring preloads—validated on both prismatic keys (`scene_shadow.xml`) and back-pivoted hinged piano levers (`scene_shadow_hinged.xml`, **204/204 = 100.0%** on Bach Minuet).
   - Whole-body 14-DOF OSQP differential IK controller (`src/control/dual_arm_ik.py`) for dual 7-DOF articulated robot arms (`assets/scene_dual_arm.xml`).
   - Exact X-mirrored left & right Shadow Hands (`0.0001mm` symmetry) with physical RH↔LH palm collision boxes, bimanual crossing hover clearance, and a live 1 kHz OSQP Layer A separation shield (`src/control/servo.py`).
   - Decoupled continuous gantry transport, parallel in-place curled-knuckle white↔black regime switching at `TZ_PRESS = 85mm`, dynamic virtuoso `THJ5` fast-octave tracking, online Layer B adaptive strike-lead, velocity-modulated strikes, and physical key-velocity measurement.
4. **Concert-Grand Audio & Synthesia HUD Video (`src/audio/piano_synth.py`, `scripts/render_video.py`)**:
   - 44.1 kHz stereo physical-modeling piano synth (steel-string inharmonicity, velocity-dependent brightness, hammer transients, damper pedal tails, FFT hall reverb) plus zero-dependency Standard MIDI File export and automatic FluidSynth SoundFont backend when installed.
   - Headless offscreen video renderer with live 3D glowing keys (gold RH / cyan LH), Synthesia-style falling-note preview ribbon, synchronized 88-key mini-keyboard, sustain-pedal badge, and timeline HUD overlay, plus an HTML showcase generator (`scripts/build_showcase.py`).
5. **Residual RL Training & Environment (`src/rl/env.py`, `src/rl/policy.py`, `scripts/train_residual_rl.py`)**:
   - Gymnasium-compatible `BimanualPianoResidualEnv` with physics domain randomization (`±10%` key stiffness, `±8%` actuator gain) layering bounded 16-DOF gantry/finger residuals over the nominal DP+IK controller.
   - Pure-NumPy OpenAI-ES/ARS trainer (`scripts/train_residual_rl.py`, optional `--backend sb3` PPO) that lifts Chopin *Revolutionary Étude*'s rapid octave passage from **37/44 (84.1%)** nominal up to **43/44 (97.7%, 0 strays)** in 6 iterations (`outputs/residual_policy.npz`).

## Quick Start (Unified CLI)

```bash
source .venv/bin/activate

# 1. Build a bimanual plan (with 2-staff sharing & rolled chords) from MusicXML:
PYTHONPATH=. python -m src.cli plan \
  data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl \
  --out data/processed/bach_plan.json --roll-chords

# 2. Headless confirmation + stereo concert-grand WAV export:
PYTHONPATH=. python -m src.cli confirm data/processed/burgmuller.json --hands both

# 3. Render offscreen 3D demo video with live 88-key HUD + stereo WAV:
PYTHONPATH=. python -m src.cli render \
  data/processed/bach_plan.json --hands both --out outputs/bach_bimanual_demo.webp

# 4. Run the 11-piece progressive bimanual benchmark ladder:
PYTHONPATH=. python -m src.cli bench --tier all

# 5. Run quantitative fingering evaluation (built-in suite + optional --pig-dir):
PYTHONPATH=. python -m src.cli eval

# 6. Train a residual RL policy (pure NumPy ES, or --backend sb3):
PYTHONPATH=. python -m src.cli train-rl --iters 6 --pop 4 --out outputs/residual_policy.npz

# 7. Tune DP fingering cost weights & build HTML showcase gallery:
PYTHONPATH=. python -m src.cli tune-dp --trials 20
PYTHONPATH=. python -m src.cli showcase --out outputs/showcase.html

# 8. Watch live interactive MuJoCo playback (macOS requires mjpython):
mjpython -m tests.sim_loop data/processed/burgmuller.json --hands both
```

A note counts as played at 9mm of key travel (keys bottom at 12mm).

## Benchmarks (Full `-9.81 m/s²` Gravity)

### Full-Piece Confirmation (`python -m src.cli confirm`)

| Plan | Hands | Result | Median Latency | Strays |
| --- | --- | --- | ---: | ---: |
| `bach_plan.json` (Bach Minuet in G) | Both | **PASS** 204/204 | 12ms | 0 |
| `swan.json` (Swan Lake Theme) | Both | **PASS** 326/326 | 12ms | 0 |
| `burgmuller.json` (Burgmüller Arabesque) | Both | **PASS** 353/353 | 12ms | 0 |
| `gymnopedie.json` (Gymnopédie No. 1) | Right | **PASS** 134/134 | 22ms | 0 |

### 11-Piece Bimanual Benchmark Ladder (`python -m src.cli bench`, 0 omitted notes)

| Tier | Piece | Hands | Matched | Hit % | Strays | Median Latency |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| Tier 1 | Bach Minuet in G (BWV Anh. 114) | Both | 87/87 | **100.0%** | 0 | 11ms |
| Tier 1 | Satie Gymnopédie No. 1 | Both | 94/97 | 96.9% | 0 | 46ms |
| Tier 1 | Tchaikovsky Swan Lake Theme | Both | 109/109 | **100.0%** | 0 | 12ms |
| Tier 1 | Burgmüller Arabesque Op. 100 | Both | 198/198 | **100.0%** | 0 | 14ms |
| Tier 2 | Clementi Sonatina Op. 36 No. 1 | Both | 137/137 | **100.0%** | 0 | 11ms |
| Tier 2 | Debussy Arabesque No. 1 (L. 66) | Both | 150/152 | 98.7% | 1 | 24ms |
| Tier 2 | Chopin Nocturne in C# minor | Both | 68/69 | 98.6% | 0 | 40ms |
| Tier 3 | Liszt Liebestraum No. 3 | Both | 104/104 | **100.0%** | 0 | 24ms |
| Tier 3 | Chopin Revolutionary Étude Op. 10/12 | Both | 207/226 | 91.6% | 2 | 48ms |
| Tier 3 | Chopin Winter Wind Op. 25/11 (storm) | Both | 86/90 | 95.6% | 0 | 58ms |
| Tier 3 | Tchaikovsky/Pletnev Pas de Deux (3-st) | Both | 189/195 | 96.9% | 0 | 27ms |

**Total across all 11 pieces:** 1,429 / 1,464 notes (**97.6%**), **0 omitted**, **3 strays** (9/11 pieces spotless).

### Quantitative Fingering Evaluation (`python -m src.cli eval`)

- **110 / 113 (97.3%)** exact note agreement across 12 canonical RH & LH scales, arpeggios, Hanon, Bach Minuet, and polyphonic chord passages (**100.0%** biomechanical legality, **0.0%** thumb-on-black). Supports `--pig-dir` for Nakamura's PIG dataset.

## Residual RL Usage

```python
import numpy as np
from src.rl import BimanualPianoResidualEnv

env = BimanualPianoResidualEnv(plan_path="data/processed/bach_plan.json", hands="both")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(np.zeros(env.ACT_DIM, dtype=np.float32))
```

## Tests

```bash
source .venv/bin/activate
PYTHONPATH=. python tests/test_fingering.py
PYTHONPATH=. python tests/test_play.py
PYTHONPATH=. python tests/test_integration.py
PYTHONPATH=. python tests/test_part3_4_5.py
```
