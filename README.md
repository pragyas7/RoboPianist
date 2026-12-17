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
   - Full Earth gravity (`0 0 -9.81 m/s²`) with active RNE `qfrc_bias` gravity-compensation feedforward, 10 fingertip MuJoCo `<touch>` tactile sensors, double-escapement key re-triggering, and counterweighted key spring preloads—validated on both prismatic keys (`scene_shadow.xml`) and back-pivoted hinged piano levers (`scene_shadow_hinged.xml`, **204/204 = 100.0%** on Bach Minuet).
   - Whole-body 14-DOF OSQP differential IK controller (`src/control/dual_arm_ik.py`) for dual 7-DOF articulated robot arms (`assets/scene_dual_arm.xml`).
   - Exact X-mirrored left & right Shadow Hands (`0.0001mm` symmetry) with physical RH↔LH palm collision boxes, bimanual crossing hover clearance, and a live 1 kHz OSQP Layer A separation shield (`src/control/servo.py`).
   - Decoupled continuous gantry transport, parallel in-place curled-knuckle white↔black regime switching at `TZ_PRESS = 85mm`, dynamic virtuoso `THJ5` fast-octave tracking, online Layer B adaptive strike-lead, velocity-modulated strikes, and physical key-velocity measurement.
4. **Concert-Grand Audio & Synthesia HUD Video (`src/audio/piano_synth.py`, `scripts/render_video.py`)**:
   - 44.1 kHz stereo physical-modeling piano synth (steel-string inharmonicity, velocity-dependent brightness, hammer transients, damper pedal tails, FFT hall reverb) plus zero-dependency Standard MIDI File export and automatic FluidSynth SoundFont backend when installed.
   - Headless offscreen video renderer (`av`/H.264 `.mp4` or `.webp`) with live 3D glowing keys (gold RH / cyan LH), Synthesia-style falling-note preview ribbon, synchronized 88-key mini-keyboard, sustain-pedal badge, and timeline HUD overlay, plus an HTML concert showcase generator (`scripts/build_showcase.py`).
5. **Residual RL, OT-CFM Flow Generalist & World-Model MPC (`src/rl/`)**:
   - Gymnasium-compatible `BimanualPianoResidualEnv` (`src/rl/env.py`) with physics domain randomization (`±10%` key stiffness, `±8%` actuator gain) layering bounded 16-DOF gantry/finger residuals over the nominal DP+IK controller.
   - Pure-NumPy OpenAI-ES/ARS trainer (`scripts/train_residual_rl.py`, optional `--backend sb3` PPO) that lifts Chopin *Revolutionary Étude*'s rapid octave passage from **37/44 (84.1%)** nominal up to **43/44 (97.7%, 0 strays)** in 6 iterations (`outputs/residual_policy.npz`).
   - **Zero-Shot Kinematic Teacher Dataset & OT-CFM Flow Matching Generalist** (`scripts/generate_dataset.py`, `src/rl/flow_policy.py`, `scripts/train_flow_generalist.py`): records RP1M-style multi-song key-anchored trajectories across the conservatory repertoire and trains an Optimal-Transport Conditional Flow Matching velocity network with 8-step ODE sampling (`outputs/flow_generalist.npz`).
   - **Contact-Aware Residual Latent World-Model + Online MPPI MPC** (`src/rl/world_model.py`, `scripts/benchmark_world_model.py`): TD-MPC2-style residual latent dynamics + reward model with vectorized latent-space MPPI planning for rapid sim-to-real adaptation under harsh physics perturbations (`+40%` key stiffness, `-28%` actuator gain, `+4.5mm` lateral drift).

## Quick Start (Unified CLI)

```bash
source .venv/bin/activate

# 1. Build a bimanual plan (with 2-staff sharing & rolled chords) from MusicXML:
PYTHONPATH=. python -m src.cli plan \
  data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl \
  --out data/processed/bach_plan.json --roll-chords

# 2. Headless confirmation + stereo concert-grand WAV export:
PYTHONPATH=. python -m src.cli confirm data/processed/burgmuller.json --hands both

# 3. Render offscreen 3D demo video (.mp4 with synced audio or .webp) with live 88-key HUD:
PYTHONPATH=. python -m src.cli render \
  data/processed/bach_plan.json --hands both --out outputs/bach_bimanual_demo.mp4

# 4. Run the 16-piece Conservatory + Official RoboPianist 20 Hz F1 benchmark ladder:
PYTHONPATH=. python -m src.cli bench --suite conservatory --tier all --json-out outputs/conservatory_bench.json

# 5. Run quantitative fingering evaluation (built-in suite + optional --pig-dir):
PYTHONPATH=. python -m src.cli eval

# 6. Train a residual RL policy (pure NumPy ES, or --backend sb3):
PYTHONPATH=. python -m src.cli train-rl --iters 6 --pop 4 --out outputs/residual_policy.npz

# 7. Generate multi-song teacher dataset, train OT-CFM Flow Matching generalist & benchmark World-Model MPC:
PYTHONPATH=. python -m src.cli dataset --max-pieces 8 --out outputs/kinematic_teacher_dataset.npz
PYTHONPATH=. python -m src.cli train-flow --epochs 100 --out outputs/flow_generalist.npz
PYTHONPATH=. python -m src.cli bench-wm --rollouts 6

# 8. Tune DP fingering cost weights & build HTML showcase gallery:
PYTHONPATH=. python -m src.cli tune-dp --trials 20
PYTHONPATH=. python -m src.cli showcase --out outputs/showcase.html

# 9. Watch live interactive MuJoCo playback (macOS requires mjpython):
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

### 16-Piece Conservatory + Official RoboPianist 20 Hz F1 Benchmark (`python -m src.cli bench`, 0 omitted)

Evaluated with the official RoboPianist (Zakka et al., CoRL 2023) **20 Hz Frame-wise F1** and strict `mir_eval`-style **±50ms Onset F1** (`src/eval/metrics.py`):

| Tier | Piece | Matched | Hit % | 20 Hz F1 | ±50ms F1 | Strays | Median Lat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | **100.0%** | **0.903** | 0.975 | 0 | -8ms |
| Tier 1 | Bach Minuet in G (BWV Anh. 114) | 87/87 | **100.0%** | **0.971** | **1.000** | 0 | -8ms |
| Tier 1 | Mozart Sonata in C (K. 545, mvt 1) | 145/145 | **100.0%** | **0.891** | **1.000** | 0 | -1ms |
| Tier 1 | Beethoven Für Elise (WoO 59) | 173/176 | 98.3% | **0.807** | 0.938 | 0 | -2ms |
| Tier 2 | **RoboPianist Official: Twinkle (Rousseau)** | 32/32 | **100.0%** | **0.930** | **1.000** | 0 | -8ms |
| Tier 2 | **RoboPianist Official: Nocturne Op. 9/2** | 67/67 | **100.0%** | **0.854** | **0.941** | 0 | 3ms |
| Tier 2 | Beethoven Moonlight Sonata (mvt 1) | 182/184 | 98.9% | 0.665 | 0.989 | 0 | -5ms |
| Tier 2 | Mozart Rondo alla Turca (K. 331) | 179/179 | **100.0%** | **0.845** | 0.975 | 1 | -2ms |
| Tier 2 | Debussy Clair de Lune | 113/118 | 95.8% | **0.856** | 0.944 | 1 | 2ms |
| Tier 2 | Scott Joplin Maple Leaf Rag (stride) | 189/189 | **100.0%** | **0.838** | 0.984 | 0 | 7ms |
| Tier 3 | Liszt Liebestraum No. 3 | 104/104 | **100.0%** | **0.813** | 0.990 | 0 | 7ms |
| Tier 3 | Chopin Ballade No. 1 in G minor | 127/128 | 99.2% | **0.806** | 0.933 | 0 | 2ms |
| Tier 3 | Chopin Revolutionary Étude Op. 10/12 | 225/226 | **99.6%** | 0.571 | 0.872 | 0 | 12ms |
| Tier 3 | Chopin Winter Wind Op. 25/11 (storm) | 90/90 | **100.0%** | **0.858** | 0.901 | 1 | 12ms |
| Tier 3 | Liszt La Campanella (Paganini No. 3) | 124/124 | **100.0%** | 0.720 | 0.944 | 1 | 3ms |
| Tier 3 | Tchaikovsky/Pletnev Pas de Deux (3-st) | 192/195 | 98.5% | 0.562 | 0.907 | 0 | 7ms |

**Total across all 16 pieces:** 2,190 / 2,205 notes (**99.3%**, 10/16 pieces at 100.0%), **0.806** mean official 20 Hz Frame F1 (vs. OmniPianist 0.550 zero-shot; 12/16 pieces ≥ 0.80), **0.956** mean ±50ms Onset F1 (3 pieces at 1.000), **0 omitted**, **4 strays** (12/16 pieces spotless). Legacy 11-piece suite (`--suite legacy`): 1,429 / 1,464 (**97.6%**), 0 omitted, 3 strays.

### Sim-to-Real Adaptation: Residual Latent World-Model MPC (`python -m src.cli bench-wm`)

Under severe unmodeled sim-to-real mismatch (`+40%` key stiffness, `-28%` finger actuator gain, `+4.5mm` lateral hand-to-keyboard drift) with a 6-rollout physical adaptation budget:

| Method | Rollouts | Hits | Strays | 20 Hz F1 | ±60ms F1 | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unadapted Base Controller (`action=0`) | 0 | 18/44 | 0 | 0.115 | 0.042 | 18.00 |
| Model-Free Residual RL (ES, HandelBot-style) | 6 | 18/44 | 0 | 0.115 | 0.042 | 18.00 |
| **Residual Latent World-Model + MPPI MPC (Ours)** | **6** | **23/44** | **0** | **0.148** | **0.080** | **22.37** |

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
