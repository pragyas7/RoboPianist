# RoboPianist

[![CI](https://github.com/pragyas7/RoboPianist/actions/workflows/ci.yml/badge.svg)](https://github.com/pragyas7/RoboPianist/actions/workflows/ci.yml)

Bimanual Shadow Hands (left + right) on independent 6-DOF gantries and a true 62-DOF dual 7-DOF KUKA-arm + Shadow Hand robot play MusicXML & MIDI scores in MuJoCo under full Earth gravity (`-9.81 m/s²`), from Bach minuets to Chopin Études and 3-staff Pletnev transcriptions.

## End-to-End Pipeline

1. **Expressive MusicXML & MIDI Ingestion (`src/ingest/parse_musicxml.py`)**:
   - Supports both MusicXML (`.mxl`, `.musicxml`) and direct Standard MIDI (`.mid`) via `parse_score()`.
   - Tempo-mapped events with expressive rubato (`rit.`, `rall.`, `allargando`, `accel.`, `a tempo`), dynamic markings (`ppp`–`fff`) with crescendo/diminuendo hairpin interpolation, articulations (`staccato`, `staccatissimo`, `tenuto`, `accent`), key-signature-aware trill/mordent ornament expansion, staggered grace-note runs, polyphonic top-voice melody voicing, explicit `<arpeggiate/>` flags, tied-note duration extension, and explicit sustain-pedal extraction from both raw MusicXML `<pedal type="start|stop|change"/>` tags and Standard MIDI CC64 events.
   - Dynamic 3-staff hand redistribution for Liszt/Pletnev/Rachmaninoff notation.
2. **Kinematics-Grounded Bimanual Fingering (`src/fingering/`)**:
   - Joint 2-staff bimanual chord hand-sharing & cross-staff sustained-bass accompaniment rescue (`redistribute_two_staff_chords`), automatically rescuing unplayable wide-chord inner tones and handing cross-staff inner triplets (e.g., *Moonlight Sonata*) to a free nearby hand so the bass hand physically holds whole-measure octaves.
   - Bottom-to-top wide-chord and explicit `<arpeggiate/>` rolling (`expand_rolled_chords`).
   - Cached Viterbi DP solver for right and left hands grounded in exact Shadow Hand kinematics and polyphonic `held_pitches` voice-leading (**97.35%** exact note agreement on the canonical pedagogy suite, 100% biomechanical legality), plus an optional **Z₂-Canonical Neuro-Symbolic DP transition scorer (`src/fingering/neural_scorer.py`)** lifting held-out real human-pianist agreement on Chopin *Revolutionary Étude* from **39.6% → 47.7% (+8.1%)** with 9,761 parameters, and a complete **Nakamura PIG v1.2** multi-annotator evaluator (`M_gen`, `M_high`, `M_soft`, `M_rec`).
3. **Modular MuJoCo Physics & Bimanual Control (`src/control/`, `assets/scene_shadow.xml`, `assets/scene_shadow_hinged.xml`, `assets/scene_dual_arm.xml`)**:
   - Clean 5-module control architecture: `src/control/ik.py` (damped-least-squares finger IK & retract poses), `src/control/gantry_planner.py` (Gauss-Seidel lookahead smoothing, polyphonic frame-locking & pedaling), `src/control/finger_fsm.py` (1 kHz per-finger strike/hold/release FSM, curled-knuckle flips & online Layer B lead adaptation), `src/control/safety_shield.py` (bimanual crossing hover & 1 kHz OSQP Layer A separation shield), and `src/control/player.py` (top-level orchestrator).
   - Full Earth gravity (`0 0 -9.81 m/s²`) with active RNE `qfrc_bias` gravity-compensation feedforward, 10 fingertip MuJoCo `<touch>` tactile sensors, **physical 1-DOF spring-loaded CC64 sustain-pedal actuator (`sustain_pedal` + `A_sustain_pedal`)** with score-aware damper-lift string latching (`sounding_roll_20hz` & measured pedal intervals for FluidSynth audio), double-escapement key re-triggering, and counterweighted key spring preloads—validated on prismatic keys (`scene_shadow.xml`), back-pivoted hinged piano levers (`scene_shadow_hinged.xml`, **204/204 = 100.0%** on Bach Minuet), and a **true 62-DOF dual-arm hardware scene** (`assets/scene_dual_arm.xml`: 2× 7-DOF KUKA-class arms + 2× articulated 24-DOF Shadow Hands, 55 actuators incl. CC64 sustain pedal, 10 touch sensors, physical RH↔LH palm boxes & same-hand inter-finger collision capsules) playing full concert pieces end-to-end via `DualArmConcertPlayer` (`src/control/dual_arm_ik.py`, 12-D SE(3) whole-body OSQP IK with wrist & elbow separation constraints: **781/785 = 99.49%**, **0.872** mean 20 Hz F1, **0.946** mean ±50ms Onset F1, **0** palm collisions, **0** joint limit violations).
   - Exact X-mirrored left & right Shadow Hands (`0.0001mm` symmetry) with physical RH↔LH palm collision boxes, bimanual crossing hover clearance, and a live 1 kHz OSQP Layer A separation shield (`src/control/servo.py`).
   - Decoupled continuous gantry transport, parallel in-place curled-knuckle white↔black regime switching at `TZ_PRESS = 85mm`, dynamic virtuoso `THJ5` fast-octave tracking, online Layer B adaptive strike-lead, velocity-modulated strikes, and physical key-velocity measurement.
4. **Concert-Grand SoundFont Audio & Synthesia HUD Video (`src/audio/piano_synth.py`, `scripts/render_video.py`)**:
   - Automatic **FluidSynth + Concert-Grand SoundFont (`.sf2`)** audio rendering (place any `.sf2` at `assets/piano.sf2` or set `ROBO_PIANIST_SOUNDFONT`, e.g. FreePats Salamander Grand Yamaha C5; `-g 1.0` with 0.88 peak normalization), with seamless zero-dependency fallback to the built-in 44.1 kHz stereo physical-modeling piano synth + Standard MIDI File export.
   - Headless offscreen video renderer (`ffmpeg` / `imageio-ffmpeg` H.264 `.mp4` or `.webp`) with live 3D glowing keys (gold RH / cyan LH), Synthesia-style falling-note preview ribbon, synchronized 88-key mini-keyboard, sustain-pedal badge, and timeline HUD overlay, plus an HTML concert showcase generator (`scripts/build_showcase.py`).
5. **Residual RL, PyTorch Flow Matching Transformer & TD-MPC2 World-Model MPC (`src/rl/`)**:
   - Gymnasium-compatible `BimanualPianoResidualEnv` (`src/rl/env.py`, `OBS_DIM=134`) with physics domain randomization (`±10%` key stiffness, `±8%` actuator gain), **10-D peak fingertip `<touch>` tactile forces + 10-D per-finger tracking lag + 4-D active key deficit & neighbor-key lateral slip observations**, and physically pure `ctrl`-only gantry + virtual-stiffness residuals (`q_cmd = q_nom + beta * (q_nom - q_act)`).
   - Pure-NumPy OpenAI-ES/ARS trainer (`scripts/train_residual_rl.py`, optional `--backend sb3` PPO) lifting Chopin *Revolutionary Étude*'s rapid octave passage from **37/44 (84.1%)** nominal up to **43/44 (97.7%, 0 strays)** in 6 iterations (`outputs/residual_policy.npz`).
   - **Zero-Shot Z₂ Mirror-Equivariant Flow Matching Transformer v2 (`ActionChunkFlowTransformer`, `MirroredBimanualController`, `src/rl/flow_policy.py`)**: Exploits exact RH↔LH X-mirror equivariance (`0.0000` joint difference across all 22 Shadow Hand DOFs) so a single **5.11M-parameter** 4-layer `d_model=256` SDPA DiT AdaLN-Zero Transformer controls both hands in one batched MPS/CUDA ODE forward pass (`H=8` @ 40 Hz, anchor-consistent world-space chunk decoding, causal-confusion-free **120-D Finger-Aligned + Leap-Aware** canonical score + tactile/key-depth input, 2 online MuJoCo DAgger rounds). Trained on Apple MPS GPU across **316,648 canonical frames (66 minutes of bimanual piano across 59 multi-composer training songs from Conservatory + Legacy + `music21.corpus`)** (`outputs/mirror_v2_dataset.npz` → `outputs/flow_mirror_v2.pt`), achieving **0.750 Mean Unseen Zero-Shot 20 Hz F1** and **0.504 Mean ±50ms Onset F1** across 3 completely unseen songs (**0.882** on unseen *Official Twinkle*, **0.704** on unseen *Official Nocturne Op. 9/2*, **0.664** on unseen *Chopin Nocturne C# minor*, **0.934** in-dist on *Bach Minuet*) — **+0.200 above OmniPianist's published `0.550` zero-shot average**. Pure-NumPy `ConditionalFlowMatchingPolicy` preserved for zero-torch environments.
   - **Tactile-Feedback Context-Conditioned TD-MPC2 (`TDMPC2WorldModel`, `TDMPC2Planner`, `src/rl/world_model.py`)**: **1.18M-parameter** SimNorm encoder + **non-redundant piece-invariant online tactile/proprioceptive System-ID context encoder** `c = g_theta({lag, contact_err, a, r, tactile})` trained on multi-probe regime pools + Test-Time Latent Context Adaptation (TTCA) + multi-step latent dynamics + Two-Hot SymLog distributional reward & 5-head CQL-regularized Q-ensemble + horizon-wide policy prior + 10-D fingertip tactile force head + calibrated-anchor trust-region MPPI planner. Pretrained across 90 multi-piece DR episodes and adapts online in **6 physical rollouts** with **zero hardcoded drift sign**, recovering **`0/44 → 42/44` (`95.5%`, `0` strays, `±60ms F1 = 0.326`)** under `+65%` stiff / `-45%` gain / `+7.0mm` drift, **`7/44 → 33/44` (`0` strays, `20 Hz F1 = 0.257`)** on unseen opposite `-7.5mm` drift + `2.0×` damping, **`10/21 → 21/21` (`100.0%`, `20 Hz F1 = 0.966`)** on unseen asymmetric *Bach Minuet*, and **`18/32 → 32/32` (`100.0%`, `20 Hz F1 = 0.925`)** on unseen *Official Twinkle*.

## Installation & Quick Start (Unified `robopianist` CLI)

Install editable (`pyproject.toml`) to get the `robopianist` CLI without needing `PYTHONPATH=.`:

```bash
# Fetch Shadow Hand meshes (4.6 MB sparse checkout from google-deepmind/mujoco_menagerie):
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set shadow_hand

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[torch]"          # add .[demo] for optional Gradio UI (built-in HTTP UI needs no extras)
robopianist --help

# 0. Launch the interactive web studio (drop any .mxl/.mid -> 3D MuJoCo video + 20 Hz F1 report):
robopianist demo --port 7860

# 1. Build a bimanual plan (with 2-staff sharing & rolled chords) from MusicXML:
robopianist plan \
  data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl \
  --out data/processed/bach_plan.json --roll-chords

# 2. Headless confirmation + stereo concert-grand WAV export:
robopianist confirm data/processed/bach_plan.json --hands both

# 3. Render offscreen 3D demo video (.mp4 with synced audio or .webp) with live 88-key HUD:
robopianist render \
  data/processed/bach_plan.json --hands both --out outputs/bach_bimanual_demo.mp4
#    Or render on the full 62-DOF dual 7-DOF KUKA arm + Shadow Hand robot:
robopianist render \
  data/processed/bach_plan.json --hands both --dual-arm --out outputs/concert_dual_arm_bach.mp4

# 4. Run the 16-piece Conservatory + Official RoboPianist 20 Hz F1 benchmark (or 62-DOF dual-arm Tier 3 / hinged-key suites):
robopianist bench --suite conservatory --tier all --json-out outputs/conservatory_bench.json
robopianist dual-arm --tier3 --json-out outputs/dual_arm_tier3_bench.json
robopianist dual-arm --hinged --json-out outputs/dual_arm_hinged_bench.json

# 4b. Benchmark physical ppp-fff strike velocity calibration & zero-lookahead streaming MIDI / QWERTY teleop:
robopianist bench-dynamics --json-out outputs/dynamics_bench.json
robopianist teleop --midi-file data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl --max-seconds 10
robopianist teleop --keyboard

# 5. Run quantitative fingering evaluation & train Z2 Neuro-Symbolic DP scorer (pedagogy, MusicXML & PIG v1.2):
robopianist eval --extended --mxl-dir data/raw
robopianist train-fingering --mxl-dir data/raw --out outputs/neural_fingering.pt

# 6. Train a residual RL policy (pure NumPy ES, or --backend sb3):
robopianist train-rl --iters 6 --pop 4 --out outputs/residual_policy.npz

# 7. Generate 316k-frame 62-piece Z2 mirror-v2 40Hz dataset, train or eval zero-shot Flow Transformer v2 + DAgger & TD-MPC2 (MPS/CUDA/CPU):
robopianist dataset --mode mirror --obs-version v2 --all-builtin --music21-corpus 40 --max-pieces 0 --full --max-sec 75 --hz 40 --workers 6 --out outputs/mirror_v2_dataset.npz
robopianist train-flow --dataset outputs/mirror_v2_dataset.npz --backend torch --d-model 256 --layers 4 --heads 4 --gantry-weight 4.0 --epochs 40 --dagger-rounds 2 --dagger-pieces 10 --out outputs/flow_mirror_v2.pt
robopianist train-flow --eval-only --checkpoint outputs/flow_mirror_v2.pt --hinged        # zero-shot transfer to hinged keys
robopianist train-flow --eval-only --checkpoint outputs/flow_mirror_v2.pt --dual-arm      # zero-shot transfer to 62-DOF dual-arm
robopianist render data/raw/repertoire/robopianist_twinkle_rousseau.mid --policy flow --out outputs/twinkle_flow.mp4
robopianist bench-wm --backend torch --multi-piece --unseen-suite --rollouts 6 --out outputs/tdmpc2_world_model.pt

# 8. Run full-length (--full) concert marathon stress tests, tune DP costs, export PDF, check assets & build showcase:
robopianist bench-full --json-out outputs/full_length_bench.json
robopianist tune-dp --trials 25
robopianist export-pdf data/processed/bach_plan.json --out outputs/bach_plan.pdf
robopianist download-assets --check
robopianist showcase --out outputs/showcase.html

# 9. Watch live interactive MuJoCo playback (macOS requires mjpython; --dual-arm & --hardware-realistic supported):
mjpython -m src.cli play data/processed/bach_plan.json --hands both --dual-arm --realtime
```

A note counts as played at 9mm of key travel (keys bottom at 12mm).

## Benchmarks (Full `-9.81 m/s²` Gravity)

### Full-Piece Confirmation (`python -m src.cli confirm`)

| Plan | Hands | Result | Median Latency | Strays |
| --- | --- | --- | ---: | ---: |
| `bach_plan.json` (Bach Minuet in G) | Both | **PASS** 204/204 | 4ms | 0 |
| `swan.json` (Swan Lake Theme) | Both | **PASS** 326/326 | 12ms | 0 |
| `burgmuller.json` (Burgmüller Arabesque) | Both | **PASS** 353/353 | 12ms | 0 |
| `gymnopedie.json` (Gymnopédie No. 1) | Right | **PASS** 134/134 | 22ms | 0 |

### 16-Piece Conservatory + Official RoboPianist 20 Hz F1 Benchmark (`python -m src.cli bench`, 0 omitted)

Evaluated with the official RoboPianist (Zakka et al., CoRL 2023) **20 Hz Frame-wise F1** (both strict finger-only `key_roll_20hz` and physical 1-DOF CC64 damper-pedal `sounding_roll_20hz`) and strict `mir_eval`-style **±50ms Onset F1** (`src/eval/metrics.py`):

| Tier | Piece | Matched | Hit % | 20 Hz F1 (Finger) | CC64 F1 (Pedal) | ±50ms F1 | Strays | Median Lat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | **100.0%** | **0.903** | **0.906** | 0.975 | 0 | -8ms |
| Tier 1 | Bach Minuet in G (BWV Anh. 114) | 87/87 | **100.0%** | **0.971** | **0.971** | **1.000** | 0 | -8ms |
| Tier 1 | Mozart Sonata in C (K. 545, mvt 1) | 145/145 | **100.0%** | **0.891** | **0.891** | **1.000** | 0 | -3ms |
| Tier 1 | Beethoven Für Elise (WoO 59) | 173/176 | 98.3% | **0.812** | **0.812** | 0.938 | 0 | -2ms |
| Tier 2 | **RoboPianist Official: Twinkle (Rousseau)** | 32/32 | **100.0%** | **0.930** | **0.930** | **1.000** | 0 | -8ms |
| Tier 2 | **RoboPianist Official: Nocturne Op. 9/2** | 67/67 | **100.0%** | **0.855** | **0.859** | **0.941** | 0 | 3ms |
| Tier 2 | Beethoven Moonlight Sonata (mvt 1) | 184/184 | **100.0%** | 0.781 | **0.795** | 0.978 | 0 | 4ms |
| Tier 2 | Mozart Rondo alla Turca (K. 331) | 179/179 | **100.0%** | **0.845** | **0.845** | 0.975 | 1 | -2ms |
| Tier 2 | Debussy Clair de Lune | 113/118 | 95.8% | **0.846** | **0.882** | 0.862 | 2 | 2ms |
| Tier 2 | Scott Joplin Maple Leaf Rag (stride) | 189/189 | **100.0%** | **0.838** | **0.859** | 0.984 | 0 | 7ms |
| Tier 3 | Liszt Liebestraum No. 3 | 104/104 | **100.0%** | **0.838** | **0.850** | 0.990 | 0 | 2ms |
| Tier 3 | Chopin Ballade No. 1 in G minor | 127/128 | 99.2% | **0.806** | **0.828** | 0.933 | 0 | 2ms |
| Tier 3 | Chopin Revolutionary Étude Op. 10/12 | 225/226 | **99.6%** | 0.571 | 0.627 | 0.872 | 0 | 12ms |
| Tier 3 | Chopin Winter Wind Op. 25/11 (storm) | 90/90 | **100.0%** | **0.859** | **0.859** | 0.901 | 1 | 12ms |
| Tier 3 | Liszt La Campanella (Paganini No. 3) | 124/124 | **100.0%** | 0.720 | 0.720 | 0.944 | 1 | 3ms |
| Tier 3 | Tchaikovsky/Pletnev Pas de Deux (3-st) | 192/195 | 98.5% | 0.565 | 0.661 | 0.907 | 0 | 7ms |

**Total across all 16 pieces:** 2,187 / 2,205 notes (**99.2%**, **10/16** pieces at 100.0%), **0.812** mean strict finger-only 20 Hz Frame F1 (**0.873** with physical 1-DOF CC64 damper pedal honoring explicit MusicXML `<pedal>` marks; vs. OmniPianist 0.550 zero-shot), **0.941** mean ±50ms Onset F1 (3 pieces at 1.000), **0 omitted**, **3 strays** (13/16 pieces spotless), **0 RH↔LH palm collisions across all 16 pieces** (down from 387). Legacy 11-piece suite (`--suite legacy`): 1,429 / 1,464 (**97.6%**), 0 omitted, 3 strays.

### Full-Length (`--full`) Concert Marathon Stress Tests (`scripts/bench_full_length.py`)

Un-windowed, end-to-end MuJoCo executions of entire multi-minute virtuoso concert works under full Earth gravity (`-9.81 m/s²`):

| Piece (Full-Length) | Matched | Hit % | 20 Hz F1 (Finger) | CC64 F1 (Pedal) | ±50ms F1 | Omitted | Strays | Median Lat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chopin Ballade No. 1 in G minor | 4,964/5,020 | **98.9%** | **0.794** | **0.865** | **0.927** | 0 | **0** | 6ms |
| Chopin Winter Wind Op. 25/11 (storm) | 3,138/3,174 | **98.9%** | 0.720 | **0.892** | **0.906** | 0 | **0** | 12ms |
| Liszt La Campanella (Paganini No. 3) | 4,004/4,155 | **96.4%** | 0.632 | **0.900** | 0.866 | 0 | **0** | 8ms |
| Tchaikovsky/Pletnev Pas de Deux (3-staff) | 3,662/3,854 | **95.0%** | 0.664 | **0.894** | 0.856 | 0 | 1 | 10ms |

**Full-length total across 4 concert marathons:** **15,768 / 16,203 notes (97.32%)**, **0.703** mean finger-only 20 Hz F1 (**0.888** with physical CC64 damper pedal honoring explicit MusicXML `<pedal>` marks), **0.889** mean ±50ms F1, **0 omitted**, **1 stray total** across 16,203 concert notes, and an **89% reduction in palm collisions** (`3,777 → 423`, with **0** on full *Winter Wind* and **7** across 5,020 notes of *Ballade No. 1*).

### True 62-DOF Dual 7-DOF Arm + Articulated Shadow Hand Concert Benchmark (`python -m src.cli dual-arm`)

End-to-end physical piano execution on `assets/scene_dual_arm.xml` (2× 7-DOF KUKA-class arms + 2× 24-DOF Shadow Hands + 88 keys = 150 total DOFs, `-9.81 m/s²` gravity with 62-DOF RNE gravity comp, 12-D SE(3) whole-body OSQP IK enforcing joint/velocity limits plus inter-wrist & inter-elbow clearance, and live RH↔LH palm + same-hand inter-finger collision monitoring):

| Piece (62-DOF Dual-Arm Robot) | Matched | Hit % | 20 Hz F1 | ±50ms F1 | Strays | Wrist RMS (R/L) | Ori RMS (R/L) | Min Sep (W/E) | Palm Col / Lim Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RoboPianist Official: Twinkle (Rousseau)** | 32/32 | **100.0%** | **0.914** | **1.000** | 0 | 4.8 / 3.4 mm | 0.21° / 0.15° | 194 / 211 mm | 0 / 0 |
| **RoboPianist Official: Nocturne Op. 9/2** | 66/67 | 98.5% | **0.833** | 0.851 | 0 | 10.9 / 20.9 mm | 0.39° / 1.08° | 90 / 164 mm | 0 / 0 |
| **Bach Minuet in G (BWV Anh. 114, full)** | 204/204 | **100.0%** | **0.946** | **0.998** | 0 | 4.2 / 3.2 mm | 0.10° / 0.08° | 127 / 194 mm | 0 / 0 |
| Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | **100.0%** | **0.888** | **0.963** | 1 | 5.7 / 2.1 mm | 0.13° / 0.07° | 147 / 198 mm | 0 / 0 |
| Mozart Sonata in C (K. 545, mvt 1) | 145/145 | **100.0%** | **0.881** | **0.993** | 0 | 8.2 / 4.6 mm | 0.27° / 0.11° | 124 / 221 mm | 0 / 0 |
| Beethoven Für Elise (WoO 59) | 173/176 | 98.3% | **0.769** | 0.870 | 0 | 6.9 / 13.8 mm | 0.24° / 0.54° | 62 / 221 mm | 0 / 0 |

**6-Piece 62-DOF Dual-Arm Prismatic Total:** **781 / 785 notes (99.49%)**, **0.872** mean official 20 Hz Frame F1, **0.946** mean ±50ms Onset F1, **1 stray** (5/6 pieces spotless), **0 RH↔LH palm collisions**, **0 joint limit violations**.

**Expanded 10-Piece Tier 1–3 Virtuoso & 62-DOF Hinged-Key Lever Suites (`robopianist dual-arm --tier3` & `--hinged`, `assets/scene_dual_arm_hinged.xml`):**

| Suite / Piece (True 62-DOF Dual-Arm Robot) | Matched | Hit % | 20 Hz F1 | CC64 F1 | ±50ms F1 | Strays | Palm Col / Lim Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 3: Liszt *Liebestraum No. 3* (prismatic) | 104/104 | **100.0%** | **0.839** | **0.882** | **0.990** | 1 | **0 / 0** |
| Tier 3: Liszt *La Campanella* (prismatic) | 124/124 | **100.0%** | 0.692 | **0.920** | 0.884 | 1 | **0 / 0** |
| Tier 3: Tchaikovsky/Pletnev *Pas de Deux* (3-st) | 187/195 | **95.9%** | 0.538 | **0.864** | 0.807 | **0** | **0 / 0** |
| Tier 3: Chopin *Revolutionary Étude* Op. 10/12 | 217/226 | **96.0%** | 0.514 | **0.694** | 0.698 | 2 | **0 / 0** |
| **10-Piece Tier 1–3 Total (prismatic, 7/10 at 100%)** | **1,414/1,434** | **98.61%** | **0.783** | **0.874** | **0.902** | 5 | **0 / 0** |
| **6-Piece 62-DOF Hinged-Key Levers (`--hinged`, 5/6 at 100%)** | **782/785** | **99.62%** | **0.895** | **0.896** | **0.955** | 2 | **0 / 0** |

Render a synced Salamander Grand concert video with `robopianist render data/processed/bach_plan.json --hands both --dual-arm --out outputs/concert_dual_arm_bach.mp4`.

### Expressive Dynamics Calibration & Zero-Lookahead Online MIDI Teleop (`robopianist bench-dynamics` & `teleop`)

- **7-Step `ppp → fff` Physical Strike Velocity Calibration (`vel = 28..122`, white & black keys):** peak key-travel velocity sensors (`calibrate_physical_velocity`, separate white/black/thumb axes) achieve **14/14** matched, **Pure-Physical Pearson `r = 0.984` (MAE `4.4` MIDI units)**, **Blended Pearson `r = 0.997` (MAE `1.9`)**, and **1.09×** dynamic range (`102/94`).
- **5-Piece Expressive Repertoire Dynamics & CC64 Pedaling (`Nocturne Op. 9/2`, `Moonlight`, `Clair de Lune`, `Ballade No. 1`, `Winter Wind`):** **Mean Blended Pearson `r = 0.855` (MAE `5.8`)**, **Mean Pure-Physical `r = 0.536` (MAE `13.0`, *Moonlight* `r = 0.662`, *Ballade* `r = 0.654`)**, **Mean Physical CC64 Pedal IoU = `0.957`** (`0.908–0.984`, honoring explicit MusicXML `<pedal>` marks).
- **Zero-Lookahead Streaming MIDI / QWERTY Keyboard Teleop (`src/control/midi_teleop.py`, `robopianist teleop`):** strict online event-by-event MuJoCo execution with biomechanical `OnlineFingeringAssigner` + physical span-release guard achieves **40/42 (95.2%, 42.8 ms latency)** on *Bach Minuet in G* and **30/34 (88.2%, 45.0 ms latency)** on *Official Twinkle* with zero future lookahead.

### Zero-Shot Neural Generalist: Z₂ Mirror-Equivariant Flow Matching Transformer v2 (`robopianist train-flow`)

Pure neural closed-loop MuJoCo rollouts (no teacher FSM at test time) from a single **5.11M-param** 4-layer `d_model=256` Z₂ mirror-equivariant DiT Transformer (`H=8` @ 40 Hz, **120-D Finger-Aligned + Leap-Aware** causal-confusion-free score + tactile/key-depth input, anchor-consistent world-space decoding) trained on **59 multi-composer songs (316,648 frames / 66 min)** + 2 online DAgger rounds on Apple MPS GPU, evaluated on **3 completely unseen held-out pieces** across **three embodiments with zero retraining**:

| Split | Piece | Gantry Prismatic 20 Hz F1 | **Gantry Hinged (`--hinged`)** | **62-DOF Dual-Arm (`--dual-arm`)** | **62-DOF ±50ms Onset F1** |
| --- | --- | ---: | ---: | ---: | ---: |
| In-Dist | Bach Minuet in G (BWV Anh. 114) | 0.934 | **0.936** | **0.935** | **0.810** |
| In-Dist | Bach WTC I Prelude No. 1 (BWV 846) | 0.796 | **0.800** | **0.803** | **0.620** |
| **Unseen Zero-Shot** | **RoboPianist Official: Twinkle (Rousseau)** | **0.882** | 0.881 | 0.873 | **0.684** |
| **Unseen Zero-Shot** | **RoboPianist Official: Nocturne Op. 9/2** | 0.704 | **0.722** | 0.704 | **0.447** |
| **Unseen Zero-Shot** | **Chopin Nocturne in C# minor** | 0.664 | 0.645 | **0.741** | **0.498** |
| **Mean Unseen Zero-Shot (3 pieces)** | *vs. OmniPianist 0.550 zero-shot* | **0.750** | **0.749** (Onset 0.531) | **0.773** (+0.223 vs OmniPianist) | **0.543** |

### Sim-to-Real Adaptation: Tactile-Feedback Context-Conditioned TD-MPC2 (`python -m src.cli bench-wm --backend torch --multi-piece --unseen-suite`)

Using `BimanualPianoResidualEnv`'s 134-D tactile/proprioceptive observations (10-D peak fingertip `<touch>` + 10-D per-finger tracking lag + 4-D key deficit & lateral slip), exact 1 kHz strike tracking, piece-invariant online System-ID context encoder + TTCA, CQL-regularized 5-head Q-ensemble, and calibrated-anchor trust-region MPPI (`1.18M` params on Apple MPS GPU, 6-rollout adaptation budget, zero hardcoded drift sign):

**Primary Benchmark (`+65%` key stiffness, `-45%` actuator gain, `+7.0mm` lateral drift, Chopin *Revolutionary*):**

| Method | Rollouts | Hits | Strays | 20 Hz F1 | ±60ms F1 | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unadapted Base Controller (`action=0`) | 0 | 0/44 | 0 | 0.000 | 0.000 | 0.00 |
| Model-Free Residual RL (ES, HandelBot-style) | 6 | 0/44 | 0 | 0.000 | 0.000 | 0.00 |
| **Tactile-Context TD-MPC2 (Ours)** | **6** | **42/44 (95.5%)** | **0** | **0.297** | **0.326** | **42.40** |

**Unseen Physics Regimes & Unseen Piece Generalization (Exact Same Pretrained Tactile TD-MPC2, 6 Rollouts):**

| Unseen Regime | Base Hits | Adapted Hits | Strays | Base 20 Hz F1 | Adapted 20 Hz F1 | Inferred Drift (R/L) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Opposite Drift (`-7.5mm`) + Extreme Stiff (`+80%`) + `2.0×` Damp (*Revolutionary*) | 7/44 | **33/44 (75.0%)** | **0** | 0.069 | **0.257** | `-4.4 / -4.9 mm` |
| **Asymmetric RH `+7.0mm` / LH `-6.5mm` + `1.5×` Damp (*Unseen Bach Minuet*)** | 10/21 | **21/21 (100.0%)** | **0** | 0.731 | **0.966** | `+4.2 / -1.3 mm` |
| **Unseen Piece: Official Twinkle** (`+70%` Stiff, `-50%` Gain, `1.8×` Damp, `+6.5mm`) | 18/32 | **32/32 (100.0%)** | **0** | 0.649 | **0.925** | `+3.7 / +6.6 mm` |

### Quantitative Fingering Evaluation & Neuro-Symbolic DP (`robopianist eval` & `train-fingering`)

- **Core Pedagogy Suite (12 canonical passages):** **110 / 113 (97.35%)** exact note agreement across RH & LH scales, arpeggios, Hanon, Bach Minuet, and polyphonic triads (**100.0%** biomechanical legality, **0.00%** thumb-on-black). Extended 20-passage conservatory suite (`--extended`): **168 / 205 (81.95%)**, **100.0%** legal.
- **Real Published Human-Pianist MusicXML `<fingering>` Held-Out 30% Benchmark (`robopianist train-fingering --mxl-dir data/raw`):**
  Trained across all **1,096** real published human-pianist `<fingering>` transitions discovered recursively under `data/raw/**/*.mxl` (Chopin *Revolutionary Étude* + Chopin *Ballade No. 1*, strict chronological 70/30 train-prefix / unseen-suffix split, 9,761-parameter Z₂ hand-canonical `NeuralTransitionScorer` blended inside `DPSolver` with hard `BiomechanicalHand` legality):

| Unseen Held-Out 30% Score Suffix | Symbolic Biomechanical DP | Neuro-Symbolic Z₂ DP (Ours) | Delta | Legality |
| --- | ---: | ---: | ---: | ---: |
| Chopin *Revolutionary Étude* Op. 10/12 (LH held-out 30%) | 42/102 (41.2%) | **53/102 (52.0%)** | **+10.8%** | 98.2% |
| Chopin *Revolutionary Étude* Op. 10/12 (RH held-out 30%) | 2/9 (22.2%) | 2/9 (22.2%) | +0.0% | 77.7% |
| Chopin *Ballade No. 1* Op. 23 (RH held-out 30%) | 63/147 (42.9%) | **65/147 (44.2%)** | **+1.4%** | 90.4% |
| Chopin *Ballade No. 1* Op. 23 (LH held-out 30%) | 37/76 (48.7%) | 29/76 (38.2%) | -10.5% | 92.5% |
| **Total Real Human-Pianist Held-Out (4 tracks, 334 notes)** | **144/334 (43.1%)** | **149/334 (44.6%)** | **+1.5%** | — |

- **Official Nakamura PIG v1.2 Multi-Annotator Benchmark (`M_gen`, `M_high`, `M_soft`, `M_rec`):** download of the 150-piece dataset requires nonprofit academic registration at `https://beam.kisarazu.ac.jp/saito/research/PianoFingeringDataset/register.php`. Once extracted locally, run full multi-annotator evaluation & 80/20 piece-disjoint Neuro-Symbolic DP training against published baselines (Nakamura FHMM, DeepFingering BiLSTM, ArGNN):
  ```bash
  robopianist eval --pig-dir /path/to/PianoFingeringDataset_v1.2
  robopianist train-fingering --pig-dir /path/to/PianoFingeringDataset_v1.2 --out outputs/neural_fingering_pig.pt
  robopianist tune-dp --pig-dir /path/to/PianoFingeringDataset_v1.2 --trials 40
  ```

## Residual RL Usage

```python
import numpy as np
from src.rl import BimanualPianoResidualEnv

env = BimanualPianoResidualEnv(plan_path="data/processed/bach_plan.json", hands="both")
obs, info = env.reset(seed=0)
obs, reward, terminated, truncated, info = env.step(np.zeros(env.ACT_DIM, dtype=np.float32))
```

## Tests & CI

GitHub Actions CI (`.github/workflows/ci.yml`) runs all 4 test suites + `robopianist --help` on Python 3.10 & 3.11 under headless OSMesa MuJoCo on every push/PR to `main`. Run locally (no `PYTHONPATH=.` required after `pip install -e .`):

```bash
source .venv/bin/activate
python tests/test_fingering.py
python tests/test_play.py
python tests/test_integration.py
python tests/test_part3_4_5.py
```
