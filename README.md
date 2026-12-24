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
   - Full Earth gravity (`0 0 -9.81 m/s²`) with active RNE `qfrc_bias` gravity-compensation feedforward, 10 fingertip MuJoCo `<touch>` tactile sensors, **physical 1-DOF spring-loaded CC64 sustain-pedal actuator (`sustain_pedal` + `A_sustain_pedal`)** with score-aware damper-lift string latching (`sounding_roll_20hz` & measured pedal intervals for FluidSynth audio), double-escapement key re-triggering, and counterweighted key spring preloads—validated on prismatic keys (`scene_shadow.xml`), back-pivoted hinged piano levers (`scene_shadow_hinged.xml`, **204/204 = 100.0%** on Bach Minuet), and a **true 62-DOF dual-arm hardware scene** (`assets/scene_dual_arm.xml`: 2× 7-DOF KUKA-class arms + 2× articulated 24-DOF Shadow Hands, 55 actuators incl. CC64 sustain pedal, 10 touch sensors, physical RH↔LH palm boxes & same-hand inter-finger collision capsules) playing full concert pieces end-to-end via `DualArmConcertPlayer` (`src/control/dual_arm_ik.py`, 12-D SE(3) whole-body OSQP IK with wrist & elbow separation constraints: **781/785 = 99.49%**, **0.878** mean 20 Hz F1, **0.948** mean ±50ms Onset F1, **0** palm collisions, **0** joint limit violations; **782/785 = 99.62%**, **0.882** F1 with every arm joint capped at the real KUKA iiwa **3.1 rad/s** spec).
   - Exact X-mirrored left & right Shadow Hands (`0.0001mm` symmetry) with physical RH↔LH palm collision boxes, bimanual crossing hover clearance, and a live 1 kHz OSQP Layer A separation shield (`src/control/servo.py`).
   - Decoupled continuous gantry transport, parallel in-place curled-knuckle white↔black regime switching at `TZ_PRESS = 85mm`, dynamic virtuoso `THJ5` fast-octave tracking, online Layer B adaptive strike-lead, velocity-modulated strikes, and physical key-velocity measurement.
4. **Concert-Grand SoundFont Audio & Synthesia HUD Video (`src/audio/piano_synth.py`, `scripts/render_video.py`)**:
   - Automatic **FluidSynth + Concert-Grand SoundFont (`.sf2`)** audio rendering (place any `.sf2` at `assets/piano.sf2` or set `ROBO_PIANIST_SOUNDFONT`, e.g. FreePats Salamander Grand Yamaha C5; `-g 1.0` with 0.88 peak normalization), with seamless zero-dependency fallback to the built-in 44.1 kHz stereo physical-modeling piano synth + Standard MIDI File export.
   - Headless offscreen video renderer (`ffmpeg` / `imageio-ffmpeg` H.264 `.mp4` or `.webp`) with live 3D glowing keys (gold RH / cyan LH), Synthesia-style falling-note preview ribbon, synchronized 88-key mini-keyboard, sustain-pedal badge, and timeline HUD overlay, plus an HTML concert showcase generator (`scripts/build_showcase.py`).
5. **Residual RL, PyTorch Flow Matching Transformer & TD-MPC2 World-Model MPC (`src/rl/`)**:
   - Gymnasium-compatible `BimanualPianoResidualEnv` (`src/rl/env.py`, `OBS_DIM=134`) with physics domain randomization (`±10%` key stiffness, `±8%` actuator gain), **10-D peak fingertip `<touch>` tactile forces + 10-D per-finger tracking lag + 4-D active key deficit & neighbor-key lateral slip observations**, and physically pure `ctrl`-only gantry + virtual-stiffness residuals (`q_cmd = q_nom + beta * (q_nom - q_act)`).
   - Pure-NumPy OpenAI-ES/ARS trainer (`scripts/train_residual_rl.py`, optional `--backend sb3` PPO) lifting Chopin *Revolutionary Étude*'s rapid octave passage from **37/44 (84.1%)** nominal up to **43/44 (97.7%, 0 strays)** in 6 iterations (`outputs/residual_policy.npz`).
   - **Zero-Shot Z₂ Mirror-Equivariant Flow Matching Transformer v2 (`ActionChunkFlowTransformer`, `MirroredBimanualController`, `src/rl/flow_policy.py`)**: Exploits exact RH↔LH X-mirror equivariance (`0.0000` joint difference across all 22 Shadow Hand DOFs) so a single **5.11M-parameter** 4-layer `d_model=256` SDPA DiT AdaLN-Zero Transformer controls both hands in one batched MPS/CUDA ODE forward pass (`H=8` @ 40 Hz, anchor-consistent world-space chunk decoding, causal-confusion-free **120-D Finger-Aligned + Leap-Aware** canonical score + tactile/key-depth input, 2 online MuJoCo DAgger rounds). Trained on Apple MPS GPU on **316,648 canonical frames (66 minutes of bimanual piano from Conservatory + Legacy + `music21.corpus`)**, with checkpoints selected on 4 separate validation songs and the 3 zero-shot test songs excluded from training, validation and DAgger (`outputs/mirror_v2_dataset.npz` → `outputs/flow_mirror_v2.pt`), achieving **0.773 Mean Unseen Zero-Shot 20 Hz F1** and **0.520 Mean ±50ms Onset F1** across 3 completely unseen songs (**0.888** on unseen *Official Twinkle*, **0.669** on unseen *Official Nocturne Op. 9/2*, **0.762** on unseen *Chopin Nocturne C# minor*, **0.936** in-dist on *Bach Minuet*) — **+0.223 above OmniPianist's published `0.550` zero-shot average**. Pure-NumPy `ConditionalFlowMatchingPolicy` preserved for zero-torch environments.
   - **Tactile-Feedback Context-Conditioned TD-MPC2 (`TDMPC2WorldModel`, `TDMPC2Planner`, `src/rl/world_model.py`)**: **1.18M-parameter** SimNorm encoder + **non-redundant piece-invariant online tactile/proprioceptive System-ID context encoder** `c = g_theta({lag, contact_err, a, r, tactile})` trained on multi-probe regime pools + Test-Time Latent Context Adaptation (TTCA) + multi-step latent dynamics + Two-Hot SymLog distributional reward & 5-head CQL-regularized Q-ensemble + horizon-wide policy prior + 10-D fingertip tactile force head + calibrated-anchor trust-region MPPI planner. Pretrained across 90 multi-piece DR episodes and adapts online in **6 physical rollouts** with **zero hardcoded drift sign**, recovering, averaged over 5 seeds (`--seed 0..4`, all with `0` strays), **`0/44 → 43/44` (`42–44`, `±60ms F1 = 0.87`, `20 Hz F1 = 0.13`)** under `+65%` stiff / `-45%` gain / `+7.0mm` drift, **`4/44 → 38/44` (`36–42`)** on unseen opposite `-7.5mm` drift + `2.0×` damping, **`10/21 → 21/21`** on unseen asymmetric *Bach Minuet* (`20 Hz F1 = 0.924`), and **`18/32 → 32/32`** on unseen *Official Twinkle* (`20 Hz F1 = 0.914`) in every seed.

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
| `swan.json` (Swan Lake Theme) | Both | **PASS** 326/326 | 2ms | 0 |
| `burgmuller.json` (Burgmüller Arabesque) | Both | **PASS** 353/353 | -4ms | 0 |
| `gymnopedie.json` (Gymnopédie No. 1) | Right | **PASS** 134/134 | 5ms | 0 |

*Burgmüller* previously failed confirmation with 3–4 extra key-downs (C5 / C6 struck ~95ms early in fast A–B–C runs): motion smoothing could shift the hand up to 11mm from a single white-key note's ideal pose, leaving the index fingertip straddling two keys. That slack is now capped at 8mm (`SINGLE_FINGER_TX_SLACK_FAST`, `src/control/gantry_planner.py`), which removes them with no cost on the 16-piece suite.

### 16-Piece Conservatory + Official RoboPianist 20 Hz F1 Benchmark (`python -m src.cli bench`, 0 omitted)

Evaluated with the official RoboPianist (Zakka et al., CoRL 2023) **20 Hz Frame-wise F1** (both strict finger-only `key_roll_20hz` and physical 1-DOF CC64 damper-pedal `sounding_roll_20hz`) and strict `mir_eval`-style **±50ms Onset F1** (`src/eval/metrics.py`):

| Tier | Piece | Matched | Hit % | 20 Hz F1 (Finger) | CC64 F1 (Pedal) | ±50ms F1 | Strays | Median Lat |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | **100.0%** | **0.906** | **0.908** | **1.000** | 0 | -8ms |
| Tier 1 | Bach Minuet in G (BWV Anh. 114) | 87/87 | **100.0%** | **0.969** | **0.969** | **1.000** | 0 | -7ms |
| Tier 1 | Mozart Sonata in C (K. 545, mvt 1) | 145/145 | **100.0%** | **0.891** | **0.891** | 0.993 | 0 | -3ms |
| Tier 1 | Beethoven Für Elise (WoO 59) | 172/176 | 97.7% | **0.814** | **0.892** | 0.954 | 0 | 4ms |
| Tier 2 | **RoboPianist Official: Twinkle (Rousseau)** | 32/32 | **100.0%** | **0.924** | **0.969** | **1.000** | 0 | -8ms |
| Tier 2 | **RoboPianist Official: Nocturne Op. 9/2** | 67/67 | **100.0%** | **0.846** | **0.949** | 0.882 | 0 | 10ms |
| Tier 2 | Beethoven Moonlight Sonata (mvt 1) | 184/184 | **100.0%** | 0.777 | 0.793 | 0.973 | 0 | 11ms |
| Tier 2 | Mozart Rondo alla Turca (K. 331) | 179/179 | **100.0%** | **0.848** | **0.848** | 0.994 | 0 | 0ms |
| Tier 2 | Debussy Clair de Lune | 113/118 | 95.8% | **0.841** | **0.816** | 0.918 | 1 | 6ms |
| Tier 2 | Scott Joplin Maple Leaf Rag (stride) | 189/189 | **100.0%** | **0.856** | **0.876** | **1.000** | 0 | 1ms |
| Tier 3 | Liszt Liebestraum No. 3 | 104/104 | **100.0%** | **0.836** | **0.882** | 0.990 | 0 | 4ms |
| Tier 3 | Chopin Ballade No. 1 in G minor | 127/128 | 99.2% | **0.810** | **0.822** | 0.941 | 0 | 1ms |
| Tier 3 | Chopin Revolutionary Étude Op. 10/12 | 221/226 | 97.8% | 0.592 | 0.738 | 0.944 | 0 | 5ms |
| Tier 3 | Chopin Winter Wind Op. 25/11 (storm) | 90/90 | **100.0%** | **0.881** | **0.953** | 0.984 | 1 | 3ms |
| Tier 3 | Liszt La Campanella (Paganini No. 3) | 123/124 | 99.2% | 0.715 | **0.928** | 0.947 | 0 | 4ms |
| Tier 3 | Tchaikovsky/Pletnev Pas de Deux (3-st) | 191/195 | 97.9% | 0.551 | **0.916** | 0.808 | 0 | 13ms |

**Total across all 16 pieces:** 2,185 / 2,205 notes (**99.1%**, **10/16** pieces at 100.0%), **0.816** mean strict finger-only 20 Hz Frame F1 (**0.884** with physical 1-DOF CC64 damper pedal honoring explicit MusicXML `<pedal>` marks; vs. OmniPianist 0.550 zero-shot), **0.958** mean ±50ms Onset F1 (4 pieces at 1.000), **0 omitted**, **2 strays** (14/16 pieces spotless), **0 RH↔LH palm collisions across all 16 pieces** (down from 387). Legacy 11-piece suite (`--suite legacy`): 1,453 / 1,464 (**99.2%**), **0.827** 20 Hz F1, **0.959** ±50ms F1, 0 omitted, 5 strays.

**Fast-passage strike timing (predictive trigger, `src/control/finger_fsm.py`):** in fast passages the FSM previously waited for the gantry to finish each leap before starting a strike, landing ~40–50 ms late on runs of octave leaps (the hand cannot move until the previous notes release). It now commits to the strike while the gantry is still converging and gates each finger's descent every tick on a conservative time-to-alignment estimate (constant-velocity ETA × 1.65, the measured p95 ratio for the decelerating gantry), so the slow thumb starts immediately while quick fingers wait until the hand is within 2.5 mm; fast-passage thumb strikes also use 3.5× strike stiffness. Against the previous controller (current numbers include the later planner and shield fixes): Revolutionary ±50ms onset F1 0.806 → 0.944, La Campanella 0.931 → 0.947, Pas de Deux 0.793 → 0.808, mean onset 0.945 → 0.958 and 20 Hz F1 0.814 → 0.816 with unchanged strays (1 note fewer on Revolutionary, 226 notes).

### Full-Length (`--full`) Concert Marathon Stress Tests (`scripts/bench_full_length.py`)

Un-windowed, end-to-end MuJoCo executions of entire multi-minute virtuoso concert works under full Earth gravity (`-9.81 m/s²`):

| Piece (Full-Length) | Matched | Hit % | 20 Hz F1 (Finger) | CC64 F1 (Pedal) | ±50ms F1 | Omitted | Strays | Median Lat |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chopin Ballade No. 1 in G minor | 4,961/5,020 | **98.8%** | **0.796** | **0.865** | **0.943** | 0 | **0** | 5ms |
| Chopin Winter Wind Op. 25/11 (storm) | 3,137/3,174 | **98.8%** | 0.743 | **0.898** | **0.935** | 0 | **0** | 4ms |
| Liszt La Campanella (Paganini No. 3) | 3,999/4,155 | 96.2% | 0.644 | **0.904** | 0.892 | 0 | **0** | 5ms |
| Tchaikovsky/Pletnev Pas de Deux (3-staff) | 3,671/3,854 | 95.3% | 0.666 | **0.896** | 0.873 | 0 | 2 | 9ms |

**Full-length total across 4 concert marathons:** **15,768 / 16,203 notes (97.32%)**, **0.712** mean finger-only 20 Hz F1 (**0.891** with physical CC64 damper pedal honoring explicit MusicXML `<pedal>` marks), **0.910** mean ±50ms F1, **0 omitted**, **2 strays total** across 16,203 concert notes, and **0** RH↔LH palm-contact steps** across all four marathons (`3,777 → 423 → 0`). The last 423 came from a units bug in the Layer A shield (the separation row was scaled by `dt`, so its quadratic slack penalty was 10× weaker than nominal velocity tracking and the FSM simply out-voted it). It is now a velocity-unit control barrier `v_rh − v_lh ≥ γ·(min_sep − dx)`, plus a stacked-hands rule: while the palms overlap in X neither hand may close the vertical gap, and an idle lower hand yields sideways when it blocks the upper hand's next note.

*Where the remaining full-length misses come from* (La Campanella 156 / Pas de Deux 183 missed notes): about half are **fast repeated notes** re-struck every 64–96ms. The biggest single pattern is La Campanella's finger substitution on a repeated D♯ (5th finger, then 4th, ~74ms apart). The 5th finger has just played a white key and must flip into its black-key posture (curl, lift, uncurl), which can only start after it releases. The flip takes over 80ms, so the note's deadline passes; faster or shallower flips (`FLIP_SPEED_SCALE`, `FLIP_CURL_J0`) did not help. The rest are non-repeated notes, including ~30 notes the Pas de Deux planner drops from 3-staff chords it cannot reach.

### True 62-DOF Dual 7-DOF Arm + Articulated Shadow Hand Concert Benchmark (`python -m src.cli dual-arm`)

End-to-end physical piano execution on `assets/scene_dual_arm.xml` (2× 7-DOF KUKA-class arms + 2× 24-DOF Shadow Hands + 88 keys = 150 total DOFs, `-9.81 m/s²` gravity with 62-DOF RNE gravity comp, 12-D SE(3) whole-body OSQP IK enforcing joint/velocity limits plus inter-wrist & inter-elbow clearance, and live RH↔LH palm + same-hand inter-finger collision monitoring):

| Piece (62-DOF Dual-Arm Robot) | Matched | Hit % | 20 Hz F1 | ±50ms F1 | Strays | Wrist RMS (R/L) | Ori RMS (R/L) | Min Sep (W/E) | Palm Col / Lim Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RoboPianist Official: Twinkle (Rousseau)** | 32/32 | **100.0%** | **0.925** | **1.000** | 0 | 4.4 / 3.3 mm | 0.18° / 0.13° | 181 / 200 mm | 0 / 0 |
| **RoboPianist Official: Nocturne Op. 9/2** | 67/67 | **100.0%** | **0.845** | 0.847 | 0 | 9.9 / 18.6 mm | 0.33° / 0.92° | 90 / 162 mm | 0 / 0 |
| **Bach Minuet in G (BWV Anh. 114, full)** | 204/204 | **100.0%** | **0.950** | **0.995** | 0 | 4.1 / 3.1 mm | 0.11° / 0.08° | 127 / 194 mm | 0 / 0 |
| Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | **100.0%** | **0.885** | **0.963** | 1 | 5.5 / 2.0 mm | 0.14° / 0.07° | 146 / 198 mm | 0 / 0 |
| Mozart Sonata in C (K. 545, mvt 1) | 145/145 | **100.0%** | **0.885** | **0.997** | 0 | 7.7 / 4.4 mm | 0.27° / 0.11° | 122 / 222 mm | 0 / 0 |
| Beethoven Für Elise (WoO 59) | 172/176 | 97.7% | 0.776 | 0.886 | 0 | 6.7 / 12.7 mm | 0.21° / 0.46° | 59 / 221 mm | 0 / 0 |

**6-Piece 62-DOF Dual-Arm Prismatic Total:** **781 / 785 notes (99.49%)**, **0.877** mean official 20 Hz Frame F1, **0.948** mean ±50ms Onset F1, **1 stray** (5/6 pieces spotless), **0 RH↔LH palm collisions**, **0 joint limit violations**.

**KUKA iiwa Hardware-Speed Benchmark (`robopianist dual-arm --hardware-realistic`, all 14 arm joints capped at the real 3.1 rad/s spec):** arm joints track a velocity-bounded reference integrator (anti-windup window + 12ms velocity-feedforward lead, so the PD servos reach the full 3.1 rad/s instead of lagging), and a lookahead leap arc raises each wrist target in proportion to its remaining lateral travel (`hw_leap_*` in `DualArmConcertPlayer.play`) so speed-limited arms clear the keys during leaps instead of dragging fingertips across them (Nocturne LH leap strays 7 → 0 on the 3-piece tuning subset).

| Piece (62-DOF @ 3.1 rad/s) | Matched | Hit % | 20 Hz F1 | ±50ms F1 | Strays | Wrist RMS (R/L) | Ori RMS (R/L) | Min Sep (W/E) | Palm Col / Lim Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **RoboPianist Official: Twinkle (Rousseau)** | 32/32 | **100.0%** | **0.933** | **1.000** | 0 | 5.3 / 3.8 mm | 0.56° / 0.38° | 185 / 232 mm | 0 / 0 |
| **RoboPianist Official: Nocturne Op. 9/2** | 67/67 | **100.0%** | **0.834** | 0.696 | 0 | 14.3 / 28.6 mm | 1.18° / 2.57° | 87 / 206 mm | 0 / 0 |
| **Bach Minuet in G (BWV Anh. 114, full)** | 204/204 | **100.0%** | **0.952** | **0.988** | 0 | 4.2 / 3.1 mm | 0.35° / 0.26° | 120 / 194 mm | 0 / 0 |
| Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | **100.0%** | **0.898** | **0.975** | 0 | 5.7 / 2.0 mm | 0.44° / 0.16° | 143 / 198 mm | 0 / 0 |
| Mozart Sonata in C (K. 545, mvt 1) | 145/145 | **100.0%** | **0.892** | 0.931 | 0 | 9.1 / 4.9 mm | 0.85° / 0.38° | 120 / 248 mm | 0 / 0 |
| Beethoven Für Elise (WoO 59) | 173/176 | 98.3% | 0.783 | 0.906 | 1 | 7.5 / 17.4 mm | 0.66° / 1.53° | 57 / 240 mm | 0 / 0 |

**6-Piece KUKA 3.1 rad/s Total:** **782 / 785 notes (99.62%)**, **0.882** mean 20 Hz F1, **0.916** mean ±50ms Onset F1, **1 stray**, **0** palm collisions, **0** joint limit violations — on par with the unconstrained 28 rad/s arms (previous 3.1 rad/s controller: 94.65% hits, 0.814 F1, 0.649 onset F1, 4 strays).

**Expanded 10-Piece Tier 1–3 Virtuoso & 62-DOF Hinged-Key Lever Suites (`robopianist dual-arm --tier3` & `--hinged`, `assets/scene_dual_arm_hinged.xml`):**

| Suite / Piece (True 62-DOF Dual-Arm Robot) | Matched | Hit % | 20 Hz F1 | CC64 F1 | ±50ms F1 | Strays | Palm Col / Lim Viol |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 3: Liszt *Liebestraum No. 3* (prismatic) | 104/104 | **100.0%** | **0.839** | **0.882** | **0.990** | 1 | **0 / 0** |
| Tier 3: Liszt *La Campanella* (prismatic) | 124/124 | **100.0%** | 0.692 | **0.920** | 0.892 | 1 | **0 / 0** |
| Tier 3: Tchaikovsky/Pletnev *Pas de Deux* (3-st) | 187/195 | **95.9%** | 0.533 | **0.863** | 0.735 | 1 | **0 / 0** |
| Tier 3: Chopin *Revolutionary Étude* Op. 10/12 | 220/226 | **97.3%** | 0.526 | 0.711 | 0.761 | 2 | **0 / 0** |
| **10-Piece Tier 1–3 Total (prismatic, 7/10 at 100%)** | **1,416/1,434** | **98.74%** | **0.785** | **0.889** | **0.907** | 6 | **0 / 0** |
| **6-Piece 62-DOF Hinged-Key Levers (`--hinged`, 5/6 at 100%)** | **782/785** | **99.62%** | **0.897** | **0.930** | **0.952** | 1 | **0 / 0** |

Render a synced Salamander Grand concert video with `robopianist render data/processed/bach_plan.json --hands both --dual-arm --out outputs/concert_dual_arm_bach.mp4`.

### Expressive Dynamics Calibration & Zero-Lookahead Online MIDI Teleop (`robopianist bench-dynamics` & `teleop`)

- **7-Step `ppp → fff` Physical Strike Velocity Calibration (`vel = 28..122`, white & black keys):** peak key-travel velocity sensors (`calibrate_physical_velocity`, separate white/black/thumb axes) achieve **14/14** matched, **Pure-Physical Pearson `r = 0.993` (MAE `3.3` MIDI units)**, **Blended Pearson `r = 0.998` (MAE `1.4`)**, and **1.07×** dynamic range (`101/94`).
- **5-Piece Expressive Repertoire Dynamics & CC64 Pedaling (`Nocturne Op. 9/2`, `Moonlight`, `Clair de Lune`, `Ballade No. 1`, `Winter Wind`):** **Mean Blended Pearson `r = 0.838` (MAE `5.5`)**, **Mean Pure-Physical `r = 0.529` (MAE `12.4`; *Nocturne* `r = 0.742`, *Moonlight* `r = 0.663`, *Ballade* `r = 0.592`)**, **Mean Physical CC64 Pedal IoU = `0.968`** (`0.930–0.984`, honoring explicit MusicXML `<pedal>` marks). Pure-physical tracking uses Layer B online strike-velocity calibration (`AdaptiveVelocityController`, `src/control/finger_fsm.py`): each strike's measured key velocity nudges a per-`(finger, black/white)` strike-stiffness multiplier (re-measured on the same code without it: pure-physical `r = 0.511`, staircase `r = 0.984`). Fast passages keep nominal stiffness (weakening them delayed Revolutionary strikes). *Winter Wind* is only `r = 0.090` (0.151 before the stiffer fast-passage thumb strikes that buy the timing gains above): its fast notes all share one score velocity (97) yet land anywhere from 20 to 127, so its error is strike-to-strike *variance* driven by fingertip start height and travel time (`r ≈ −0.46` / `−0.49`), not a per-finger bias an online calibration can remove.
- **Fingertip Contact Forces (10 MuJoCo `<touch>` sensors, per-contact peak across all 16 conservatory excerpts, ~2.3k contacts):** median **9.1 N**, p90 **45 N**, p99 **96 N** (from 116 N), p99.9 **168 N** (from 201 N), **0.96%** of contacts above 100 N (from 1.32%). The rare ~200–480 N maxima are 1–3 ms glancing impacts of a releasing or fast-striking fingertip against a neighbouring (usually black) key, not sustained press forces; outside fast passages releasing fingers now retract at `RELEASE_SPEED_SCALE = 1.10` (was 1.65), which trims that tail. Softer fingertip contacts (`solref` 15–30 ms with `priority=1`) were tested and rejected: deeper penetration wedges fingertips against key edges, *raising* peak forces to ~500 N and costing up to 5.6 points of hit rate on the 16-piece suite.
- **Zero-Lookahead Streaming MIDI / QWERTY Keyboard Teleop (`src/control/midi_teleop.py`, `robopianist teleop`):** strict online event-by-event MuJoCo execution with biomechanical `OnlineFingeringAssigner` + physical span-release guard achieves **40/42 (95.2%, 42.8 ms latency)** on *Bach Minuet in G* and **30/34 (88.2%, 45.2 ms latency)** on *Official Twinkle* with zero future lookahead.

### Zero-Shot Neural Generalist: Z₂ Mirror-Equivariant Flow Matching Transformer v2 (`robopianist train-flow`)

Pure neural closed-loop MuJoCo rollouts (no teacher FSM at test time) from a single **5.11M-param** 4-layer `d_model=256` Z₂ mirror-equivariant DiT Transformer (`H=8` @ 40 Hz, **120-D Finger-Aligned + Leap-Aware** causal-confusion-free score + tactile/key-depth input, anchor-consistent world-space decoding) trained on **55 multi-composer songs** (from the 316,648-frame / 66-min dataset; 4 further songs form the checkpoint-selection validation split) + 2 online DAgger rounds on Apple MPS GPU, evaluated on **3 completely unseen held-out pieces** across **three embodiments with zero retraining**:

| Split | Piece | Gantry Prismatic 20 Hz F1 | **Gantry Hinged (`--hinged`)** | **62-DOF Dual-Arm (`--dual-arm`)** | **62-DOF ±50ms Onset F1** |
| --- | --- | ---: | ---: | ---: | ---: |
| In-Dist | Bach Minuet in G (BWV Anh. 114) | 0.936 | **0.941** | **0.942** | **0.761** |
| In-Dist | Bach WTC I Prelude No. 1 (BWV 846) | 0.788 | **0.793** | **0.791** | **0.609** |
| **Unseen Zero-Shot** | **RoboPianist Official: Twinkle (Rousseau)** | **0.888** | 0.879 | 0.879 | **0.605** |
| **Unseen Zero-Shot** | **RoboPianist Official: Nocturne Op. 9/2** | 0.669 | **0.705** | **0.709** | **0.576** |
| **Unseen Zero-Shot** | **Chopin Nocturne in C# minor** | 0.762 | 0.723 | **0.765** | **0.543** |
| **Mean Unseen Zero-Shot (3 pieces)** | *vs. OmniPianist 0.550 zero-shot* | **0.773** (Onset 0.520) | **0.769** (Onset 0.554) | **0.784** (+0.234 vs OmniPianist) | **0.575** |

*Protocol:* the previous v2 checkpoint (`0.750` / `0.505` prismatic) selected its best epoch on the 3 test songs themselves. `train-flow` now holds out a separate validation split (`--val-holdout auto`: 4 songs drawn with a fixed seed from the non-test pieces — Clementi Sonatina Op. 36/1, Mozart K. 156 mvt 2, Beethoven Op. 18/1 mvt 1, Haydn Op. 1/1 mvt 5), refuses to overwrite an existing checkpoint without `--overwrite`, and asserts that DAgger never rolls out validation or test pieces. The clean retrain scores slightly *higher* (0.773 vs 0.750), so the leak was not inflating the result; with one training seed and 3 test songs, the difference itself is within noise. Rollouts start directly from the raw score (pose & duration from the first notes) rather than from the classical planner's `init_run()`.

**Fingering-Free Flow v3 (`robopianist train-flow --fingering-free`, `outputs/flow_mirror_v3_nofinger.pt`):** the same 5.11M-param transformer and hyperparameters, trained on the same 316,648 frames with a 128-D score-only observation rebuilt from raw pitches (held/onset notes ordered by key position, previous/next clusters, leap features; no finger slots or finger one-hots), and evaluated with the DP fingering solver hard-disabled at test time (`no_dp_fingering` guard). It is clearly **worse** than v2 — fingering carries real information the policy does not recover from pitch lookahead alone:

| Split | Piece | v2 (DP fingering, previous checkpoint) 20 Hz F1 / Onset / Strays | **v3 fingering-free** 20 Hz F1 / Onset / Strays |
| --- | --- | ---: | ---: |
| In-Dist | Bach Minuet in G | 0.933 / 0.757 / 41 | 0.847 / 0.539 / 127 |
| In-Dist | Bach WTC I Prelude No. 1 | 0.796 / 0.579 / 55 | 0.712 / 0.473 / 252 |
| Unseen | Official Twinkle | 0.882 / 0.684 / 20 | 0.658 / 0.607 / 30 |
| Unseen | Official Nocturne Op. 9/2 | 0.704 / 0.398 / 94 | 0.575 / 0.256 / 253 |
| Unseen | Chopin Nocturne C# minor | 0.664 / 0.433 / 94 | 0.500 / 0.171 / 402 |
| **Mean Unseen** | | **0.750 / 0.505** | 0.578 / 0.345 |

v3 hits about as many notes as v2 but presses 3–4× more wrong keys; DAgger relabelling with the fingered teacher made it worse (0.645 → 0.578 mean unseen F1 before → after), and it scores 0.578 / 0.346 on hinged keys (v2: 0.749 / 0.527). Palm collisions are 0 for both.

### Sim-to-Real Adaptation: Tactile-Feedback Context-Conditioned TD-MPC2 (`python -m src.cli bench-wm --backend torch --multi-piece --unseen-suite`)

Using `BimanualPianoResidualEnv`'s 134-D tactile/proprioceptive observations (10-D peak fingertip `<touch>` + 10-D per-finger tracking lag + 4-D key deficit & lateral slip), exact 1 kHz strike tracking, piece-invariant online System-ID context encoder + TTCA, CQL-regularized 5-head Q-ensemble, and calibrated-anchor trust-region MPPI (`1.18M` params on Apple MPS GPU, 6-rollout adaptation budget, zero hardcoded drift sign):

**Primary Benchmark (`+65%` key stiffness, `-45%` actuator gain, `+7.0mm` lateral drift, Chopin *Revolutionary*):**

| Method | Rollouts | Hits | Strays | 20 Hz F1 | ±60ms F1 | Reward |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Unadapted Base Controller (`action=0`) | 0 | 0/44 | 0 | 0.000 | 0.000 | 0.00 |
| Model-Free Residual RL (ES, HandelBot-style) | 6 | 0/44 | 0 | 0.000 | 0.000 | 0.00 |
| **Tactile-Context TD-MPC2 (Ours), mean of 5 seeds (min–max)** | **6** | **43.2/44** (42–44) | **0** | **0.127** (0.078–0.200) | **0.866** (0.535–0.977) | — |

Results are deterministic per seed but vary strongly *across* seeds (multi-piece pretraining data, model init and adaptation noise all shift with `--seed`), so single-seed differences of this size are not meaningful; earlier versions of this README reported single runs.

*Metric correction:* earlier versions of this table reported `20 Hz F1 = 0.297` (with `42/44` hits, `±60ms F1 = 0.326`). `run_eval_with_f1` appended only post-step observations, so every 20 Hz frame was labeled 50ms early and late strikes were scored as on-time; frame 0 is now the reset observation. The jump in onset F1 since then comes from the nominal controller's new predictive fast-passage trigger (see the conservatory benchmark): this excerpt is a run of left-hand 16th-note octave leaps that the old FSM struck ~45ms late even without any perturbation.

*Frame-hold reward ablation* (seed 0, measured before the planner's single-note slack cap; `--hold-reward` / `--unintended-hold-penalty`, `BimanualPianoResidualEnv`: `+w` per fully-held 50ms frame-equivalent of an intended key inside `[onset, release]`, `0.25×` partial-depth credit, and `−w` per frame-equivalent of any key held outside every intended `[onset − 60ms, release + 60ms]` window). It helped with the old late-striking controller (primary 20 Hz F1 `0.081 → 0.104`) but not with the current one, so it is off by default:

| Reward (hold / unintended-hold penalty) | Primary Hits | Primary 20 Hz F1 | Primary ±60ms F1 | Opposite Drift Hits | Bach F1 | Twinkle F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Strike-only (default, `0 / 0`)** | **44/44** | **0.152** | 0.932 | 38/44 | **0.950** | 0.926 |
| `0.5 / 0.5` | 44/44 | 0.107 | **0.955** | 38/44 | 0.941 | **0.933** |
| `0.5 / 0` | 42/44 | 0.111 | 0.907 | **40/44** | 0.941 | 0.922 |
| `0.25 / 0.25` | 43/44 | 0.051 | 0.667 | 36/44 | 0.933 | 0.915 |

All runs have 0 strays and are deterministic run-to-run. Frame F1 on this excerpt stays low because most notes last ~50ms (about one 20 Hz frame), and weakened fingers under `+65%` stiff keys hold intended keys down for only a fraction of that.

**Unseen Physics Regimes & Unseen Piece Generalization (Exact Same Pretrained Tactile TD-MPC2, 6 Rollouts):**

| Unseen Regime (5 seeds) | Base Hits | Adapted Hits, mean (min–max) | Strays | Base 20 Hz F1 | Adapted 20 Hz F1, mean (min–max) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Opposite Drift (`-7.5mm`) + Extreme Stiff (`+80%`) + `2.0×` Damp (*Revolutionary*) | 4/44 | **37.8/44** (36–42) | **0** | 0.000 | 0.049 (0.028–0.056) |
| **Asymmetric RH `+7.0mm` / LH `-6.5mm` + `1.5×` Damp (*Unseen Bach Minuet*)** | 10/21 | **21/21** (every seed) | **0** | 0.700 | **0.924** (0.840–0.952) |
| **Unseen Piece: Official Twinkle** (`+70%` Stiff, `-50%` Gain, `1.8×` Damp, `+6.5mm`) | 18/32 | **32/32** (every seed) | **0** | 0.597 | **0.914** (0.864–0.930) |


### Quantitative Fingering Evaluation & Neuro-Symbolic DP (`robopianist eval` & `train-fingering`)

- **Core Pedagogy Suite (12 canonical passages):** **110 / 113 (97.35%)** exact note agreement across RH & LH scales, arpeggios, Hanon, Bach Minuet, and polyphonic triads (**100.0%** biomechanical legality, **0.00%** thumb-on-black). Extended 20-passage conservatory suite (`--extended`): **168 / 205 (81.95%)**, **100.0%** legal.
- **Real Published Human-Pianist MusicXML `<fingering>` Held-Out 30% Benchmark (`robopianist train-fingering --mxl-dir data/raw`):**
  Trained on the real published human-pianist `<fingering>` transitions discovered recursively under `data/raw/**/*.mxl` (Chopin *Revolutionary Étude* + Chopin *Ballade No. 1*, strict chronological 70/30 train-prefix / unseen-suffix split, 9,761-parameter Z₂ hand-canonical `NeuralTransitionScorer` blended inside `DPSolver` with hard `BiomechanicalHand` legality). With so few transitions the scorer is regularized against small-sample overfitting: dropout 0.25, AdamW weight decay 3e-2, `tanh` energy clamping (`energy_scale = 1.5`), and early stopping on a per-piece *chronological* validation tail (the last 15% of each training prefix, since random note-level splits leak near-duplicate neighbours), with the untrained pure-biomechanical cost kept as a fallback checkpoint. All hyperparameters were selected on that inner validation split only (never on the held-out suffix):

| Unseen Held-Out 30% Score Suffix | Symbolic Biomechanical DP | Neuro-Symbolic Z₂ DP (Ours) | Delta | Legality |
| --- | ---: | ---: | ---: | ---: |
| Chopin *Revolutionary Étude* Op. 10/12 (LH held-out 30%) | 45/102 (44.1%) | **51/102 (50.0%)** | **+5.9%** | 98.6% |
| Chopin *Revolutionary Étude* Op. 10/12 (RH held-out 30%) | 2/9 (22.2%) | 2/9 (22.2%) | +0.0% | 78.6% |
| Chopin *Ballade No. 1* Op. 23 (RH held-out 30%) | 65/165 (39.4%) | 65/165 (39.4%) | +0.0% | 83.0% |
| Chopin *Ballade No. 1* Op. 23 (LH held-out 30%) | 18/54 (33.3%) | 17/54 (31.5%) | -1.9% | 96.2% |
| **Total Real Human-Pianist Held-Out (4 tracks, 330 notes)** | **130/330 (39.4%)** | **135/330 (40.9%)** | **+1.5%** | — |

  Across 5 training seeds (reported after hyperparameters were frozen) the held-out total is **135.4 / 330** on average (range 130–142), never below the symbolic DP, and *Ballade* LH averages −0.2 notes (worst −2). The previous recipe's `−10.5%` *Ballade* LH regression does not reproduce on the current score ingestion (whose held-out suffixes total 330 notes rather than 334), but that recipe still swung *Ballade* LH by up to −5 notes across seeds. Gains of a few notes on 330 are within seed noise.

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
