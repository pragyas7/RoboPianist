# RoboPianist

[![CI](https://github.com/pragyas7/RoboPianist/actions/workflows/ci.yml/badge.svg)](https://github.com/pragyas7/RoboPianist/actions/workflows/ci.yml)

<p align="center"><a href="docs/media/hero_dual_arm_bach.mp4"><img src="docs/media/hero_dual_arm_bach.webp" width="820" alt="Two 7-DOF robot arms with Shadow Hands playing Bach's Minuet in G in MuJoCo"></a><br>
<sub>The 62-DOF dual-arm robot playing Bach's Minuet in G. Click for the video with sound.</sub></p>

Simulated robot hands that read sheet music and play it. Two Shadow Hands on 6-DOF gantries, or a full 62-DOF robot (two 7-DOF KUKA-class arms carrying two Shadow Hands), play MusicXML and MIDI scores on an 88-key MuJoCo piano under full gravity. The repertoire runs from Bach minuets to Chopin études, Liszt's *La Campanella* and a 3-staff Pletnev transcription, and each performance is rendered as video with audio.

The core is a classical pipeline: score ingestion → kinematics-aware fingering → planning → a 1 kHz per-finger controller with a QP safety shield. On top of it sit three learning tracks: a mirror-equivariant flow-matching transformer that plays unseen pieces with no controller in the loop, a tactile TD-MPC2 world model that adapts to perturbed physics, and a neuro-symbolic fingering scorer.

**Headline results.** Every number below is produced by the commands in this README; see [Reproducing the numbers](#reproducing-the-numbers).

- **16-piece benchmark** (Bach → Liszt, including the two official RoboPianist pieces): **2,188/2,206 (99.2%)** notes hit, 20 Hz frame F1 **0.815** (**0.883** with sustain pedal), ±50 ms onset F1 **0.954**, 2 wrong keys, 0 palm collisions.
- **Full-length concert works** (Ballade No. 1, Winter Wind, La Campanella, Pas de Deux, ~16k notes): **15,760/16,203 (97.3%)** hit, 2 wrong keys.
- **62-DOF dual-arm robot**: **782/786 (99.5%)** on 6 pieces with 0 palm collisions and 0 joint-limit violations, and essentially unchanged with every arm joint capped at the real KUKA iiwa **3.1 rad/s** (783/786).
- **Adaptation to perturbed physics**: with keys 65% stiffer, actuators 45% weaker and a 7 mm lateral drift, the nominal controller hits 4/44 notes. A tactile TD-MPC2 world model recovers **43.6/44** (mean of 5 seeds, 0 wrong keys) after 6 adaptation rollouts, against 10.6/44 for model-free ES with the same budget.
- **Zero-shot neural policy**: one 5.1M-parameter transformer plays **30 pieces it never trained on** at a mean 20 Hz F1 of **0.705** (95% CI 0.667–0.742; the controller scores 0.809 on the same excerpts) with no controller at test time, and transfers to hinged keys and the 62-DOF robot without retraining. It still presses far more wrong keys than the controller.

### Performances

Click a clip for the video with sound. In the falling-notes view, the right hand is gold and the left hand is blue.

| | |
| :---: | :---: |
| [<img src="docs/media/winter_wind.webp" width="400" alt="Gantry Shadow Hands playing Chopin's Winter Wind etude">](docs/media/winter_wind.mp4) | [<img src="docs/media/campanella.webp" width="400" alt="Gantry Shadow Hands playing Liszt's La Campanella">](docs/media/campanella.mp4) |
| Chopin, *Winter Wind* étude (sixteenth-note runs) | Liszt, *La Campanella* (leaps and a hand crossing) |
| [<img src="docs/media/dual_arm_bach.webp" width="400" alt="Dual-arm robot playing Bach with the falling-notes view">](docs/media/dual_arm_bach.mp4) | [<img src="docs/media/flow_twinkle.webp" width="400" alt="Neural flow policy playing an unseen piece">](docs/media/flow_twinkle.mp4) |
| Dual-arm robot with the falling-notes view | Neural policy on a piece it never saw, no controller in the loop |

A project page with every clip and the full programme lives in [`docs/index.html`](docs/index.html), and is built by `python scripts/build_project_page.py`. A paper-style write-up (contributions, method, ablations and what is still missing for a top-tier submission) is in [`docs/technical_report.md`](docs/technical_report.md).

## How it works

1. **Ingestion** (`src/ingest/parse_musicxml.py`): MusicXML and Standard MIDI. It handles tempo maps with *rit./accel.*, dynamics and hairpins (applied to every staff of the instrument), articulations, ornaments, grace notes, ties, arpeggios, explicit sustain pedal (MusicXML `<pedal>` or MIDI CC64), and 3-staff hand redistribution. Performed MIDI is read unquantized, with each human-spread chord gathered onto one onset.
2. **Fingering** (`src/fingering/`): a Viterbi DP over Shadow Hand kinematics with polyphonic voice-leading, two-staff chord sharing between hands, and rolling of unreachable chords. There is also an optional learned transition scorer (9.8k parameters) blended into the DP.
3. **Planning and control** (`src/control/`):
   - `gantry_planner.py`: lookahead hand placement and pedal schedule.
   - `ik.py`: damped least-squares finger IK.
   - `finger_fsm.py`: a 1 kHz per-finger strike/hold/release state machine with predictive fast-passage triggering and online timing and velocity calibration.
   - `safety_shield.py` / `servo.py`: an OSQP control-barrier shield that keeps the palms apart.
   - `player.py`: the orchestrator.
   - `dual_arm_ik.py`: maps the same plan onto two 7-DOF arms with whole-body SE(3) IK (wrist/elbow clearance, joint position and velocity limits).
4. **Physics** (`assets/`): prismatic or back-pivoted hinged keys with counterweighted springs, a spring-loaded sustain pedal, and 10 fingertip touch sensors.
5. **Output** (`src/audio/`, `scripts/render_video.py`): FluidSynth with any `.sf2` (built-in synth fallback), and an offscreen H.264 video with a falling-notes HUD.
6. **Learning** (`src/rl/`): a Gymnasium residual-RL environment (134-D tactile and proprioceptive observations, domain randomization), the flow-matching transformer, and the TD-MPC2 world model.

## Installation

```bash
git clone https://github.com/pragyas7/RoboPianist.git && cd RoboPianist
# Shadow Hand meshes (4.6 MB sparse checkout of google-deepmind/mujoco_menagerie):
git clone --depth 1 --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git third_party/mujoco_menagerie
git -C third_party/mujoco_menagerie sparse-checkout set shadow_hand

python3 -m venv .venv && source .venv/bin/activate
pip install -e ".[torch,dev]"     # editable install; add .[demo] for the optional Gradio UI
robopianist --help
```

Python 3.9–3.12. Results are recorded with MuJoCo 3.3.x, whose contact dynamics the pin `mujoco<3.4` matches. Commands assume the repository root as the working directory for outputs, but score and scene paths resolve from anywhere. Trained checkpoints (`outputs/*.pt`) and the SoundFont are not in git: `robopianist download-assets --check` lists them, and `--release-url` fetches them. Checkpoints are loaded with `torch.load(weights_only=True)`.

## Quick start

```bash
# Score -> fingered plan -> headless check (+ score/played WAVs) -> video
robopianist plan data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl --out data/processed/bach_plan.json --roll-chords
robopianist confirm data/processed/bach_plan.json --hands both
robopianist render data/processed/bach_plan.json --hands both --out outputs/bach.mp4
robopianist render data/processed/bach_plan.json --hands both --dual-arm --out outputs/bach_dual_arm.mp4

# Interactive viewer (macOS needs mjpython) and a local web studio (drop in any .mxl/.mid)
mjpython -m src.cli play data/processed/bach_plan.json --hands both --dual-arm --realtime
robopianist demo --port 7860
```

## Results

**Metrics.** *20 Hz frame F1* is the official RoboPianist metric (Zakka et al., CoRL 2023): it compares pressed keys with the score on a 50 ms grid. "With pedal" also counts strings held by the simulated sustain pedal. *±50 ms onset F1* is a `mir_eval`-style one-to-one note-onset match. A key counts as pressed at 9 mm of its 12 mm travel. *Strays* are key presses the score does not ask for. All runs use full gravity and are deterministic.

### Reproducing the numbers

```bash
robopianist bench --suite conservatory --json-out outputs/conservatory_bench.json   # 16-piece table (~2.5 min)
robopianist bench --suite legacy --json-out outputs/legacy_bench.json
robopianist bench-full                                                              # full-length works (~16 min)
robopianist dual-arm && robopianist dual-arm --hardware-realistic                   # 62-DOF, 28 and 3.1 rad/s
robopianist dual-arm --tier3 && robopianist dual-arm --hinged
robopianist bench-dynamics
robopianist train-fingering --mxl-dir data/raw --seed 0                             # also --seed 1..4
robopianist train-flow --eval-only --checkpoint outputs/flow_mirror_v2.pt --dataset outputs/mirror_v2_dataset.npz [--hinged | --dual-arm]
for s in 0 1 2 3 4; do robopianist bench-wm --backend torch --multi-piece --unseen-suite --seed $s \
  --out outputs/tdmpc2_world_model_seed$s.pt --json-out outputs/tactile_tdmpc2_bench_seed$s.json; done
python scripts/run_ablations.py --all --workers 8                                   # component ablations (~4 min)
python scripts/eval_flow_heldout.py --count 30 --workers 8                           # neural policy on 30 unseen works (~5 min)
robopianist report                                                                   # renders every table below from outputs/*.json
```

### Full-piece confirmation (`robopianist confirm`)

| Plan | Hands | Result | Median latency | Extra key-downs |
| --- | --- | --- | ---: | --- |
| Bach Minuet in G | both | PASS 204/204 | 2 ms | none |
| Tchaikovsky Swan Lake theme | both | PASS 326/326 | 2 ms | none |
| Satie Gymnopédie No. 1 | right | PASS 172/172 | 3 ms | none |
| Burgmüller Arabesque | both | 353/353 hit, **FAIL** | −8 ms | C4 at 35.04 s |

The Burgmüller failure is a left-hand chord change at *f* (A3-C4-E4 → A3-D4-F4): the released finger brushes C4 at full strike force. It appeared once the left hand started following the score's dynamics (it previously played everything at a flat `mp`).

### 16-piece benchmark (`robopianist bench`, excerpts of ~20 s)

| Tier | Piece | Matched | Hit % | 20 Hz F1 (finger) | 20 Hz F1 (with pedal) | ±50 ms onset F1 | Strays | Median latency |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Tier 1 | Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | **100.0%** | 0.906 | 0.908 | 1.000 | 0 | -8 ms |
| Tier 1 | Bach Minuet in G (BWV Anh. 114) | 87/87 | **100.0%** | 0.968 | 0.968 | 1.000 | 0 | -7 ms |
| Tier 1 | Mozart Sonata in C (K. 545, mvt 1) | 145/145 | **100.0%** | 0.892 | 0.892 | 0.993 | 0 | -1 ms |
| Tier 1 | Beethoven Fur Elise (WoO 59) | 172/176 | 97.7% | 0.808 | 0.890 | 0.914 | 0 | 6 ms |
| Tier 2 | RoboPianist Official: Twinkle (Rousseau) | 32/32 | **100.0%** | 0.920 | 0.973 | 1.000 | 0 | -8 ms |
| Tier 2 | RoboPianist Official: Nocturne Op.9/2 | 68/68 | **100.0%** | 0.856 | 0.948 | 0.884 | 0 | 10 ms |
| Tier 2 | Beethoven Moonlight Sonata (mvt 1) | 183/184 | 99.5% | 0.765 | 0.782 | 0.943 | 0 | 14 ms |
| Tier 2 | Mozart Rondo alla Turca (K. 331) | 179/179 | **100.0%** | 0.847 | 0.847 | 0.989 | 0 | 0 ms |
| Tier 2 | Debussy Clair de Lune | 115/118 | 97.5% | 0.841 | 0.824 | 0.910 | 1 | 10 ms |
| Tier 2 | Scott Joplin Maple Leaf Rag (stride) | 189/189 | **100.0%** | 0.854 | 0.874 | 1.000 | 0 | 1 ms |
| Tier 3 | Liszt Liebestraum No. 3 | 104/104 | **100.0%** | 0.819 | 0.870 | 0.990 | 0 | 5 ms |
| Tier 3 | Chopin Ballade No. 1 in G minor | 127/128 | 99.2% | 0.810 | 0.823 | 0.957 | 0 | 1 ms |
| Tier 3 | Chopin Revolutionary Etude Op. 10/12 | 221/226 | 97.8% | 0.591 | 0.737 | 0.944 | 0 | 5 ms |
| Tier 3 | Chopin Winter Wind Op. 25/11 (storm) | 90/90 | **100.0%** | 0.880 | 0.941 | 0.984 | 1 | 3 ms |
| Tier 3 | Liszt La Campanella (Paganini No. 3) | 124/124 | **100.0%** | 0.726 | 0.931 | 0.960 | 0 | 2 ms |
| Tier 3 | Tchaikovsky/Pletnev Pas de Deux (3-st) | 191/195 | 97.9% | 0.554 | 0.915 | 0.798 | 0 | 13 ms |

**Total (16 pieces):** 2,188/2,206 notes (99.18%, 10/16 pieces at 100%), mean 20 Hz F1 0.815 finger-only / 0.883 with pedal, mean ±50 ms onset F1 0.954, 0 omitted, 2 strays, 0 palm collisions.

Legacy 11-piece suite (`--suite legacy`): 1,452/1,464 (99.18%), 20 Hz F1 0.825, ±50 ms onset F1 0.959, 0 omitted, 5 strays.

Two pieces dominate the remaining gap. Pas de Deux's 3-staff texture caps finger-only frame F1 (the pedal masks it: 0.915). In the Revolutionary Étude, most notes last about one 20 Hz frame, so any timing jitter costs frame F1 even when onsets are right (onset F1 0.944).

### Full-length concert works (`robopianist bench-full`)

| Piece (full length) | Matched | Hit % | 20 Hz F1 (finger) | 20 Hz F1 (with pedal) | ±50 ms onset F1 | Strays | Median latency |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Chopin Ballade No. 1 in G minor | 4,949/5,020 | 98.6% | 0.810 | 0.864 | 0.940 | 0 | 4 ms |
| Chopin Winter Wind Op. 25/11 (storm) | 3,136/3,174 | 98.8% | 0.741 | 0.897 | 0.933 | 0 | 4 ms |
| Liszt La Campanella (Paganini No. 3) | 4,003/4,155 | 96.3% | 0.643 | 0.904 | 0.887 | 0 | 6 ms |
| Tchaikovsky/Pletnev Pas de Deux (3-st) | 3,672/3,854 | 95.3% | 0.666 | 0.896 | 0.878 | 2 | 9 ms |

**Total:** 15,760/16,203 notes (97.27%), mean 20 Hz F1 0.715 finger-only / 0.890 with pedal, ±50 ms onset F1 0.909, 0 omitted, 2 strays, 0 palm-contact steps.

About half of the remaining misses (La Campanella, Pas de Deux) are fast repeated notes re-struck every 64–96 ms. The largest single pattern is La Campanella's 5th→4th finger substitution on a repeated D♯ about 74 ms apart. The 5th finger must flip from its white-key to its black-key posture after releasing, which takes over 80 ms. Faster or shallower flips (`FLIP_SPEED_SCALE`, `FLIP_CURL_J0`) did not help. About 30 of the misses are notes the Pas de Deux planner drops from 3-staff chords it cannot reach.

### 62-DOF dual-arm robot (`robopianist dual-arm`)

`assets/scene_dual_arm.xml`: two 7-DOF arms and two 24-DOF Shadow Hands (62 robot DOFs, 55 actuators including the pedal), with 88 keys and a pedal for 151 DOFs in total. It runs whole-body SE(3) OSQP IK with joint position and velocity limits plus wrist and elbow clearance, gravity compensation, and live palm and finger-collision monitoring. With `--hardware-realistic`, every arm joint is capped at the KUKA iiwa's 3.1 rad/s. The arms then track a velocity-bounded reference, and a lookahead arc lifts the wrists during long leaps so speed-limited arms clear the keys.

| 62-DOF dual-arm (28 rad/s joints) | Matched | 20 Hz F1 | ±50 ms onset F1 | Strays | Wrist RMS R/L | Min wrist / elbow sep | Palm col. / limit viol. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboPianist Official: Twinkle (Rousseau) | 32/32 | 0.923 | 0.969 | 0 | 4.4 / 3.4 mm | 166 / 189 mm | 0 / 0 |
| RoboPianist Official: Nocturne Op.9/2 | 68/68 | 0.859 | 0.806 | 0 | 9.9 / 18.6 mm | 90 / 162 mm | 0 / 0 |
| Bach Minuet in G (BWV Anh. 114) (full) | 204/204 | 0.953 | 0.993 | 1 | 4.1 / 3.1 mm | 127 / 194 mm | 0 / 0 |
| Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | 0.889 | 0.963 | 1 | 5.5 / 2.0 mm | 146 / 198 mm | 0 / 0 |
| Mozart Sonata in C (K. 545, mvt 1) | 145/145 | 0.878 | 0.993 | 0 | 7.7 / 4.4 mm | 122 / 222 mm | 0 / 0 |
| Beethoven Fur Elise (WoO 59) | 172/176 | 0.772 | 0.865 | 0 | 6.7 / 12.7 mm | 59 / 221 mm | 0 / 0 |

**Total:** 782/786 notes (99.49%), mean 20 Hz F1 0.879 (with pedal 0.919), ±50 ms onset F1 0.931, 2 strays, 0 palm collisions, 0 joint-limit violations.

| 62-DOF dual-arm (KUKA iiwa 3.1 rad/s) | Matched | 20 Hz F1 | ±50 ms onset F1 | Strays | Wrist RMS R/L | Min wrist / elbow sep | Palm col. / limit viol. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| RoboPianist Official: Twinkle (Rousseau) | 32/32 | 0.927 | 1.000 | 0 | 5.3 / 3.9 mm | 174 / 232 mm | 0 / 0 |
| RoboPianist Official: Nocturne Op.9/2 | 68/68 | 0.845 | 0.714 | 1 | 14.3 / 28.6 mm | 87 / 206 mm | 0 / 0 |
| Bach Minuet in G (BWV Anh. 114) (full) | 204/204 | 0.952 | 0.985 | 0 | 4.2 / 3.1 mm | 120 / 194 mm | 0 / 0 |
| Bach WTC I Prelude No. 1 (BWV 846) | 161/161 | 0.900 | 0.994 | 0 | 5.7 / 2.0 mm | 143 / 198 mm | 0 / 0 |
| Mozart Sonata in C (K. 545, mvt 1) | 145/145 | 0.877 | 0.925 | 0 | 9.1 / 4.9 mm | 120 / 248 mm | 0 / 0 |
| Beethoven Fur Elise (WoO 59) | 173/176 | 0.784 | 0.906 | 1 | 7.5 / 17.4 mm | 57 / 240 mm | 0 / 0 |

**Total:** 783/786 notes (99.62%), mean 20 Hz F1 0.881 (with pedal 0.921), ±50 ms onset F1 0.921, 2 strays, 0 palm collisions, 0 joint-limit violations.

- 10 pieces incl. 4 Tier 3 (prismatic keys): **Total:** 1416/1435 notes (98.68%), mean 20 Hz F1 0.783 (with pedal 0.885), ±50 ms onset F1 0.895, 5 strays, 0 palm collisions, 0 joint-limit violations.
- 6 pieces on hinged keys: **Total:** 782/786 notes (99.49%), mean 20 Hz F1 0.894 (with pedal 0.928), ±50 ms onset F1 0.941, 2 strays, 0 palm collisions, 0 joint-limit violations.

### What each component contributes (`scripts/run_ablations.py`)

Each row disables one component and reruns the 16-piece suite:

| Configuration (16-piece suite) | Notes hit | Omitted | 20 Hz F1 | ±50 ms onset F1 | Strays | Palm-contact steps |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Full system | 2,188/2,206 | 0 | 0.815 | 0.954 | 2 | 0 |
| No predictive fast-passage trigger | 2,189/2,206 | 0 | 0.814 | 0.950 | 3 | 0 |
| No online strike-lead adaptation | 2,189/2,206 | 0 | 0.812 | 0.953 | 3 | 0 |
| No QP palm-separation shield | 2,190/2,206 | 0 | 0.815 | 0.955 | 2 | 178 |
| No crossing hover | 2,184/2,206 | 0 | 0.815 | 0.952 | 2 | 2 |
| Neither shield nor hover | 2,189/2,206 | 0 | 0.814 | 0.953 | 5 | 1,255 |
| No two-staff chord sharing | 2,188/2,206 | 0 | 0.790 | 0.938 | 2 | 0 |
| No chord rolling | 2,167/2,183 | 23 | 0.841 | 0.963 | 2 | 0 |

Online velocity calibration (`bench-dynamics`): repertoire physical r 0.441 with, 0.407 without; staircase r 0.993 with, 0.984 without.

What the ablations show:
- **Hand safety does the most work.** Without the QP shield and the crossing hover, the palms touch during 1,255 simulation steps; each mechanism alone leaves some contact (178 and 2 steps).
- **Two-staff chord sharing** is worth 0.025 frame F1 and 0.016 onset F1.
- **The predictive trigger matters where it is meant to.** In fast passages it raises onset F1 on the Revolutionary Étude from 0.902 to 0.944 and on La Campanella from 0.944 to 0.960, and changes little elsewhere.
- **Online strike-lead adaptation** has a small effect on this suite.
- **Chord rolling is a trade-off.** It keeps 23 notes that no hand can span at once (on Nocturne, Revolutionary, La Campanella and Pas de Deux) by arpeggiating them, at the price of strict timing metrics: frame F1 is 0.841 without it, but those notes are then simply not played.

### Dynamics (`robopianist bench-dynamics`)

Strike velocity comes from measured peak key velocity (*physical*), or from a 45/55 blend of physical and score velocity (*blended*, the value sent to the synthesizer). An online calibration (`AdaptiveVelocityController`) nudges each finger's strike stiffness toward the score's dynamics.

Staircase (7 levels, white and black key): 14/14 matched, physical r = 0.993 (MAE 3.3), blended r = 0.998 (MAE 1.4), range 101/94.

| Piece | Matched | Score velocity range | Physical r (MAE) | Blended r (MAE) | Pedal IoU |
| --- | ---: | ---: | ---: | ---: | ---: |
| RoboPianist Official: Nocturne Op.9/2 | 68/68 | 52 | 0.628 (8.4) | 0.885 (3.7) | 0.972 |
| Beethoven Moonlight Sonata (mvt 1) | 183/184 | 0 | n/a (6.3) | n/a (2.8) | 0.930 |
| Debussy Clair de Lune | 115/118 | 18 | 0.190 (7.9) | 0.566 (3.5) | 0.983 |
| Chopin Ballade No. 1 in G minor | 127/128 | 76 | 0.642 (15.3) | 0.901 (6.8) | 0.984 |
| Chopin Winter Wind Op. 25/11 (storm) | 90/90 | 94 | 0.305 (22.3) | 0.663 (9.9) | 0.973 |

**Mean:** physical r 0.441, blended r 0.754 (over the 4 pieces whose score velocity varies), pedal IoU 0.968.

Physical tracking is good on a controlled staircase but weak on fast passages. Winter Wind's run asks for a single velocity, so its error is strike-to-strike variance (fingertip start height and travel time differ from note to note), not a per-finger bias that calibration can remove. Moonlight's excerpt has one dynamic throughout, so its correlation is undefined.

### Zero-lookahead teleoperation (`robopianist teleop`)

Notes are streamed event by event with no future knowledge, with online fingering assignment and a span-release guard:
- `--midi-file` Bach Minuet (12 s): **50/52** notes, 44.5 ms mean latency.
- Twinkle (12 s): **30/34**, 47.8 ms.

Live input works with `--midi-port` (requires `mido`) or `--keyboard`.

### Zero-shot neural policy: Z₂ mirror-equivariant flow-matching transformer (`robopianist train-flow`)

A single 5.11M-parameter DiT-style transformer (4 layers, d=256, AdaLN-Zero) drives both hands. The right and left Shadow Hands are exact mirror images, so the policy sees each hand in a canonical frame and runs both in one batched ODE solve. It predicts 8-step action chunks at 40 Hz from a 120-D score observation (fingering-aligned, leap-aware), tactile input and key depth.

It was trained by imitation on 316,648 frames from the classical controller over 62 pieces (the 22 built-ins plus 40 from `music21.corpus`), followed by 2 rounds of online DAgger. Pieces were split as follows:
- **Test:** 3 pieces, never used in training, checkpoint selection or DAgger. The checkpoint records them and `--eval-only` prints them.
- **Validation:** 4 pieces, used only for checkpoint selection.

At test time no controller is in the loop: the policy's joint targets drive the robot directly.

| Split | Piece | Gantry, prismatic keys | Gantry, hinged keys | 62-DOF dual-arm | Dual-arm ±50 ms onset F1 |
| --- | --- | ---: | ---: | ---: | ---: |
| Training pieces | Bach Minuet in G | 0.940 | 0.947 | 0.942 | 0.772 |
| Training pieces | Bach WTC I Prelude No. 1 | 0.787 | 0.794 | 0.791 | 0.616 |
| **Held out** | RoboPianist Official: Twinkle | 0.888 | 0.888 | 0.891 | 0.630 |
| **Held out** | RoboPianist Official: Nocturne Op. 9/2 | 0.705 | 0.665 | 0.732 | 0.576 |
| **Held out** | Chopin Nocturne in C♯ minor | 0.744 | 0.724 | 0.759 | 0.535 |
| **Mean held out** | 20 Hz F1 (±50 ms onset F1) | **0.779** (0.512) | **0.759** (0.530) | **0.794** (0.580) | 0.580 |

**Broader held-out test (`python scripts/eval_flow_heldout.py`).** Three test pieces is a small sample, so the same checkpoint was also run on 30 further `music21.corpus` works: quartet and sonata movements by Mozart, Beethoven, Haydn and Schumann, plus 5 Bach chorales. Each was checked against the training data by work, not just by file path: the same movement in another file format, and corpus copies of built-in scores, are excluded. The classical controller was run on the same 20 s excerpts:

30 music21-corpus pieces absent from the training data, 20 s excerpts, mean with bootstrap 95% CI:

| Player | Notes hit | 20 Hz F1 | ±50 ms onset F1 | Strays |
| --- | ---: | ---: | ---: | ---: |
| Classical controller | 5,346/5,466 | 0.809 (0.780–0.838) | 0.931 (0.908–0.952) | 27 |
| Flow policy (zero-shot) | 3,736/5,466 | 0.705 (0.667–0.742) | 0.588 (0.545–0.632) | 3,688 |

On these 30 works the network is clearly weaker than on the original 3 test pieces (0.705 vs 0.779). It hits about two thirds of the notes and presses roughly 120 wrong keys per excerpt, so its frame F1 benefits from holding the notes it does find. The gap to the controller (0.809) is the honest measure of where imitation currently stands.

Run from the raw score (the policy chooses the starting pose), the network hits most notes but also presses many wrong keys: 31–90 strays per piece, against 0–1 for the classical controller. Its onsets are looser (±50 ms F1 0.5–0.6). For context, the flow-matching OmniPianist ([Chen et al., 2025](https://arxiv.org/abs/2511.02504)) reports a 0.55 mean F1 zero-shot on 100 novel songs. That setting is far broader (no planner-provided fingering, many more pieces), so the numbers are not directly comparable.

**Fingering-free variant (v3, `--fingering-free`).** This is the same architecture trained on a 128-D observation rebuilt from raw pitches only, with the DP fingering solver hard-disabled at evaluation. It is clearly worse, so the planner's fingering carries information that the policy does not recover from pitch lookahead alone:

| Piece | v2 (with DP fingering): F1 / onset F1 / strays | v3 (fingering-free): F1 / onset F1 / strays |
| --- | ---: | ---: |
| Bach Minuet in G (training) | 0.940 / 0.730 / 47 | 0.847 / 0.539 / 127 |
| Bach WTC I Prelude No. 1 (training) | 0.787 / 0.593 / 81 | 0.712 / 0.473 / 252 |
| Official Twinkle | 0.888 / 0.604 / 35 | 0.708 / 0.646 / 33 |
| Official Nocturne Op. 9/2 | 0.705 / 0.436 / 90 | 0.564 / 0.258 / 256 |
| Chopin Nocturne in C♯ minor | 0.744 / 0.495 / 86 | 0.500 / 0.171 / 402 |
| **Mean of the 3 held-out pieces** | **0.779 / 0.512** | 0.590 / 0.358 (hinged keys: 0.571 / 0.337) |

The v3 checkpoint predates the validation-split protocol and does not record its held-out pieces, so its evaluation prints a warning. It was trained with the same default test split, but that cannot be verified from the file.

### Adapting to perturbed physics: tactile-context TD-MPC2 (`robopianist bench-wm`)

A 1.18M-parameter TD-MPC2 world model is pretrained on 90 domain-randomized episodes across 5 pieces. Its components:
- An online system-ID context encoder over tactile and tracking-error history.
- Two-hot distributional reward and Q heads.
- A 5-head Q ensemble.
- A tactile prediction head.

At test time it adapts in 6 rollouts and plans residual actions with trust-region MPPI on top of the nominal controller. Training samples context causally: from other episodes of the same physics, or earlier steps of the same episode, never the transitions being predicted. That matches test time, where context comes from earlier rollouts.

Primary regime (Revolutionary excerpt, +65% key stiffness, −45% actuator gain, +7 mm drift), 5 seeds, mean (min–max):

| Method | Hits / 44 | Strays | 20 Hz F1 | ±60 ms onset F1 |
| --- | ---: | ---: | ---: | ---: |
| Nominal controller (action = 0) | 4 | 0 | 0.000 | 0.000 |
| Model-free residual ES, same rollout budget | 10.6 (5–18) | 0 | 0.013 (0.000–0.032) | 0.057 (0.000–0.187) |
| Tactile-context TD-MPC2, 6 adaptation rollouts | 43.6 (42–44) | 0 | 0.140 (0.055–0.187) | 0.935 (0.767–0.977) |

| Held-out condition | Nominal hits | Adapted hits | Adapted strays | Nominal 20 Hz F1 | Adapted 20 Hz F1 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unseen Opposite Drift + Extreme Stiff/Damp (Revolutionary) | 8 / 44 | 34.2 (32–35) / 44 | 0 | 0.000 | 0.056 (0.054–0.057) |
| Unseen Asymmetric RH +7.0mm / LH -6.5mm (Unseen Bach Minuet) | 10 / 21 | 19.8 (15–21) / 21 | 0 | 0.706 | 0.848 (0.479–0.952) |
| Unseen Piece: Official Twinkle (+70% Stiff, -50% Gain, +6.5mm) | 18 / 32 | 32 / 32 | 0 | 0.620 | 0.899 (0.846–0.918) |

The perturbations are severe. The model-free ES baseline gets the same rollout budget and keeps its best rollout. The "held-out" physics conditions are parameter combinations inside the pretraining randomization ranges, not outside them. Only the pieces (Bach Minuet, Twinkle) are unseen. The primary excerpt's notes last about one 20 Hz frame, and with weakened fingers intended keys are held for only part of it, so frame F1 stays low there even when every onset lands.

### Fingering (`robopianist eval`, `robopianist train-fingering`)

- **Pedagogy suite:** the symbolic DP matches **110/113 (97.4%)** textbook fingerings on the 12-passage core suite (scales, arpeggios, Hanon, Bach) and 168/205 (82.0%) on the 20-passage extended suite. It never puts the thumb on a black key. The DP's cost weights were developed against the core suite, so treat it as a development-set score. The 8 extended-only passages, at 58/92 (63%), are the fairer estimate, and `robopianist tune-dp` now tunes on those and reports the core suite as held out.
- **Published human fingerings:** the learned transition scorer is trained on the human `<fingering>` marks in Chopin's Revolutionary Étude and Ballade No. 1. Each piece is split chronologically, training on the first 70% and testing on the last 30%. Hyperparameters were chosen on an inner validation tail of the training part only.

| Held-out 30% suffix (human fingerings) | Notes | Symbolic DP | Neuro-symbolic DP (seed 0) | Events fully fingered |
| --- | ---: | ---: | ---: | ---: |
| chopin-etude-op10-no12-in-c-minor-revolutionary (RH held-out 30%) | 9 | 2 | 2 | 78.6% |
| chopin-etude-op10-no12-in-c-minor-revolutionary (LH held-out 30%) | 102 | 45 | 48 | 98.6% |
| chopin_ballade1_op23 (RH held-out 30%) | 115 | 53 | 65 | 91.0% |
| chopin_ballade1_op23 (LH held-out 30%) | 42 | 24 | 23 | 92.8% |
| **Total** | 268 | 124 (46.3%) | 138 (51.5%) | |

Across 5 training seeds: held-out 134.2/268 on average (range 130–138; symbolic DP 124); pattern-family-disjoint 5-fold CV on the 20 built-in passages 161.2/205 (range 157–165; symbolic DP 168).

The scorer helps on the held-out human fingerings, but only by a few percentage points, and in every seed it slightly hurts Ballade LH. On the built-in passages, with cross-validation folds that keep transposed or mirrored copies of a pattern together, it is *worse* than the symbolic DP in every seed: with so little data it does not generalize across patterns. The Nakamura PIG v1.2 dataset (150 pieces, free academic registration) is supported via `--pig-dir` for `eval`, `train-fingering` and `tune-dp`.

### Residual RL baseline (`robopianist train-rl`)

A pure-NumPy antithetic ES (or `--backend sb3` PPO) trains a residual policy on the Revolutionary Étude's octave passage. The nominal controller now hits all 44 notes there unaided, so the residual has nothing left to fix (best 44/44, 0 strays). Earlier versions of this README reported a 37 → 43 gain against an older, weaker controller. The environment's main use now is the TD-MPC2 benchmark above.

## Repository layout

```
src/ingest/      MusicXML/MIDI parsing         src/control/   planner, IK, finger FSM, shield, players, teleop
src/fingering/   DP solver, learned scorer     src/rl/        Gym env, flow policy, TD-MPC2
src/eval/        F1 / dynamics / PIG metrics   src/audio/     synthesis       src/planning/  Layer C contact plans
scripts/         benchmarks, training, rendering, demo, report_tables.py
assets/          MuJoCo scenes (gantry / dual-arm x prismatic / hinged)
data/raw/        22 scores (MusicXML + the 2 official RoboPianist MIDIs)
tests/           pytest suite
```

## Tests & CI

```bash
python -m pytest -q tests      # ~35 s
ruff check src scripts tests
```

GitHub Actions runs the lint and the full suite on Python 3.9–3.12 with headless OSMesa MuJoCo on pushes and pull requests to `main`.

## License

MIT. Shadow Hand meshes come from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache 2.0).
