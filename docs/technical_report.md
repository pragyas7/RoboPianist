# RoboPianist: reading and performing piano scores with simulated dexterous hands

*Technical report (draft). Every number here comes from the result JSONs rendered by
`robopianist report`; the README lists the commands that produce them.*

## Abstract

We present a system that takes a piano score (MusicXML or MIDI) and performs it with simulated
robot hands in MuJoCo under full gravity, pressing physical keys. It runs on two embodiments:
- two Shadow Hands on 6-DOF gantries;
- a 62-DOF robot with two 7-DOF arms carrying Shadow Hands.

The core is a model-based pipeline:
1. score ingestion;
2. kinematics-aware fingering by dynamic programming;
3. lookahead hand planning;
4. a 1 kHz per-finger strike controller;
5. a quadratic-program safety shield that keeps the palms apart.

On a 16-piece benchmark spanning Bach to Liszt, it hits 99.2% of notes (2,188/2,206) with 2
wrong keys. Mean 20 Hz frame F1 is 0.815 and onset F1 is 0.954. On four complete concert works
(16,203 notes) it hits 97.3%, and on the 62-DOF robot 99.5%, unchanged when every arm joint is
capped at a real KUKA iiwa's 3.1 rad/s.

On top of the pipeline we study three learned components:
- A mirror-equivariant flow-matching transformer imitates the controller. It plays 30 works
  absent from its training data at a mean frame F1 of 0.705 (95% CI 0.667–0.742; controller
  0.809) with no controller in the loop, and transfers without retraining to hinged keys and the
  dual-arm robot.
- A tactile TD-MPC2 world model adapts to severely perturbed physics in six rollouts: from 4/44
  to 43.6/44 notes, against 10.6/44 for model-free search with the same budget.
- A learned fingering transition scorer improves agreement with held-out human fingerings
  modestly, and fails to generalize across pattern families.

## 1. Contributions

1. **A complete score-to-performance pipeline for dexterous hands**, evaluated on real repertoire
   at full length rather than short clips, on two embodiments and two key mechanisms (prismatic
   and hinged).
2. **Fast-passage control.** A predictive strike trigger commits each finger while the hand is
   still converging, gating its descent on a time-to-alignment estimate. Ablation: it raises
   onset F1 on the Revolutionary Étude from 0.902 to 0.944.
3. **Bimanual safety as a velocity-level control barrier.** An OSQP shield plus a crossing-hover
   rule eliminates palm contact. Without them, the hands touch during 1,255 simulation steps on
   the 16-piece suite.
4. **Whole-body transfer to arms.** The same plan drives two 7-DOF arms through SE(3) QP IK with
   wrist and elbow clearance. Hit rate is unchanged under hardware velocity limits, thanks to a
   velocity-bounded reference and a lookahead lift arc.
5. **Learning on top of the controller**, with protocols designed to avoid leakage:
   - held-out test pieces recorded in the checkpoint, and a separate validation split;
   - causal world-model context;
   - 5-seed reporting;
   - pattern-family-disjoint cross-validation.

## 2. Related work

- **Benchmark.** RoboPianist (Zakka et al., CoRL 2023) introduced the simulated bimanual Shadow
  Hand piano benchmark and the 20 Hz frame F1 we report. It learns each piece with RL from human
  fingering annotations.
- **Large-scale imitation.** RP1M (Zhao et al., CoRL 2024) and OmniPianist (Chen et al., 2025,
  arXiv:2511.02504) scale up imitation data and fingering without annotations. OmniPianist
  reports 0.55 mean F1 zero-shot on 100 novel songs.
- **Our flow policy** follows flow matching (Lipman et al., ICLR 2023) with a DiT-style backbone
  (Peebles & Xie, ICCV 2023).
- **Adaptation** builds on TD-MPC2 (Hansen et al., ICLR 2024).
- **Fingering evaluation** follows PIG (Nakamura et al., 2020).
- **Tools:** the QP shield and IK use OSQP (Stellato et al., 2020); simulation uses MuJoCo
  (Todorov et al., 2012) with Shadow Hand models from MuJoCo Menagerie.

**Positioning.** Our classical results are *not* directly comparable with the RL and imitation
agents above:
- We evaluate in our own MuJoCo scene, with our own scores and our planner's notion of which
  notes to play (rolled chords, dropped unreachable tones). The official RoboPianist environment
  differs in hand model, piano model and reward.
- Our zero-shot policy uses fingering from our DP solver, which OmniPianist does not need.

## 3. System

| Stage | Module | Key idea |
| --- | --- | --- |
| Ingestion | `src/ingest/parse_musicxml.py` | Tempo maps with rubato; dynamics merged across an instrument's staves; unquantized MIDI with human chord spread gathered (35 ms) |
| Fingering | `src/fingering/dp_solver.py` | Viterbi DP over Shadow Hand reach with held-note voice leading; two-staff chord sharing; rolling of unspannable chords |
| Planning | `src/control/gantry_planner.py` | Lookahead hand placement; pedal schedule from score marks |
| Control | `src/control/finger_fsm.py` | Per-finger strike/hold/release at 1 kHz; predictive fast-passage trigger; online strike-lead and velocity calibration |
| Safety | `src/control/safety_shield.py`, `servo.py` | Soft control barrier `v_rh − v_lh ≥ γ(d_min − Δx)` in OSQP, plus stacked-hands and crossing-hover rules |
| Dual-arm | `src/control/dual_arm_ik.py` | 12-D SE(3) whole-body QP IK with joint, velocity and clearance limits; velocity-bounded reference at 3.1 rad/s |

## 4. Results

*16-piece suite* (excerpts of 9–26 s):
- 99.2% of notes hit, 10/16 pieces at 100%;
- frame F1 0.815 (0.883 counting the simulated sustain pedal);
- onset F1 0.954;
- 2 wrong keys, 0 palm contacts.

The weakest pieces are where frame F1 is structurally hard: Pas de Deux's 3-staff texture (0.55)
and the Revolutionary Étude's one-frame notes (0.59).

*Full-length works* (Ballade No. 1, Winter Wind, La Campanella, Pas de Deux; 16,203 notes):
- 97.3% hit, 2 wrong keys;
- frame F1 0.715 (0.890 with pedal);
- onset F1 0.909.

Most misses are fast repeated notes (re-strikes every 64–96 ms), and finger substitutions on
repeated black keys whose posture flip takes over 80 ms.

*62-DOF dual-arm robot* (6 pieces):
- 99.5% hit, 0 palm collisions, 0 joint-limit violations;
- 99.6% with arm joints capped at 3.1 rad/s;
- 98.7% on a 10-piece set including Tier 3;
- 99.5% on hinged keys.

*Dynamics.* On a ppp–fff staircase, measured strike velocity tracks the score (r = 0.993). On
repertoire it is much weaker (mean r = 0.44): fast passages show strike-to-strike variance that
per-finger calibration cannot remove.

*Neural policy.* On 30 music21-corpus works absent from training (checked by work, not file):
- mean frame F1 0.705 (95% CI 0.667–0.742) against 0.809 for the controller on the same excerpts;
- onset F1 0.588, against 0.931 for the controller;
- 68% of notes hit, about 120 wrong keys per 20 s excerpt.

On the checkpoint's own 3 test pieces:
- mean frame F1 0.779 on prismatic keys, 0.759 on hinged keys, 0.794 on the dual-arm robot,
  zero-shot;
- onset F1 0.51–0.58;
- 31–90 wrong keys per piece, against 0–1 for the controller;
- a fingering-free variant is clearly worse (0.59).

*Adaptation* (5 seeds). Under +65% key stiffness, −45% actuator gain and +7 mm drift:
- the nominal controller hits 4/44;
- TD-MPC2 hits 43.6/44 (42–44) with 0 wrong keys;
- model-free ES hits 10.6/44.

On held-out conditions (Bach and Twinkle are unseen pieces, with physics inside the pretraining
ranges), it recovers 19.8/21 and 32/32.

*Fingering.*
- 110/113 on the core pedagogy suite. This is a development set; the extended-only passages
  score 58/92.
- On the last 30% of two Chopin pieces with human fingering, the learned scorer raises agreement
  from 124 to 134.2/268 (5-seed mean).
- Under pattern-family-disjoint CV it is worse than the symbolic DP in every seed.

## 5. Ablations

| Disabled component | Effect on the 16-piece suite |
| --- | --- |
| Shield and crossing hover | 0 → 1,255 palm-contact steps (shield alone: 178; hover alone: 2) |
| Two-staff chord sharing | frame F1 0.815 → 0.790, onset F1 0.954 → 0.938 |
| Predictive trigger | Revolutionary onset F1 0.944 → 0.902, La Campanella 0.960 → 0.944; little change elsewhere |
| Strike-lead adaptation | small (frame F1 0.815 → 0.812, +1 wrong key) |
| Chord rolling | 23 notes dropped as unplayable; strict timing metrics *rise* (frame F1 0.841), because rolled notes are deliberately offset |
| Velocity calibration | repertoire r 0.441 → 0.407, staircase r 0.993 → 0.984 |

## 6. Limitations, and what a top-tier submission would still need

1. **External comparability.** The strongest claim a reviewer will ask for is performance on the
   *official* RoboPianist environment (its hand and piano models, its repertoire-150 split),
   head-to-head with published RL and imitation agents. Our controller is tied to our scene;
   porting it, or evaluating those agents in our scene, is the single most important missing
   experiment.
2. **Statistical power for the learned policy.**
   - The zero-shot result now covers 30 held-out works with bootstrap confidence intervals, but
     still only one training seed and a narrow style range (Classical-era quartets, Bach
     chorales).
   - A credible version needs several training seeds and a stylistically broader held-out set,
     such as the RoboPianist-repertoire-150 test split.
3. **Simulation only.** The perturbation experiments stay inside the pretraining randomization
   ranges, and nothing has run on hardware. A sim-to-real claim needs either hardware results or
   out-of-distribution perturbations.
4. **Metric dependence on the planner.**
   - Notes the planner drops or rolls change the reference (see the chord-rolling ablation).
   - A planner-independent reference (the raw score, scoring dropped notes as misses) should be
     reported alongside.
5. **Novelty framing.** Much of the classical pipeline is careful engineering of known pieces
   (DP fingering, QP IK, control barriers). The publishable contributions are likely:
   - full-length virtuoso performance with physical keys;
   - the predictive strike trigger;
   - bimanual safety as a control barrier;
   - the leakage-controlled study of learning on top of a strong controller.

   A paper should be built around those.

## Reproducibility

- Seeds and protocols are recorded in each result JSON.
- `robopianist report` regenerates every table.
- `python scripts/run_ablations.py --all` regenerates the ablations.
- The test suite (`pytest tests`, 64 tests) covers each correctness fix listed in the commit
  history.
