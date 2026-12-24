"""Viterbi DP piano fingering solver grounded in Shadow Hand kinematics."""

from __future__ import annotations

import numpy as np
from typing import Any, Dict, List, Optional, Tuple

from src.fingering.constraints import BiomechanicalHand, FingerState


def _finger_shift(prev: FingerState, curr: FingerState) -> float:
    """Tie-breaker measuring average finger index shift."""
    if not prev.fingers or not curr.fingers:
        return 0.0
    prev_mean = sum(prev.fingers) / len(prev.fingers)
    curr_mean = sum(curr.fingers) / len(curr.fingers)
    return abs(prev_mean - curr_mean)


def redistribute_two_staff_chords(
    rh_events: List[Dict[str, Any]],
    lh_events: List[Dict[str, Any]],
    time_eps: float = 0.03,
    min_leap_dt: float = 0.22,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], int]:
    """Joint 2-staff bimanual chord hand-sharing.

    When one hand faces a chord that exceeds single-hand physical reach (>5 notes
    or unplayable by `BiomechanicalHand`), checks whether the opposite hand can
    comfortably pick up the inner overflow tone(s) (lowest note(s) of an RH chord
    handed to LH, or highest note(s) of an LH chord handed to RH) without hand
    crossing or impossible high-speed leaps.

    Returns `(new_rh_events, new_lh_events, num_notes_shared)`.
    """
    bio_r = BiomechanicalHand(hand="right")
    bio_l = BiomechanicalHand(hand="left")
    rh = [dict(e) for e in rh_events]
    lh = [dict(e) for e in lh_events]
    shared_count = 0

    def _neighbor_pitches(ev_list: List[Dict[str, Any]], t: float) -> Tuple[Optional[Tuple[float, List[int]]], Optional[Tuple[float, List[int]]]]:
        prev_info = None
        next_info = None
        for ev in ev_list:
            et = float(ev.get("onset_sec", ev.get("onset", 0.0)))
            ps = [int(p) for p in (ev.get("pitches") or [])]
            if not ps:
                continue
            if et < t - time_eps:
                if prev_info is None or et > prev_info[0]:
                    prev_info = (et, ps)
            elif et > t + time_eps:
                if next_info is None or et < next_info[0]:
                    next_info = (et, ps)
        return prev_info, next_info

    def _safe_for_helper(helper_list: List[Dict[str, Any]], t: float, new_pitches: List[int]) -> bool:
        prev_info, next_info = _neighbor_pitches(helper_list, t)
        mean_new = sum(new_pitches) / len(new_pitches)
        for info in (prev_info, next_info):
            if info is None:
                continue
            dt = abs(t - info[0])
            mean_nb = sum(info[1]) / len(info[1])
            dist = abs(mean_new - mean_nb)
            if dt < min_leap_dt and dist > 12:
                return False
            if dt < 0.12 and dist > 7:
                return False
        return True

    def _find_simultaneous(ev_list: List[Dict[str, Any]], t: float) -> Optional[int]:
        best_i = None
        best_dt = time_eps
        for i, ev in enumerate(ev_list):
            dt = abs(float(ev.get("onset_sec", ev.get("onset", 0.0))) - t)
            if dt <= best_dt:
                best_dt = dt
                best_i = i
        return best_i

    def _try_share_from(
        busy_list: List[Dict[str, Any]],
        helper_list: List[Dict[str, Any]],
        busy_bio: BiomechanicalHand,
        helper_bio: BiomechanicalHand,
        busy_is_rh: bool,
    ) -> int:
        moved = 0
        for ev in busy_list:
            pitches = sorted({int(p) for p in (ev.get("pitches") or [])})
            if len(pitches) <= 1:
                continue
            if len(pitches) <= 5 and busy_bio._enumerate(pitches):
                continue

            t = float(ev.get("onset_sec", ev.get("onset", 0.0)))
            sim_idx = _find_simultaneous(helper_list, t)
            existing_helper = (
                sorted({int(p) for p in (helper_list[sim_idx].get("pitches") or [])})
                if sim_idx is not None
                else []
            )

            # Peel inner notes (lowest for RH->LH, highest for LH->RH)
            peel_order = list(pitches) if busy_is_rh else list(reversed(pitches))
            chosen_peel: List[int] = []
            for k in range(1, min(3, len(pitches))):
                peeled = sorted(peel_order[:k])
                rem = sorted(p for p in pitches if p not in peeled)
                if not rem:
                    continue
                # Prevent hand crossing: LH max <= RH min
                if busy_is_rh and max(peeled) > min(rem):
                    continue
                if not busy_is_rh and min(peeled) < max(rem):
                    continue
                # Keep register reasonable (don't pull LH above G5 or RH below F2)
                if busy_is_rh and max(peeled) > 76:
                    continue
                if not busy_is_rh and min(peeled) < 43:
                    continue
                cand_helper = sorted(set(existing_helper + peeled))
                if len(cand_helper) > 5 or not helper_bio._enumerate(cand_helper):
                    continue
                if not _safe_for_helper(helper_list, t, cand_helper):
                    continue
                # Accept if busy hand becomes playable or strictly improves span
                busy_now_ok = len(rem) <= 5 and bool(busy_bio._enumerate(rem))
                if busy_now_ok or (max(rem) - min(rem) < max(pitches) - min(pitches) - 2):
                    chosen_peel = peeled
                    if busy_now_ok:
                        break

            if not chosen_peel:
                continue

            peel_set = set(chosen_peel)
            rem_pitches = [p for p in pitches if p not in peel_set]
            orig_notes = list(ev.get("notes") or [])
            moved_notes = [dict(n) for n in orig_notes if int(n.get("pitch_midi", -1)) in peel_set]
            kept_notes = [dict(n) for n in orig_notes if int(n.get("pitch_midi", -1)) not in peel_set]
            helper_staff = 2 if busy_is_rh else 1
            for mn in moved_notes:
                mn["staff"] = helper_staff

            ev["pitches"] = rem_pitches
            ev["event_type"] = "note" if len(rem_pitches) == 1 else "chord"
            if orig_notes:
                ev["notes"] = kept_notes

            if sim_idx is not None:
                hev = helper_list[sim_idx]
                merged_p = sorted(set(existing_helper + chosen_peel))
                hev["pitches"] = merged_p
                hev["event_type"] = "note" if len(merged_p) == 1 else "chord"
                h_notes = list(hev.get("notes") or [])
                seen_p = {int(n["pitch_midi"]) for n in h_notes if "pitch_midi" in n}
                for mn in moved_notes:
                    if int(mn["pitch_midi"]) not in seen_p:
                        h_notes.append(mn)
                if h_notes:
                    hev["notes"] = h_notes
            else:
                new_ev = {
                    "onset": float(ev.get("onset", t)),
                    "onset_sec": t,
                    "staff": helper_staff,
                    "event_type": "note" if len(chosen_peel) == 1 else "chord",
                    "pitches": list(chosen_peel),
                    "held_pitches": [],
                    "notes": moved_notes
                    if moved_notes
                    else [{"pitch_midi": p, "onset_sec": t, "duration_sec": 0.3, "staff": helper_staff} for p in chosen_peel],
                    "shared_from_staff": 1 if busy_is_rh else 2,
                }
                helper_list.append(new_ev)
                helper_list.sort(key=lambda x: float(x.get("onset_sec", x.get("onset", 0.0))))

            moved += len(chosen_peel)
        return moved

    shared_count += _try_share_from(rh, lh, bio_r, bio_l, busy_is_rh=True)
    shared_count += _try_share_from(lh, rh, bio_l, bio_r, busy_is_rh=False)

    # Cross-staff sustained-bass accompaniment rescue (e.g., Moonlight Sonata / Clair de Lune):
    # When LH is sustaining a low bass note/octave and a higher inner accompaniment note (>= E3)
    # appears on staff=2 while RH is free and nearby, hand that inner note to RH so LH keeps
    # holding the bass physically without dropping it!
    lh.sort(key=lambda x: float(x.get("onset_sec", x.get("onset", 0.0))))
    rh.sort(key=lambda x: float(x.get("onset_sec", x.get("onset", 0.0))))
    active_lh_bass: List[Tuple[float, int]] = []  # (release_sec, max_bass_pitch)
    kept_lh: List[Dict[str, Any]] = []
    for ev in lh:
        t = float(ev.get("onset_sec", ev.get("onset", 0.0)))
        pitches = sorted({int(p) for p in (ev.get("pitches") or [])})
        if not pitches:
            kept_lh.append(ev)
            continue
        dur = max(
            (float(n.get("duration_sec", n.get("duration", 0.25))) for n in (ev.get("notes") or [])),
            default=0.25,
        )
        active_lh_bass = [(rel, bp) for rel, bp in active_lh_bass if rel > t + 0.20]
        has_lower_bass_hold = any(bp <= min(pitches) - 5 for _, bp in active_lh_bass)
        moved_cross = False
        if (
            has_lower_bass_hold
            and len(pitches) <= 2
            and min(pitches) >= 52
            and dur <= 0.45
            and _find_simultaneous(rh, t) is None
            and _safe_for_helper(rh, t, pitches)
        ):
            prev_r, next_r = _neighbor_pitches(rh, t)
            # Never stuff cross-staff notes into a rapid RH 16th-note storm (require >= 110ms gap!)
            rh_has_room = (
                (prev_r is None or (t - prev_r[0]) >= 0.11)
                and (next_r is None or (next_r[0] - t) >= 0.11)
            )
            rh_refs = [sum(info[1]) / len(info[1]) for info in (prev_r, next_r) if info is not None]
            mean_p = sum(pitches) / len(pitches)
            if rh_has_room and rh_refs and all(abs(mean_p - rr) <= 13.0 for rr in rh_refs):
                ev_r = dict(ev)
                ev_r["staff"] = 1
                if ev_r.get("notes"):
                    ev_r["notes"] = [dict(n, staff=1) for n in ev_r["notes"]]
                ev_r["shared_from_staff"] = 2
                rh.append(ev_r)
                shared_count += len(pitches)
                moved_cross = True
        if not moved_cross:
            kept_lh.append(ev)
            if dur >= 0.55 and min(pitches) <= 52:
                active_lh_bass.append((t + dur, max(pitches)))

    lh = kept_lh
    rh.sort(key=lambda x: float(x.get("onset_sec", x.get("onset", 0.0))))
    lh.sort(key=lambda x: float(x.get("onset_sec", x.get("onset", 0.0))))
    return rh, lh, shared_count


def expand_rolled_chords(
    events: List[Dict[str, Any]],
    hand: str = "right",
    roll_step_sec: float = 0.065,
) -> List[Dict[str, Any]]:
    """Split physically unplayable wide chords (>hand span or >5 notes) into
    bottom-to-top rolled arpeggio sub-events so all notes can be played instead
    of dropped.

    Preserves the melody onset or rolls cleanly upward from the bass when a
    chord exceeds single-hand reach (e.g., 10th-14th chords in Chopin/Pletnev/Satie).
    """
    bio = BiomechanicalHand(hand=hand)
    out: List[Dict[str, Any]] = []

    for idx, e in enumerate(events):
        pitches = sorted({int(p) for p in (e.get("pitches") or [])})
        if len(pitches) <= 1:
            out.append(dict(e))
            continue

        # Check if the full chord fits simultaneously (unless explicitly marked <arpeggiate/>)
        explicit_arp = bool(e.get("arpeggiate", False))
        full_ok = len(pitches) <= 5 and bool(bio._enumerate(pitches))
        if full_ok and not explicit_arp:
            out.append(dict(e))
            continue

        onset = float(e.get("onset_sec", e.get("onset", 0.0)))
        next_onset = (
            float(events[idx + 1].get("onset_sec", onset + 0.5))
            if idx + 1 < len(events)
            else onset + 0.5
        )
        avail = max(0.04, next_onset - onset)

        # Explicitly marked <arpeggiate/> chords roll cleanly note-by-note bottom-to-top
        # when there is enough rhythmic space (>=65ms per note); otherwise roll in 2 chunks
        # so fast virtuoso passages never collapse below physical finger-strike latency.
        if explicit_arp and avail >= 0.065 * len(pitches):
            chunks: List[List[int]] = [[p] for p in pitches]
        elif explicit_arp and len(pitches) >= 2 and avail >= 0.11:
            mid = max(1, len(pitches) // 2)
            c1, c2 = pitches[:mid], pitches[mid:]
            if bio._enumerate(c1) and bio._enumerate(c2):
                chunks = [c1, c2]
            else:
                chunks = [[p] for p in pitches]
        elif explicit_arp and full_ok:
            out.append(dict(e))
            continue
        else:
            # Greedily partition pitches bottom-to-top into maximal playable chunks,
            # avoiding forced black-key thumbs in multi-note chunks whenever a clean
            # split exists (keeps fast rolled chords at TZ_PRESS without hover stalls).
            chunks = []
            remaining = list(pitches)
            while remaining:
                chunk = [remaining[0]]
                for p in remaining[1:]:
                    trial = chunk + [p]
                    if len(trial) > 5:
                        break
                    valid_states = bio._enumerate(trial)
                    if not valid_states:
                        break
                    # Reject forcing thumb onto a black key if we already have >=1 note
                    # and all valid fingerings put finger 1 on a black key
                    all_black_thumb = all(
                        any(f == 1 and bio.is_black_key(pt) for pt, f in zip(st.pitches, st.fingers))
                        for st in valid_states
                    )
                    if all_black_thumb and len(trial) >= 2:
                        break
                    chunk = trial
                chunks.append(chunk)
                remaining = remaining[len(chunk) :]

        if len(chunks) <= 1:
            out.append(dict(e))
            continue

        base_step = min(roll_step_sec, 0.055) if explicit_arp else roll_step_sec
        step = min(base_step, avail / (len(chunks) + 0.8))
        notes_by_pitch = {
            int(n["pitch_midi"]): dict(n)
            for n in (e.get("notes") or [])
            if "pitch_midi" in n
        }

        for k, chunk in enumerate(chunks):
            sub = dict(e)
            sub_onset = onset + k * step
            sub["onset_sec"] = sub_onset
            sub["pitches"] = list(chunk)
            sub["event_type"] = "note" if len(chunk) == 1 else "chord"
            sub["rolled_part"] = k
            sub["rolled_total"] = len(chunks)
            sub_notes = []
            for p in chunk:
                if p in notes_by_pitch:
                    nd = dict(notes_by_pitch[p])
                    nd["onset_sec"] = sub_onset
                    sub_notes.append(nd)
            if sub_notes:
                sub["notes"] = sub_notes
            out.append(sub)

    out.sort(key=lambda ev: float(ev.get("onset_sec", 0.0)))
    return out


class DPSolver:
    def __init__(
        self,
        hand: str = "right",
        neural_scorer: Optional[Any] = None,
        neural_weight: float = 1.0,
    ):
        self.hand = BiomechanicalHand(hand=hand)
        self.neural_scorer = neural_scorer
        self.neural_weight = float(neural_weight) if neural_scorer is not None else 0.0

    def _prune_chord(self, pitches: List[int]) -> List[int]:
        """If a chord has more than 5 notes, keep bass + top 4."""
        unique = sorted({int(p) for p in pitches})
        if len(unique) <= 5:
            return unique
        n_drop = len(unique) - 5
        return [unique[0]] + unique[1 + n_drop :]

    def solve(self, events: List[Dict[str, Any]]) -> List[List[Optional[int]]]:
        """Viterbi algorithm for polyphonic piano fingerings.

        Args:
            events: list of event dicts containing at least `pitches` and `onset_sec`.

        Returns:
            list of lists, each inner list matching the length of `event['pitches']`
            (with `None` for any pitch that cannot physically be held simultaneously).
        """
        if not events:
            return []

        n_events = len(events)

        # --- 1. State Space Generation ---
        layers: List[List[FingerState]] = []
        held_per_event: List[List[int]] = []

        for e in events:
            raw_pitches = e.get("pitches", []) or []
            held_per_event.append(list(e.get("held_pitches", []) or []))

            if not raw_pitches:
                layers.append([FingerState(tuple(), tuple())])
                continue

            playable_pitches = self._prune_chord(raw_pitches)
            states = self.hand.get_valid_configurations(playable_pitches)
            if not states:
                melody = max(playable_pitches) if self.hand.hand == "right" else min(playable_pitches)
                states = [FingerState((melody,), (3,))]
            layers.append(states)

        # --- 2. Viterbi Initialization ---
        cost_layers: List[List[float]] = []
        parent_layers: List[List[int]] = []

        first_costs = [
            self.hand.static_cost(s, held_pitches=held_per_event[0])
            for s in layers[0]
        ]
        if self.neural_scorer is not None and self.neural_weight > 0.0 and layers[0]:
            empty_prev = [FingerState(tuple(), tuple())]
            n_mat0 = self.neural_scorer.score_layer(empty_prev, layers[0], 0.30, hand=self.hand.hand)
            first_costs = [
                float(c) + self.neural_weight * float(n_mat0[0, ci])
                for ci, c in enumerate(first_costs)
            ]
        cost_layers.append(first_costs)
        parent_layers.append([-1] * len(layers[0]))

        # --- 3. Forward Pass ---
        for t in range(1, n_events):
            prev_layer = layers[t - 1]
            curr_layer = layers[t]
            prev_costs = cost_layers[t - 1]

            dt = max(
                0.0,
                float(events[t].get("onset_sec", 0.0))
                - float(events[t - 1].get("onset_sec", 0.0)),
            )

            if all(c == float("inf") for c in prev_costs):
                prev_costs = [0.0] * len(prev_layer)

            curr_costs: List[float] = []
            curr_parents: List[int] = []

            neural_mat = (
                self.neural_scorer.score_layer(prev_layer, curr_layer, dt, hand=self.hand.hand)
                if (self.neural_scorer is not None and self.neural_weight > 0.0)
                else None
            )

            for ci, curr_state in enumerate(curr_layer):
                min_c = float("inf")
                best_p = -1
                best_shift = float("inf")
                node_cost = self.hand.static_cost(
                    curr_state, held_pitches=held_per_event[t]
                )

                for j, prev_state in enumerate(prev_layer):
                    if prev_costs[j] == float("inf"):
                        continue
                    trans_cost = self.hand.transition_cost(prev_state, curr_state, dt)
                    if neural_mat is not None:
                        trans_cost += self.neural_weight * float(neural_mat[j, ci])
                    total = prev_costs[j] + trans_cost + node_cost
                    shift = _finger_shift(prev_state, curr_state)

                    better = total < min_c - 1e-9
                    tied = abs(total - min_c) <= 1e-9 and shift < best_shift - 1e-9
                    if better or tied:
                        min_c = total
                        best_p = j
                        best_shift = shift

                curr_costs.append(min_c)
                curr_parents.append(best_p)

            if all(c == float("inf") for c in curr_costs) and curr_layer:
                best_local_idx = int(
                    np.argmin(
                        [
                            self.hand.static_cost(s, held_pitches=held_per_event[t])
                            for s in curr_layer
                        ]
                    )
                )
                curr_costs[best_local_idx] = self.hand.static_cost(
                    curr_layer[best_local_idx], held_pitches=held_per_event[t]
                )
                curr_parents[best_local_idx] = -1

            cost_layers.append(curr_costs)
            parent_layers.append(curr_parents)

        # --- 4. Backward Pass ---
        best_path_indices = [0] * n_events
        last_layer_costs = cost_layers[-1]
        best_path_indices[-1] = int(np.argmin(last_layer_costs)) if last_layer_costs else 0

        for t in range(n_events - 1, 0, -1):
            curr_idx = best_path_indices[t]
            parent_idx = parent_layers[t][curr_idx]
            if parent_idx == -1:
                prev_layer_costs = cost_layers[t - 1]
                parent_idx = int(np.argmin(prev_layer_costs)) if prev_layer_costs else 0
            best_path_indices[t - 1] = parent_idx

        # --- 5. Format Output ---
        results: List[List[Optional[int]]] = []
        for t, idx in enumerate(best_path_indices):
            if not layers[t]:
                results.append([])
                continue
            state = layers[t][idx]
            original_pitches = events[t].get("pitches", []) or []
            p_to_f = dict(zip(state.pitches, state.fingers))
            results.append([p_to_f.get(int(p), None) for p in original_pitches])

        return results
