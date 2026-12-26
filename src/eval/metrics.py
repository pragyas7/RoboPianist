# src/eval/metrics.py
"""
Evaluation utilities for CHORD plans.

This module provides functions to:
  - Align events from a reference JSON and a candidate JSON
  - Compute fingering accuracy metrics
  - Compute onset timing error statistics
  - Aggregate everything into a single metrics dict suitable for logs / tables

Assumptions about JSON event structure (both reference and candidate):
  Each file is a dict with key "events" -> List[dict], where each event dict
  contains at least:

    - "onset_sec": float      (attack time in seconds)
    - "staff": int            (1 = RH, 2 = LH)
    - "pitches": List[int]    (ascending MIDI pitches for this event)
    - optionally "fingering": List[int] of same length as "pitches"

This matches the output of src.ingest.parse_musicxml.notes_to_events
and src.fingering.dp_solver.DPSolver, as well as the annotated JSONs.

Typical usage:
    from src.eval.metrics import (
        align_events,
        compute_fingering_metrics,
        compute_timing_metrics,
        compute_all_metrics,
    )
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple, Optional
import math


@dataclass
class AlignmentResult:
    """
    Result of aligning reference and candidate events.

    Attributes:
        matches:
            List of (ref_idx, cand_idx) pairs indicating matched events.
        ref_unmatched:
            List of indices (into ref_events) that had no match.
        cand_unmatched:
            List of indices (into cand_events) that had no match.
    """
    matches: List[Tuple[int, int]]
    ref_unmatched: List[int]
    cand_unmatched: List[int]


def _event_key(e: Dict[str, Any]) -> Tuple[int, Tuple[int, ...]]:
    """
    Key used to group events by (staff, pitches tuple).

    Pitches are treated as an ordered tuple. We assume both reference and
    candidate outputs keep pitches sorted ascending, which is consistent
    with notes_to_events.
    """
    staff = int(e.get("staff", 1))
    pitches = tuple(int(p) for p in e.get("pitches", []))
    return staff, pitches


def align_events(
    ref_events: List[Dict[str, Any]],
    cand_events: List[Dict[str, Any]],
    onset_tolerance: float = 0.03,
) -> AlignmentResult:
    """
    Align reference and candidate events using onset time, staff, and pitches.

    Strategy:
        - Group events by (staff, pitches).
        - Within each group, sort by onset_sec.
        - Greedily match each candidate event to the closest-in-time reference
          event in the same group whose onset_sec differs by <= onset_tolerance.
        - Any leftover events are reported as unmatched.

    Args:
        ref_events: List of reference event dicts.
        cand_events: List of candidate event dicts.
        onset_tolerance: Max allowed |t_ref - t_cand| to consider a match (seconds).

    Returns:
        AlignmentResult with index pairs and unmatched indices.
    """
    # Pre-group indices by (staff, pitches)
    ref_groups: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}
    cand_groups: Dict[Tuple[int, Tuple[int, ...]], List[int]] = {}

    for i, e in enumerate(ref_events):
        k = _event_key(e)
        ref_groups.setdefault(k, []).append(i)

    for j, e in enumerate(cand_events):
        k = _event_key(e)
        cand_groups.setdefault(k, []).append(j)

    matches: List[Tuple[int, int]] = []
    ref_used = set()
    cand_used = set()

    # For each group key that appears in either ref or cand
    all_keys = set(ref_groups.keys()).union(cand_groups.keys())

    for key in sorted(all_keys):
        ref_idx_list = ref_groups.get(key, [])
        cand_idx_list = cand_groups.get(key, [])

        if not ref_idx_list or not cand_idx_list:
            # Nothing to match in this group
            continue

        # Sort by onset_sec within groups (ascending)
        ref_idx_list = sorted(
            ref_idx_list,
            key=lambda i: float(ref_events[i].get("onset_sec", 0.0)),
        )
        cand_idx_list = sorted(
            cand_idx_list,
            key=lambda j: float(cand_events[j].get("onset_sec", 0.0)),
        )

        # Greedy match: for each cand, find nearest-in-time unused ref
        for c_idx in cand_idx_list:
            t_c = float(cand_events[c_idx].get("onset_sec", 0.0))

            best_r = None
            best_dt = None

            # Scan forward on the ref list from current pointer; we allow
            # going backward a little (to catch slightly earlier matches),
            # but keep it simple for now and just check unused refs.
            for r_idx in ref_idx_list:
                if r_idx in ref_used:
                    continue
                t_r = float(ref_events[r_idx].get("onset_sec", 0.0))
                dt = abs(t_r - t_c)
                if dt > onset_tolerance:
                    continue

                if best_dt is None or dt < best_dt:
                    best_dt = dt
                    best_r = r_idx

            if best_r is not None:
                matches.append((best_r, c_idx))
                ref_used.add(best_r)
                cand_used.add(c_idx)

    # Any ref/cand indices not in used sets are unmatched
    ref_unmatched = [i for i in range(len(ref_events)) if i not in ref_used]
    cand_unmatched = [j for j in range(len(cand_events)) if j not in cand_used]

    return AlignmentResult(
        matches=sorted(matches, key=lambda ij: ij[0]),
        ref_unmatched=ref_unmatched,
        cand_unmatched=cand_unmatched,
    )


@dataclass
class FingeringMetrics:
    """
    Fingering accuracy metrics.

    Attributes:
        num_events_compared:
            Number of matched event pairs where both had non-empty “fingering”.
        num_events_exact:
            Number of those for which the entire fingering list matched exactly.
        event_exact_fraction:
            num_events_exact / num_events_compared (0 if denominator is 0).

        num_notes_compared:
            Total number of individual note positions compared across all
            matched events (only positions where both ref and cand have a
            fingering index).
        num_notes_exact:
            Number of note positions with identical finger index.
        note_exact_fraction:
            num_notes_exact / num_notes_compared (0 if denominator is 0).
    """
    num_events_compared: int
    num_events_exact: int
    event_exact_fraction: float

    num_notes_compared: int
    num_notes_exact: int
    note_exact_fraction: float


def compute_fingering_metrics(
    ref_events: List[Dict[str, Any]],
    cand_events: List[Dict[str, Any]],
    matches: List[Tuple[int, int]],
) -> FingeringMetrics:
    """
    Compute fingering accuracy over matched event pairs.

    We compare the "fingering" fields on each event, which are expected to be
    List[int] of the same length as "pitches". For robustness, we only compare
    up to the min length of the two lists.

    Args:
        ref_events: List of reference events.
        cand_events: List of candidate events.
        matches: List of (ref_idx, cand_idx) pairs from align_events.

    Returns:
        FingeringMetrics with per-event and per-note accuracy.
    """
    num_events_compared = 0
    num_events_exact = 0

    num_notes_compared = 0
    num_notes_exact = 0

    for ref_idx, cand_idx in matches:
        ref_f = ref_events[ref_idx].get("fingering")
        cand_f = cand_events[cand_idx].get("fingering")

        if not ref_f or not cand_f:
            # Skip if either side lacks fingering info
            continue

        # Ensure list-like
        ref_list = list(ref_f)
        cand_list = list(cand_f)

        L = min(len(ref_list), len(cand_list))
        if L == 0:
            continue

        # Per-note comparison (only positions with a ground-truth reference finger)
        compared_this_event = 0
        exact_notes_this_event = 0
        for i in range(L):
            if ref_list[i] is None:
                continue
            compared_this_event += 1
            num_notes_compared += 1
            if cand_list[i] is not None and int(ref_list[i]) == int(cand_list[i]):
                num_notes_exact += 1
                exact_notes_this_event += 1

        if compared_this_event == 0:
            continue

        num_events_compared += 1
        # Per-event exactness across all annotated reference positions
        if exact_notes_this_event == compared_this_event and len(ref_list) == len(cand_list):
            num_events_exact += 1

    if num_events_compared > 0:
        event_exact_fraction = num_events_exact / float(num_events_compared)
    else:
        event_exact_fraction = 0.0

    if num_notes_compared > 0:
        note_exact_fraction = num_notes_exact / float(num_notes_compared)
    else:
        note_exact_fraction = 0.0

    return FingeringMetrics(
        num_events_compared=num_events_compared,
        num_events_exact=num_events_exact,
        event_exact_fraction=event_exact_fraction,
        num_notes_compared=num_notes_compared,
        num_notes_exact=num_notes_exact,
        note_exact_fraction=note_exact_fraction,
    )


@dataclass
class TimingMetrics:
    """
    Onset timing error statistics over matched events.

    Attributes:
        num_events:
            Number of matched event pairs used.
        mae:
            Mean absolute error |t_cand - t_ref|.
        rmse:
            Root-mean-square error.
        max_abs_error:
            Maximum absolute timing error.
        median_abs_error:
            Median of absolute timing errors.
    """
    num_events: int
    mae: float
    rmse: float
    max_abs_error: float
    median_abs_error: float


def compute_timing_metrics(
    ref_events: List[Dict[str, Any]],
    cand_events: List[Dict[str, Any]],
    matches: List[Tuple[int, int]],
) -> TimingMetrics:
    """
    Compute onset timing error statistics over matched events.

    Args:
        ref_events: List of reference events.
        cand_events: List of candidate events.
        matches: List of (ref_idx, cand_idx) pairs from align_events.

    Returns:
        TimingMetrics with MAE, RMSE, max, and median absolute error.
    """
    errors: List[float] = []

    for ref_idx, cand_idx in matches:
        t_ref = float(ref_events[ref_idx].get("onset_sec", 0.0))
        t_cand = float(cand_events[cand_idx].get("onset_sec", 0.0))
        errors.append(abs(t_cand - t_ref))

    n = len(errors)
    if n == 0:
        return TimingMetrics(
            num_events=0,
            mae=0.0,
            rmse=0.0,
            max_abs_error=0.0,
            median_abs_error=0.0,
        )

    mae = sum(errors) / n
    rmse = math.sqrt(sum(e * e for e in errors) / n)
    max_abs = max(errors)

    sorted_errs = sorted(errors)
    mid = n // 2
    if n % 2 == 1:
        median = sorted_errs[mid]
    else:
        median = 0.5 * (sorted_errs[mid - 1] + sorted_errs[mid])

    return TimingMetrics(
        num_events=n,
        mae=mae,
        rmse=rmse,
        max_abs_error=max_abs,
        median_abs_error=median,
    )


def compute_all_metrics(
    ref_events: List[Dict[str, Any]],
    cand_events: List[Dict[str, Any]],
    onset_tolerance: float = 0.03,
) -> Dict[str, Any]:
    """
    Convenience wrapper to:
        1) Align events
        2) Compute fingering and timing metrics
        3) Aggregate into a single dict

    Returns:
        metrics: dict with keys:
            - "alignment": {
                  "num_ref_events",
                  "num_cand_events",
                  "num_matches",
                  "num_ref_unmatched",
                  "num_cand_unmatched",
              }
            - "fingering": FingeringMetrics as dict
            - "timing": TimingMetrics as dict
    """
    alignment = align_events(ref_events, cand_events, onset_tolerance=onset_tolerance)

    fingering = compute_fingering_metrics(ref_events, cand_events, alignment.matches)
    timing = compute_timing_metrics(ref_events, cand_events, alignment.matches)

    metrics: Dict[str, Any] = {
        "alignment": {
            "num_ref_events": len(ref_events),
            "num_cand_events": len(cand_events),
            "num_matches": len(alignment.matches),
            "num_ref_unmatched": len(alignment.ref_unmatched),
            "num_cand_unmatched": len(alignment.cand_unmatched),
        },
        "fingering": {
            "num_events_compared": fingering.num_events_compared,
            "num_events_exact": fingering.num_events_exact,
            "event_exact_fraction": fingering.event_exact_fraction,
            "num_notes_compared": fingering.num_notes_compared,
            "num_notes_exact": fingering.num_notes_exact,
            "note_exact_fraction": fingering.note_exact_fraction,
        },
        "timing": {
            "num_events": timing.num_events,
            "mae": timing.mae,
            "rmse": timing.rmse,
            "max_abs_error": timing.max_abs_error,
            "median_abs_error": timing.median_abs_error,
        },
    }

    return metrics


@dataclass
class RoboPianistF1Metrics:
    """Official RoboPianist (Zakka et al., CoRL 2023) 20 Hz frame-wise F1
    plus strict mir_eval-style ±50ms onset F1 metrics."""

    frame_precision: float
    frame_recall: float
    frame_f1: float
    onset_precision: float
    onset_recall: float
    onset_f1: float
    onset_mae_ms: float
    num_frames: int
    num_planned: int
    num_strikes: int


def compute_robopianist_f1(
    planned_notes: List[Tuple[int, float, float]],
    key_roll_20hz: Any,
    strikes: List[Tuple[float, int]],
    fps: float = 20.0,
    onset_tol: float = 0.050,
) -> RoboPianistF1Metrics:
    """Compute both 20 Hz frame-wise RoboPianist F1 and strict ±50ms onset F1.

    Args:
        planned_notes: list of `(pitch_midi, onset_sec, release_sec)` tuples.
        key_roll_20hz: boolean array of shape `(T, 88)` sampled at `fps` (default 20 Hz),
            where column `k` corresponds to MIDI pitch `21 + k`.
        strikes: list of `(strike_time_sec, pitch_midi)` events detected in MuJoCo.
        fps: sampling rate of `key_roll_20hz` (RoboPianist standard = 20.0 Hz).
        onset_tol: strict onset matching tolerance in seconds (mir_eval standard = 0.050s).
    """
    import numpy as np

    dt_frame = 1.0 / float(fps)
    if key_roll_20hz is None:
        played = np.zeros((0, 88), dtype=bool)
    else:
        played = np.asarray(key_roll_20hz, dtype=bool)
        if played.ndim != 2 or played.shape[1] != 88:
            raise ValueError(f"key_roll_20hz must have shape (T, 88), got {played.shape}")
    # Score every planned frame: a roll that stops before the last release counts the missing
    # frames as silence (misses) rather than silently dropping those notes.
    last_frame = max(
        (max(int(round(float(on) / dt_frame)) + 1, int(round(float(rel) / dt_frame)))
         for p, on, rel in planned_notes if 0 <= int(p) - 21 < 88),
        default=0,
    )
    n_frames = max(played.shape[0], last_frame, 1)
    if played.shape[0] < n_frames:
        played = np.concatenate([played, np.zeros((n_frames - played.shape[0], 88), dtype=bool)])
    target = np.zeros((n_frames, 88), dtype=bool)

    for pitch, onset, release in planned_notes:
        col = int(pitch) - 21
        if not (0 <= col < 88):
            continue
        i0 = max(0, int(round(float(onset) / dt_frame)))
        i1 = max(i0 + 1, int(round(float(release) / dt_frame)))
        if i0 < n_frames:
            target[i0 : min(n_frames, i1), col] = True

    tp = int(np.sum(target & played))
    fp = int(np.sum((~target) & played))
    fn = int(np.sum(target & (~played)))

    f_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    f_f1 = (2.0 * f_prec * f_rec / (f_prec + f_rec)) if (f_prec + f_rec) > 0 else 0.0

    # Strict ±50ms mir_eval-style one-to-one onset F1 (maximum matching). Per pitch, with both
    # lists sorted, pairing each planned onset with the earliest unused strike inside its window
    # is optimal for this interval matching (a nearest-strike greedy can strand later notes).
    sorted_planned = sorted(planned_notes, key=lambda x: (x[1], x[0]))
    sorted_strikes = sorted(strikes, key=lambda x: (x[0], x[1]))
    strikes_by_pitch: Dict[int, List[float]] = {}
    for st_t, st_p in sorted_strikes:
        strikes_by_pitch.setdefault(int(st_p), []).append(float(st_t))
    next_free: Dict[int, int] = {}
    matched_errs: List[float] = []
    for pitch, onset, _ in sorted_planned:
        times = strikes_by_pitch.get(int(pitch))
        if not times:
            continue
        j = next_free.get(int(pitch), 0)
        while j < len(times) and times[j] < float(onset) - onset_tol - 1e-9:
            j += 1
        if j < len(times) and times[j] <= float(onset) + onset_tol + 1e-9:
            matched_errs.append(abs(times[j] - float(onset)))
            j += 1
        next_free[int(pitch)] = j

    o_tp = len(matched_errs)
    o_prec = o_tp / len(sorted_strikes) if sorted_strikes else 0.0
    o_rec = o_tp / len(sorted_planned) if sorted_planned else 0.0
    o_f1 = (2.0 * o_prec * o_rec / (o_prec + o_rec)) if (o_prec + o_rec) > 0 else 0.0
    o_mae_ms = (1000.0 * sum(matched_errs) / len(matched_errs)) if matched_errs else 0.0

    return RoboPianistF1Metrics(
        frame_precision=f_prec,
        frame_recall=f_rec,
        frame_f1=f_f1,
        onset_precision=o_prec,
        onset_recall=o_rec,
        onset_f1=o_f1,
        onset_mae_ms=o_mae_ms,
        num_frames=n_frames,
        num_planned=len(sorted_planned),
        num_strikes=len(sorted_strikes),
    )


# Published literature baselines on Nakamura PIG Dataset (Information Sciences 2020; ISMIR 2022)
PUBLISHED_PIG_BASELINES: List[Dict[str, Any]] = [
    {"method": "Nakamura 2nd-order FHMM (2020)", "m_gen": 64.5, "m_high": 70.1, "m_soft": 78.4, "m_rec": 79.5},
    {"method": "DeepFingering BiLSTM (Guan et al., 2022)", "m_gen": 65.2, "m_high": None, "m_soft": None, "m_rec": None},
    {"method": "ArGNN (Ramoneda et al., ISMIR 2022)", "m_gen": 71.2, "m_high": 76.9, "m_soft": 83.8, "m_rec": None},
]


@dataclass
class PIGMultiAnnotatorMetrics:
    """Official Nakamura et al. (2020) multi-annotator PIG fingering metrics."""

    m_gen: float   # General Match Rate (mean across human pianists)
    m_high: float  # Highest Match Rate (max across human pianists)
    m_soft: float  # Soft Match Rate (matches at least one human pianist per note)
    m_rec: float   # Recombination Match Rate (DP best path across pianists, switch cost = 1)
    num_notes: int
    num_annotators: int


def compute_pig_multi_annotator_metrics(
    pred_fingers: List[Optional[int]],
    gt_annotators: List[List[Optional[int]]],
) -> PIGMultiAnnotatorMetrics:
    """Compute official Nakamura PIG multi-annotator metrics `(M_gen, M_high, M_soft, M_rec)`.

    Args:
        pred_fingers: Predicted finger sequence of length N (1..5 or None).
        gt_annotators: List of P human pianist ground-truth sequences of length N.
            Positions where an annotator has `None` are ignored for `M_gen`/`M_high`
            for that annotator; for `M_rec`, unannotated positions in an annotator
            yield 0 match credit (so the DP path must rely on annotated pianists).
            Annotators with zero non-None annotations are excluded.
    """
    valid_gts = [g for g in gt_annotators if g and any(x is not None for x in g)]
    if not pred_fingers or not valid_gts:
        return PIGMultiAnnotatorMetrics(0.0, 0.0, 0.0, 0.0, 0, 0)

    n = min(len(pred_fingers), min(len(g) for g in valid_gts))
    if n == 0:
        return PIGMultiAnnotatorMetrics(0.0, 0.0, 0.0, 0.0, 0, len(valid_gts))

    # Filter to positions where at least one annotator provided a ground-truth finger
    idxs = [i for i in range(n) if any(g[i] is not None for g in valid_gts)]
    if not idxs:
        return PIGMultiAnnotatorMetrics(0.0, 0.0, 0.0, 0.0, 0, len(valid_gts))

    # 1) M_gen and M_high
    per_ann_accs: List[float] = []
    for g in valid_gts:
        comp = 0
        exact = 0
        for i in idxs:
            if g[i] is None:
                continue
            comp += 1
            if pred_fingers[i] is not None and int(pred_fingers[i]) == int(g[i]):
                exact += 1
        if comp > 0:
            per_ann_accs.append(exact / comp)

    m_gen = sum(per_ann_accs) / len(per_ann_accs) if per_ann_accs else 0.0
    m_high = max(per_ann_accs) if per_ann_accs else 0.0

    # 2) M_soft: note matches if ANY annotator agrees
    soft_hits = 0
    for i in idxs:
        pf = pred_fingers[i]
        if pf is not None and any(g[i] is not None and int(g[i]) == int(pf) for g in valid_gts):
            soft_hits += 1
    m_soft = soft_hits / len(idxs)

    # 3) M_rec: Nakamura (2020) recombination match rate with annotator-switch penalty = 1
    P = len(valid_gts)
    if P == 1:
        m_rec = m_gen
    else:
        dp = [
            1.0 if (pred_fingers[idxs[0]] is not None and valid_gts[p][idxs[0]] is not None and int(pred_fingers[idxs[0]]) == int(valid_gts[p][idxs[0]])) else 0.0
            for p in range(P)
        ]
        for i in idxs[1:]:
            pf = pred_fingers[i]
            nxt = [0.0] * P
            best_prev = max(dp)
            for p in range(P):
                hit = 1.0 if (pf is not None and valid_gts[p][i] is not None and int(pf) == int(valid_gts[p][i])) else 0.0
                # Stay on same pianist (0 switch penalty) vs switch from best other pianist (-1.0)
                nxt[p] = hit + max(dp[p], best_prev - 1.0)
            dp = nxt
        m_rec = max(0.0, max(dp)) / len(idxs)

    return PIGMultiAnnotatorMetrics(
        m_gen=m_gen,
        m_high=m_high,
        m_soft=m_soft,
        m_rec=m_rec,
        num_notes=len(idxs),
        num_annotators=P,
    )


@dataclass
class DynamicsMetrics:
    """Quantitative expressive dynamics & physical key-strike velocity accuracy metrics."""

    num_matched: int
    score_vel_range: float
    blended_vel_mae: float
    blended_pearson_r: float
    phys_vel_mae: float
    phys_pearson_r: float
    phys_vel_range: float
    dynamic_range_ratio: float
    pedal_iou: float


def _pearson_r(xs: List[float], ys: List[float]) -> float:
    n = len(xs)
    if n < 2:
        return 0.0
    mx = sum(xs) / n
    my = sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 1e-12 or vy <= 1e-12:
        return 0.0
    cov = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    return float(cov / math.sqrt(vx * vy))


def compute_pedal_iou(
    ref_intervals: List[Tuple[float, float]],
    meas_intervals: List[Tuple[float, float]],
    dt: float = 0.02,
) -> float:
    """Compute temporal IoU between reference and physically measured sustain-pedal intervals."""
    if not ref_intervals and not meas_intervals:
        return 1.0
    if not ref_intervals or not meas_intervals:
        return 0.0
    t_end = max(
        max((b for _, b in ref_intervals), default=0.0),
        max((b for _, b in meas_intervals), default=0.0),
    )
    n_bins = max(1, int(math.ceil(t_end / dt)))
    inter = 0
    union = 0
    for k in range(n_bins):
        t = (k + 0.5) * dt
        r_on = any(a <= t <= b for a, b in ref_intervals)
        m_on = any(a <= t <= b for a, b in meas_intervals)
        if r_on and m_on:
            inter += 1
        if r_on or m_on:
            union += 1
    return float(inter / max(1, union))


def compute_dynamics_metrics(
    planned_notes: List[Tuple[float, int, int]],
    strike_events: List[Tuple[float, int, int, float]],
    phys_strike_events: Optional[List[Tuple[float, int, int, float]]] = None,
    ref_pedal: Optional[List[Tuple[float, float]]] = None,
    meas_pedal: Optional[List[Tuple[float, float]]] = None,
    match_tol_sec: float = 0.15,
) -> DynamicsMetrics:
    """Match planned `(onset_sec, pitch, score_vel)` against played & pure-physical strike velocities."""
    used = set()
    s_vels: List[float] = []
    b_vels: List[float] = []
    p_vels: List[float] = []

    phys_list = phys_strike_events if phys_strike_events else strike_events
    for onset, pitch, s_vel in sorted(planned_notes, key=lambda x: (x[0], x[1])):
        best_i = None
        best_dt = match_tol_sec + 1.0
        for i, (st, pm, _, _) in enumerate(strike_events):
            if i in used or int(pm) != int(pitch):
                continue
            dt_err = abs(float(st) - float(onset))
            if dt_err <= match_tol_sec and dt_err < best_dt:
                best_dt = dt_err
                best_i = i
        if best_i is None:
            continue
        used.add(best_i)
        s_vels.append(float(s_vel))
        b_vels.append(float(strike_events[best_i][2]))
        p_vels.append(float(phys_list[best_i][2]) if best_i < len(phys_list) else float(strike_events[best_i][2]))

    n = len(s_vels)
    if n == 0:
        return DynamicsMetrics(0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    b_mae = sum(abs(a - b) for a, b in zip(s_vels, b_vels)) / n
    p_mae = sum(abs(a - b) for a, b in zip(s_vels, p_vels)) / n
    s_rng = max(s_vels) - min(s_vels)
    p_rng = max(p_vels) - min(p_vels)
    ratio = (p_rng / s_rng) if s_rng > 1e-6 else 1.0
    p_iou = (
        compute_pedal_iou(ref_pedal or [], meas_pedal or [])
        if (ref_pedal is not None or meas_pedal is not None)
        else 1.0
    )

    return DynamicsMetrics(
        num_matched=n,
        score_vel_range=s_rng,
        blended_vel_mae=b_mae,
        blended_pearson_r=_pearson_r(s_vels, b_vels),
        phys_vel_mae=p_mae,
        phys_pearson_r=_pearson_r(s_vels, p_vels),
        phys_vel_range=p_rng,
        dynamic_range_ratio=ratio,
        pedal_iou=p_iou,
    )
