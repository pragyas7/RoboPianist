from __future__ import annotations

import json
import math
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, asdict
from collections import defaultdict
from typing import Any, Dict, List, Tuple, Optional
import bisect

import music21 as m21

from src.paths import resolve_repo_path

@dataclass
class NoteInfo:
    pitch_midi: int
    onset: float # symbolic (quarterlengths)
    onset_sec: float # real-time (seconds)
    duration: float # symbolic
    duration_sec: float #real- time
    velocity: int # MIDI velocity (0 - 127)
    staff: int
    voice: Optional[str]
    measure: Optional[int]
    part_idx: int
    note_id: str # debug id
    is_grace: bool = False
    arpeggiate: bool = False
    articulation: Optional[str] = None

@dataclass
class Event:
    onset: float
    onset_sec: float 
    staff: int
    event_type: str # either "note" or "chord"
    pitches: List[int]
    held_pitches: List[int] # notes started alr that are not yet finished
    notes: List[Dict[str, Any]]
    arpeggiate: bool = False

def _build_velocity_map(part: m21.stream.Part, default_start: bool = True) -> List[Tuple[float, int]]:
    """Scan a part for dynamic marks (p, f, ff, ...): sorted list of (offset_ql, midi_velocity).

    With `default_start`, an `mp` (64) entry is prepended when nothing is marked at offset 0.
    """
    dynamic_map = {'ppp': 16, 'pp': 33, 'p': 49, 'mp': 64, 'mf': 80, 'f': 97, 'ff': 112, 'fff': 126}
    dynamics_list = []
    
    for el in part.recurse():
        if isinstance(el, m21.dynamics.Dynamic):
            vel = dynamic_map.get(el.value, 64)
            try:
                offset = float(el.getOffsetInHierarchy(part))
                dynamics_list.append((offset, int(vel)))
            except Exception:
                continue

    dynamics_list.sort(key=lambda x: x[0])
    if default_start and (not dynamics_list or dynamics_list[0][0] > 0.0):
        dynamics_list.insert(0, (0.0, 64))
    return dynamics_list

def _build_wedge_map(part: m21.stream.Part) -> List[Tuple[float, float, int]]:
    """Extract crescendo (+1) / diminuendo (-1) hairpin spans: (start_ql, end_ql, direction)."""
    wedges: List[Tuple[float, float, int]] = []
    for sp in part.recurse().getElementsByClass(m21.dynamics.DynamicWedge):
        try:
            first = sp.getFirst()
            last = sp.getLast()
            if first is None or last is None:
                continue
            s_ql = float(first.getOffsetInHierarchy(part))
            e_ql = float(last.getOffsetInHierarchy(part)) + float(getattr(last.duration, "quarterLength", 0.0) or 0.0)
            if e_ql <= s_ql:
                continue
            direction = 1 if isinstance(sp, m21.dynamics.Crescendo) else -1
            wedges.append((s_ql, e_ql, direction))
        except Exception:
            continue
    return wedges


def _get_velocity_at_offset(
    offset: float,
    velocity_map: List[Tuple[float, int]],
    wedges: Optional[List[Tuple[float, float, int]]] = None,
) -> int:
    """Lookup active dynamic velocity and interpolate across crescendo/diminuendo hairpins."""
    idx = bisect.bisect_right(velocity_map, (offset, 128)) - 1
    base = 64 if idx < 0 else velocity_map[idx][1]
    if wedges:
        for s_ql, e_ql, direction in wedges:
            if s_ql <= offset <= e_ql and e_ql > s_ql:
                frac = (offset - s_ql) / (e_ql - s_ql)
                # Ramp toward next explicit dynamic if present right after wedge, else +/-22
                nxt_vel = None
                if idx + 1 < len(velocity_map) and velocity_map[idx + 1][0] <= e_ql + 2.0:
                    nxt_vel = velocity_map[idx + 1][1]
                target = nxt_vel if nxt_vel is not None else int(max(20, min(124, base + direction * 22)))
                return int(max(16, min(127, round(base + frac * (target - base)))))
    return base


def _extract_raw_midi_pedals(midi_path: str) -> List[Tuple[float, float]]:
    """Extract real MIDI CC64 sustain-pedal `(down_sec, up_sec)` intervals from `.mid/.midi`."""
    try:
        mf = m21.midi.MidiFile()
        mf.open(midi_path)
        mf.read()
        mf.close()
    except Exception:
        return []

    tpq = max(1, int(getattr(mf, "ticksPerQuarterNote", 480) or 480))
    tempo_events: List[Tuple[int, int]] = []  # (abs_tick, usec_per_beat)
    cc64_events: List[Tuple[int, int]] = []   # (abs_tick, value)
    max_tick = 0

    for tr in mf.tracks:
        cur_tick = 0
        for ev in tr.events:
            if isinstance(ev, m21.midi.DeltaTime):
                cur_tick += int(ev.time)
                if cur_tick > max_tick:
                    max_tick = cur_tick
                continue
            if ev.type == m21.midi.MetaEvents.SET_TEMPO and getattr(ev, "data", None):
                try:
                    usec = int.from_bytes(ev.data, "big")
                    if usec > 0:
                        tempo_events.append((cur_tick, usec))
                except Exception:
                    pass
            elif ev.type == m21.midi.ChannelVoiceMessages.CONTROLLER_CHANGE:
                if getattr(ev, "parameter1", None) == 64:
                    cc64_events.append((cur_tick, int(getattr(ev, "parameter2", 0))))

    if not cc64_events:
        return []

    tempo_events.sort(key=lambda x: x[0])
    if not tempo_events or tempo_events[0][0] > 0:
        tempo_events.insert(0, (0, 500_000))  # 120 BPM default

    # Build piecewise tick -> seconds table
    segs: List[Tuple[int, float, float]] = []  # (start_tick, start_sec, sec_per_tick)
    cur_sec = 0.0
    prev_t, prev_us = tempo_events[0]
    segs.append((prev_t, 0.0, (prev_us / 1e6) / float(tpq)))
    for tk, us in tempo_events[1:]:
        if tk == prev_t:
            segs[-1] = (tk, cur_sec, (us / 1e6) / float(tpq))
            prev_us = us
            continue
        cur_sec += (tk - prev_t) * ((prev_us / 1e6) / float(tpq))
        segs.append((tk, cur_sec, (us / 1e6) / float(tpq)))
        prev_t, prev_us = tk, us

    seg_ticks = [s[0] for s in segs]

    def _tick_to_sec(tick: int) -> float:
        i = bisect.bisect_right(seg_ticks, tick) - 1
        i = max(0, i)
        st, ss, spt = segs[i]
        return ss + (tick - st) * spt

    cc64_events.sort(key=lambda x: x[0])
    intervals: List[Tuple[float, float]] = []
    cur_down: Optional[float] = None
    for tk, val in cc64_events:
        t_sec = _tick_to_sec(tk)
        if val >= 64:
            if cur_down is None:
                cur_down = t_sec
        else:
            if cur_down is not None:
                if t_sec > cur_down + 0.04:
                    intervals.append((round(cur_down, 4), round(t_sec, 4)))
                cur_down = None
    if cur_down is not None:
        end_sec = _tick_to_sec(max_tick)
        if end_sec > cur_down + 0.04:
            intervals.append((round(cur_down, 4), round(end_sec, 4)))
    return intervals


def _extract_raw_musicxml_pedals(
    musicxml_path: str,
    tempo_segments: List[Tuple[float, float, float]],
) -> List[Tuple[float, float]]:
    """Parse raw MusicXML `<pedal type='start|stop|change'/>` tags (which music21 drops)."""
    xml_bytes: Optional[bytes] = None
    try:
        if musicxml_path.lower().endswith(".mxl"):
            with zipfile.ZipFile(musicxml_path, "r") as zf:
                xml_names = [
                    n for n in zf.namelist()
                    if n.lower().endswith((".xml", ".musicxml")) and "META-INF" not in n
                ]
                if xml_names:
                    xml_bytes = zf.read(xml_names[0])
        elif musicxml_path.lower().endswith((".xml", ".musicxml")):
            with open(musicxml_path, "rb") as f:
                xml_bytes = f.read()
        else:
            return []
    except Exception:
        return []
    if not xml_bytes:
        return []

    try:
        root = ET.fromstring(xml_bytes)
    except Exception:
        return []

    raw_events: List[Tuple[float, str]] = []
    max_piece_ql = 0.0
    for part in root.findall(".//part"):
        divisions = 1
        measure_start_ql = 0.0
        for measure in part.findall("measure"):
            cur_ql = measure_start_ql
            max_ql = measure_start_ql
            for child in measure:
                tag = child.tag.split("}")[-1]
                if tag == "attributes":
                    div_el = child.find("divisions")
                    if div_el is not None and div_el.text:
                        try:
                            divisions = max(1, int(div_el.text.strip()))
                        except ValueError:
                            pass
                elif tag == "direction":
                    ped = child.find(".//pedal")
                    if ped is not None:
                        ptype = (ped.attrib.get("type") or "").strip().lower()
                        t_sec = _offset_to_seconds(cur_ql, tempo_segments)
                        if ptype in ("start", "continue"):
                            raw_events.append((t_sec, "down"))
                        elif ptype == "stop":
                            raw_events.append((t_sec, "up"))
                        elif ptype == "change":
                            raw_events.append((t_sec, "change"))
                elif tag == "note":
                    if child.find("chord") is None and child.find("grace") is None:
                        dur_el = child.find("duration")
                        if dur_el is not None and dur_el.text:
                            try:
                                cur_ql += int(dur_el.text.strip()) / float(divisions)
                                max_ql = max(max_ql, cur_ql)
                            except ValueError:
                                pass
                elif tag == "backup":
                    dur_el = child.find("duration")
                    if dur_el is not None and dur_el.text:
                        try:
                            cur_ql = max(measure_start_ql, cur_ql - int(dur_el.text.strip()) / float(divisions))
                        except ValueError:
                            pass
                elif tag == "forward":
                    dur_el = child.find("duration")
                    if dur_el is not None and dur_el.text:
                        try:
                            cur_ql += int(dur_el.text.strip()) / float(divisions)
                            max_ql = max(max_ql, cur_ql)
                        except ValueError:
                            pass
            measure_start_ql = max_ql
            max_piece_ql = max(max_piece_ql, max_ql)

    raw_events.sort(key=lambda x: x[0])
    intervals: List[Tuple[float, float]] = []
    cur_down: Optional[float] = None
    for t_sec, kind in raw_events:
        if kind == "down":
            if cur_down is not None and t_sec > cur_down + 0.05:
                intervals.append((round(cur_down, 4), round(max(cur_down + 0.05, t_sec - 0.02), 4)))
            cur_down = t_sec
        elif kind == "change":
            if cur_down is not None and t_sec > cur_down + 0.05:
                intervals.append((round(cur_down, 4), round(max(cur_down + 0.05, t_sec - 0.02), 4)))
            cur_down = t_sec + 0.01
        elif kind == "up" and cur_down is not None:
            if t_sec > cur_down + 0.05:
                intervals.append((round(cur_down, 4), round(t_sec, 4)))
            cur_down = None
    if cur_down is not None:
        end_sec = _offset_to_seconds(max_piece_ql, tempo_segments)
        if end_sec > cur_down + 0.05:
            intervals.append((round(cur_down, 4), round(end_sec, 4)))
    return intervals


def extract_pedal_marks(
    score: m21.stream.Score,
    musicxml_path: Optional[str] = None,
) -> List[Tuple[float, float]]:
    """Extract explicit sustain-pedal (down_sec, up_sec) intervals from MusicXML or MIDI CC64."""
    tempo_segments = _build_tempo_map(score)
    if musicxml_path:
        musicxml_path = resolve_repo_path(musicxml_path)
        low = musicxml_path.lower()
        if low.endswith((".mid", ".midi")):
            midi_ped = _extract_raw_midi_pedals(musicxml_path)
            if midi_ped:
                return midi_ped
        else:
            raw_ped = _extract_raw_musicxml_pedals(musicxml_path, tempo_segments)
            if raw_ped:
                return raw_ped

    events: List[Tuple[float, str]] = []
    for el in score.recurse():
        cls_name = type(el).__name__.lower()
        txt = str(getattr(el, "content", "") or getattr(el, "text", "") or "").strip().lower()
        is_ped_down = ("pedal" in cls_name and "stop" not in cls_name) or txt in ("ped", "ped.", "pedal")
        is_ped_up = txt in ("*", "ped. off", "senza ped.", "senza ped")
        if not (is_ped_down or is_ped_up):
            continue
        try:
            off_ql = float(el.getOffsetInHierarchy(score))
            t_sec = _offset_to_seconds(off_ql, tempo_segments)
            events.append((t_sec, "down" if is_ped_down else "up"))
        except Exception:
            continue
    events.sort(key=lambda x: x[0])
    intervals: List[Tuple[float, float]] = []
    cur_down: Optional[float] = None
    for t_sec, kind in events:
        if kind == "down":
            if cur_down is not None and t_sec > cur_down + 0.05:
                intervals.append((round(cur_down, 4), round(max(cur_down + 0.05, t_sec - 0.02), 4)))
            cur_down = t_sec
        elif kind == "up" and cur_down is not None:
            if t_sec > cur_down + 0.05:
                intervals.append((round(cur_down, 4), round(t_sec, 4)))
            cur_down = None
    if cur_down is not None:
        try:
            end_ql = float(score.highestTime)
            end_sec = _offset_to_seconds(end_ql, tempo_segments)
            if end_sec > cur_down + 0.05:
                intervals.append((round(cur_down, 4), round(end_sec, 4)))
        except Exception:
            pass
    return intervals

def _safe_measure_number(n: m21.base.Music21Object) -> Optional[int]:
    try:
        return n.measureNumber
    except:
        return None
    
def _build_tempo_map(score: m21.stream.Score, default_bpm: float = 120.0) -> List[Tuple[float, float, float]]:
    """Build piecewise-linear tempo segments: (start_ql, start_sec, bpm),
    incorporating both explicit MetronomeMarks and expressive tempo words
    (`rit.`, `rall.`, `allargando`, `accel.`, `a tempo`)."""
    flat = score.flatten()
    mm_marks: Dict[float, float] = {}
    for mm in flat.getElementsByClass(m21.tempo.MetronomeMark):
        try:
            bpm = mm.getQuarterBPM()
        except Exception:
            bpm = getattr(mm, "number", None)
        if bpm is None:
            continue
        bpm_f = float(bpm)
        if math.isfinite(bpm_f) and bpm_f > 0.0:
            mm_marks[float(mm.offset)] = bpm_f

    # Collect expressive rubato/tempo words (rit., rall., accel., a tempo)
    expr_marks: List[Tuple[float, str]] = []
    for te in flat.getElementsByClass(m21.expressions.TextExpression):
        txt = str(getattr(te, "content", "") or "").strip().lower()
        off = float(te.offset)
        if any(k in txt for k in ("a tempo", "tempo i", "tempo 1")):
            expr_marks.append((off, "a_tempo"))
        elif any(k in txt for k in ("rit.", "ritard", "rall.", "rallent", "allarg")):
            expr_marks.append((off, "rit"))
        elif any(k in txt for k in ("accel", "stringendo")):
            expr_marks.append((off, "accel"))

    # Merge chronologically: MetronomeMark sets base_bpm; expressive words modulate it
    timeline: List[Tuple[float, str, float]] = [
        (ql, "mm", bpm) for ql, bpm in mm_marks.items()
    ] + [(ql, kind, 0.0) for ql, kind in expr_marks]
    timeline.sort(key=lambda x: (x[0], 0 if x[1] == "mm" else 1))

    marks: Dict[float, float] = {}
    base_bpm = float(default_bpm)
    if mm_marks:
        first_ql = min(mm_marks.keys())
        if first_ql <= 0.0:
            base_bpm = mm_marks[first_ql]
    for ql, kind, val in timeline:
        if kind == "mm":
            base_bpm = val
            marks[ql] = base_bpm
        elif kind == "a_tempo":
            marks[ql] = base_bpm
        elif kind == "rit":
            marks[ql] = max(30.0, base_bpm * 0.86)
        elif kind == "accel":
            marks[ql] = min(240.0, base_bpm * 1.12)

    sorted_marks = sorted(marks.items(), key=lambda kv: kv[0])
    if not sorted_marks or sorted_marks[0][0] > 0.0:
        sorted_marks.insert(0, (0.0, float(default_bpm)))

    segments: List[Tuple[float, float, float]] = []
    cur_sec = 0.0
    prev_ql, prev_bpm = sorted_marks[0]
    segments.append((prev_ql, cur_sec, prev_bpm))
    for ql, bpm in sorted_marks[1:]:
        cur_sec += (ql - prev_ql) * (60.0 / prev_bpm)
        segments.append((ql, cur_sec, bpm))
        prev_ql, prev_bpm = ql, bpm
    return segments


def _offset_to_seconds(offset_ql: float, tempo_segments: List[Tuple[float, float, float]]) -> float:
    starts = [seg[0] for seg in tempo_segments]
    idx = bisect.bisect_right(starts, offset_ql) - 1
    if idx < 0:
        idx = 0
    seg_ql, seg_sec, seg_bpm = tempo_segments[idx]
    return seg_sec + (offset_ql - seg_ql) * (60.0 / seg_bpm)


def _part_prefix(part: m21.stream.Part) -> str:
    """Instrument prefix of a music21 part-staff id (`P1-Staff2` -> `P1`); the id itself otherwise."""
    pid = str(getattr(part, "id", "") or "")
    return pid.split("-Staff")[0] if "-Staff" in pid else pid


def _infer_part_staff(
    part: m21.stream.Part, p_idx: int, num_parts: int, staves_in_part: Optional[int] = None
) -> Optional[int]:
    """Infer piano hand staff (1 = RH, 2 = LH, 0 = shared middle staff in 3-staff scores).

    `staves_in_part` is the number of part-staffs sharing this part's instrument prefix. A
    `Staff2` is only the shared middle staff when its own instrument has a `Staff3`; counting
    all parts would misread a 2-staff piano's LH whenever the score has any other part.
    """
    pid = str(getattr(part, "id", "") or "")
    if "Staff1" in pid:
        return 1
    if "Staff3" in pid:
        return 2
    if "Staff2" in pid:
        # In 3-staff piano notation (Pletnev, Liszt, Rachmaninoff), Staff2 is
        # dynamically shared between RH and LH; in 2-staff scores it is LH.
        n_staves = staves_in_part if staves_in_part is not None else num_parts
        return 0 if n_staves >= 3 else 2
    if num_parts == 2:
        return 1 if p_idx == 0 else 2
    if num_parts >= 3:
        if p_idx == 0:
            return 1
        if p_idx == num_parts - 1:
            return 2
        return 0
    return None


def _infer_staff(n: Any, pitch_midi: int, part_staff: Optional[int] = None) -> int:
    """Infer staff (1 = RH, 2 = LH, 0 = flexible middle staff to be redistributed)."""
    if part_staff == 0:
        return 0
    if hasattr(n, "staff") and n.staff is not None:
        try:
            s = int(n.staff)
            if s in (1, 2):
                return s
        except Exception:
            pass
    if part_staff in (1, 2):
        return part_staff
    return 1 if pitch_midi >= 60 else 2


def _is_attack(n) -> bool:
    if getattr(n, "tie", None) is None:
        return True
    return n.tie.type == 'start'


def _extend_tied_note(
    active_ties: Dict[Tuple[int, int, int], NoteInfo],
    key: Tuple[int, int, int],
    end_ql: float,
    end_sec: float,
) -> None:
    prev = active_ties.get(key)
    if prev is None:
        return
    if end_ql > prev.onset + prev.duration:
        prev.duration = end_ql - prev.onset
    if end_sec > prev.onset_sec + prev.duration_sec:
        prev.duration_sec = end_sec - prev.onset_sec


def _redistribute_shared_staff(note_infos: List[NoteInfo], onset_eps: float = 1e-6) -> None:
    """Assign shared middle-staff notes (`staff == 0`) to RH (1) or LH (2).

    Minimizes simultaneous hand span (keeping each hand <= 12 semitones and <= 5
    notes whenever possible) and preserves hand register continuity.
    """
    if not any(ni.staff == 0 for ni in note_infos):
        return

    buckets: Dict[float, List[NoteInfo]] = defaultdict(list)
    for ni in note_infos:
        q_on = round(ni.onset / onset_eps) * onset_eps if onset_eps > 0 else ni.onset
        buckets[q_on].append(ni)

    rh_anchor = 72.0
    lh_anchor = 48.0

    for onset in sorted(buckets.keys()):
        group = buckets[onset]
        rh_p = [ni.pitch_midi for ni in group if ni.staff == 1]
        lh_p = [ni.pitch_midi for ni in group if ni.staff == 2]
        mid = sorted([ni for ni in group if ni.staff == 0], key=lambda x: x.pitch_midi)

        for ni in mid:
            p = ni.pitch_midi

            def _hand_cost(existing: List[int], anchor: float, is_rh: bool) -> float:
                cand = existing + [p]
                span = max(cand) - min(cand)
                cost = abs(p - anchor) * 0.5
                if existing:
                    cost += abs(p - (sum(existing) / len(existing))) * 0.6
                if span > 12:
                    cost += 25.0 + (span - 12) * 4.0
                if len(cand) > 5:
                    cost += 40.0
                # Gentle register prior around middle C (60)
                if is_rh and p < 55:
                    cost += (55 - p) * 0.8
                if not is_rh and p > 67:
                    cost += (p - 67) * 0.8
                return cost

            c_rh = _hand_cost(rh_p, rh_anchor, is_rh=True)
            c_lh = _hand_cost(lh_p, lh_anchor, is_rh=False)
            if c_rh <= c_lh:
                ni.staff = 1
                rh_p.append(p)
            else:
                ni.staff = 2
                lh_p.append(p)

        if rh_p:
            rh_anchor = 0.6 * rh_anchor + 0.4 * (sum(rh_p) / len(rh_p))
        if lh_p:
            lh_anchor = 0.6 * lh_anchor + 0.4 * (sum(lh_p) / len(lh_p))


def _build_key_sig_map(part: m21.stream.Part) -> List[Tuple[float, int]]:
    """Extract sorted `(offset_ql, sharps)` key-signature timeline for diatonic ornament expansion."""
    ks_list: List[Tuple[float, int]] = []
    for ks in part.recurse().getElementsByClass(m21.key.KeySignature):
        try:
            off = float(ks.getOffsetInHierarchy(part))
            ks_list.append((off, int(ks.sharps)))
        except Exception:
            continue
    ks_list.sort(key=lambda x: x[0])
    if not ks_list or ks_list[0][0] > 0.0:
        ks_list.insert(0, (0.0, 0))
    return ks_list


def _diatonic_upper_neighbor(midi: int, offset_ql: float, ks_map: List[Tuple[float, int]]) -> int:
    """Return key-signature-aware diatonic upper neighbor (`midi + 1` or `midi + 2`)."""
    idx = bisect.bisect_right(ks_map, (offset_ql, 99)) - 1
    sharps = ks_map[max(0, idx)][1] if ks_map else 0
    diatonic_pcs = {(k * 7) % 12 for k in range(sharps - 1, sharps + 6)}
    pc = int(midi) % 12
    if ((pc + 1) % 12) in diatonic_pcs and ((pc + 2) % 12) not in diatonic_pcs:
        return min(108, int(midi) + 1)
    return min(108, int(midi) + 2)


def extract_note_table(score: m21.stream.Score) -> List[NoteInfo]:
    note_infos: List[NoteInfo] = []
    tempo_segments = _build_tempo_map(score)
    parts = list(score.parts)
    num_parts = len(parts)
    active_ties: Dict[Tuple[int, int, int], NoteInfo] = {}

    # Group part-staffs by instrument: staff counts decide 2- vs 3-staff notation, and dynamics
    # and hairpins (usually written on one staff only) apply to every staff of the instrument.
    prefix_parts: Dict[str, List[m21.stream.Part]] = defaultdict(list)
    for part in parts:
        prefix_parts[_part_prefix(part)].append(part)
    prefix_vel: Dict[str, List[Tuple[float, int]]] = {}
    prefix_wedges: Dict[str, List[Tuple[float, float, int]]] = {}
    for prefix, group in prefix_parts.items():
        explicit = sorted(
            (d for g in group for d in _build_velocity_map(g, default_start=False)), key=lambda x: x[0]
        )
        if not explicit or explicit[0][0] > 0.0:
            explicit.insert(0, (0.0, 64))
        prefix_vel[prefix] = explicit
        prefix_wedges[prefix] = sorted({w for g in group for w in _build_wedge_map(g)})

    for p_idx, part in enumerate(parts):
        prefix = _part_prefix(part)
        part_staff = _infer_part_staff(part, p_idx, num_parts, staves_in_part=len(prefix_parts[prefix]))
        vel_map = prefix_vel[prefix]
        wedges = prefix_wedges[prefix]
        ks_map = _build_key_sig_map(part)
        flat_part = part.flatten()
        # Count consecutive grace notes per symbolic offset so runs stagger sequentially
        part_notes = list(flat_part.notes)
        grace_counts: Dict[float, int] = defaultdict(int)
        for n in part_notes:
            if float(n.duration.quarterLength) <= 0.0 or getattr(n.duration, "isGrace", False):
                grace_counts[round(float(n.offset), 6)] += 1
        grace_seen: Dict[float, int] = defaultdict(int)

        for n in part_notes:
            onset = float(n.offset)
            dur_ql = float(n.duration.quarterLength)
            is_grace = dur_ql <= 0.0 or getattr(n.duration, "isGrace", False)
            measure_num = _safe_measure_number(n)
            onset_sec = _offset_to_seconds(onset, tempo_segments)
            grace_onset_ql = onset
            if is_grace:
                gkey = round(onset, 6)
                g_total = grace_counts[gkey]
                g_idx = grace_seen[gkey]
                grace_seen[gkey] += 1
                steps_before = g_total - g_idx
                # Play grace notes sequentially 50ms apart leading cleanly into the beat
                onset_sec = max(0.0, onset_sec - steps_before * 0.050)
                grace_onset_ql = max(0.0, onset - steps_before * 0.040)
                dur_ql_eff = 0.035
                end_ql = grace_onset_ql + dur_ql_eff
                end_sec = onset_sec + 0.055
                dur_sec = 0.055
            else:
                dur_ql_eff = dur_ql
                end_ql = onset + dur_ql
                end_sec = _offset_to_seconds(end_ql, tempo_segments)
                dur_sec = max(1e-3, end_sec - onset_sec)
            # Check for explicit <arpeggiate/> and ornament/articulation marks
            exprs = list(getattr(n, "expressions", None) or [])
            artics = list(getattr(n, "articulations", None) or [])
            has_arp = any(isinstance(ex, m21.expressions.ArpeggioMark) for ex in exprs)
            has_trill = any(isinstance(ex, m21.expressions.Trill) for ex in exprs)
            has_mordent = any(
                isinstance(ex, (m21.expressions.Mordent, m21.expressions.InvertedMordent))
                for ex in exprs
            )
            artic_name: Optional[str] = None
            dur_scale = 1.0
            vel_boost = 0
            for ar in artics:
                if isinstance(ar, m21.articulations.Staccatissimo):
                    artic_name = "staccatissimo"
                    dur_scale = min(dur_scale, 0.32)
                elif isinstance(ar, m21.articulations.Staccato):
                    artic_name = "staccato"
                    dur_scale = min(dur_scale, 0.48)
                elif isinstance(ar, m21.articulations.Tenuto):
                    artic_name = "tenuto"
                    dur_scale = max(dur_scale, 0.96)
                elif isinstance(ar, (m21.articulations.Accent, m21.articulations.StrongAccent)):
                    artic_name = artic_name or "accent"
                    vel_boost = max(vel_boost, 16)
            if not is_grace and dur_scale != 1.0:
                dur_sec = max(0.055, dur_sec * dur_scale)
                dur_ql_eff = max(0.06, dur_ql_eff * dur_scale)
            # dynamic lookup (with hairpin crescendo/diminuendo interpolation + accents)
            if n.volume.velocity is not None:
                base_velocity = int(n.volume.velocity)
            else:
                base_velocity = _get_velocity_at_offset(onset, vel_map, wedges=wedges)
            base_velocity = int(max(16, min(127, base_velocity + vel_boost)))
            # expand chords to individual NoteInfo rows
            if isinstance(n, m21.chord.Chord):
                voice = getattr(n, "voice", None)
                chord_notes = list(n.notes)
                for j, cn in enumerate(chord_notes):
                    midi = int(cn.pitch.midi)
                    if not (21 <= midi <= 108):
                        continue
                    staff = _infer_staff(cn, midi, part_staff=part_staff)
                    tie_key = (p_idx, staff, midi)
                    if not _is_attack(cn):
                        _extend_tied_note(active_ties, tie_key, end_ql, end_sec)
                        if getattr(cn, "tie", None) is not None and cn.tie.type == "stop":
                            active_ties.pop(tie_key, None)
                        continue
                    ni = NoteInfo(
                        pitch_midi=midi,
                        onset=grace_onset_ql,
                        onset_sec=onset_sec,
                        duration=dur_ql_eff,
                        duration_sec=dur_sec,
                        velocity=base_velocity,
                        staff=staff,
                        voice=str(voice) if voice else None,
                        measure=measure_num,
                        part_idx=p_idx,
                        note_id=f"p{p_idx}_o{onset:.3f}_c{j}",
                        is_grace=is_grace,
                        arpeggiate=has_arp,
                        articulation=artic_name,
                    )
                    note_infos.append(ni)
                    if getattr(cn, "tie", None) is not None and cn.tie.type == "start":
                        active_ties[tie_key] = ni
            else:
                midi = int(n.pitch.midi)
                if not (21 <= midi <= 108):
                    continue
                staff = _infer_staff(n, midi, part_staff=part_staff)
                tie_key = (p_idx, staff, midi)
                if not _is_attack(n):
                    _extend_tied_note(active_ties, tie_key, end_ql, end_sec)
                    if getattr(n, "tie", None) is not None and n.tie.type == "stop":
                        active_ties.pop(tie_key, None)
                    continue
                voice = getattr(n, "voice", None)
                ni = NoteInfo(
                    pitch_midi=midi,
                    onset=grace_onset_ql,
                    onset_sec=onset_sec,
                    duration=dur_ql_eff,
                    duration_sec=dur_sec,
                    velocity=base_velocity,
                    staff=staff,
                    voice=str(voice) if voice else None,
                    measure=measure_num,
                    part_idx=p_idx,
                    note_id=f"p{p_idx}_o{onset:.3f}_n",
                    is_grace=is_grace,
                    arpeggiate=has_arp,
                    articulation=artic_name,
                )
                note_infos.append(ni)
                # Expand explicit trills/mordents on sustained single notes into key-aware turns
                if (has_trill or has_mordent) and not is_grace and dur_sec >= 0.32 and midi + 1 <= 108:
                    step_sec = 0.095
                    n_turns = 2 if has_mordent else min(4, max(2, int(dur_sec / step_sec)))
                    ni.duration_sec = step_sec * 0.9
                    ni.duration = max(0.04, dur_ql_eff / n_turns)
                    upper = _diatonic_upper_neighbor(midi, onset, ks_map)
                    for tk in range(1, n_turns):
                        tp = upper if (tk % 2 == 1) else midi
                        t_off_sec = onset_sec + tk * step_sec
                        t_off_ql = grace_onset_ql + tk * (dur_ql_eff / n_turns)
                        note_infos.append(
                            NoteInfo(
                                pitch_midi=tp,
                                onset=t_off_ql,
                                onset_sec=t_off_sec,
                                duration=max(0.04, dur_ql_eff / n_turns),
                                duration_sec=step_sec * 0.9,
                                velocity=max(24, base_velocity - 6),
                                staff=staff,
                                voice=str(voice) if voice else None,
                                measure=measure_num,
                                part_idx=p_idx,
                                note_id=f"p{p_idx}_o{onset:.3f}_orn{tk}",
                                is_grace=False,
                                arpeggiate=False,
                                articulation="ornament",
                            )
                        )
                if getattr(n, "tie", None) is not None and n.tie.type == "start":
                    active_ties[tie_key] = ni

    _redistribute_shared_staff(note_infos)
    note_infos.sort(key=lambda x: (x.onset, x.staff, x.pitch_midi))
    return note_infos

def notes_to_events(note_infos: List[NoteInfo], onset_eps: float = 1e-6) -> List[Event]:
    ''' 
    groups NoteInfo entries into attack events by (onset, staff); tracks held pitches for polyphony
    '''
    buckets: Dict[Tuple[float, int], List[NoteInfo]] = defaultdict(list)
    def quantize(t: float) -> float:
        return round(t / onset_eps) * onset_eps if onset_eps > 0 else t
    for ni in note_infos:
        key = (quantize(ni.onset), ni.staff)
        buckets[key].append(ni)

    sorted_keys = sorted(buckets.keys())
    events: List[Event] = []

    # track active notes: format - {staff_id: [(pitch, end_time_symbolic), ... ]}
    active_notes: Dict[int, List[Tuple[int, float]]] = {1: [], 2: []}
    for (onset, staff) in sorted_keys:
        raw_notes = buckets[(onset, staff)]
        # Deduplicate unison attacks in the same staff (keep longest duration)
        by_pitch: Dict[int, NoteInfo] = {}
        for ni in raw_notes:
            prev = by_pitch.get(ni.pitch_midi)
            if prev is None or ni.duration > prev.duration:
                by_pitch[ni.pitch_midi] = ni
        current_notes = [by_pitch[p] for p in sorted(by_pitch.keys())]
        # clean up notes that ended before this onset; ignoring legato for now, if endtime< onset then finger is free
        active_notes[staff] = [
            (p, end) for (p, end) in active_notes[staff]
            if end > onset + onset_eps
        ]

        attacking_pitches = [x.pitch_midi for x in current_notes]
        held_pitches = sorted({p for (p, end) in active_notes[staff] if p not in by_pitch})
        note_dicts = [asdict(n) for n in current_notes]
        # Polyphonic melody voicing: subtly bring out top RH melody voice over inner voices
        if staff == 1 and len(note_dicts) >= 2:
            top_p = max(attacking_pitches)
            for nd in note_dicts:
                v = int(nd.get("velocity", 64))
                if int(nd["pitch_midi"]) == top_p:
                    nd["velocity"] = min(127, v + 12)
                else:
                    nd["velocity"] = max(24, v - 6)
        events.append(Event(
            onset=onset,
            onset_sec=current_notes[0].onset_sec,
            staff=staff,
            event_type="note" if len(attacking_pitches) == 1 else "chord",
            pitches=attacking_pitches,
            held_pitches=held_pitches,
            notes=note_dicts,
            arpeggiate=any(x.arpeggiate for x in current_notes),
        ))

        for n in current_notes:
            active_notes[staff].append((n.pitch_midi, n.onset + n.duration))

    events.sort(key=lambda e: (e.onset, e.staff))
    return events
    
def parse_score(path: str) -> m21.stream.Score:
    """Parse MusicXML (`.mxl`, `.musicxml`, `.xml`) or Standard MIDI (`.mid`, `.midi`).

    MIDI is read unquantized (music21's default post-quantization snaps performed onsets to a
    rhythmic grid, shifting notes by up to ~0.3 s while pedal times come from raw ticks), and the
    notes of each performed chord are then gathered onto one onset
    (`_cluster_performed_chord_onsets`).
    """
    path = resolve_repo_path(path)
    is_midi = path.lower().endswith((".mid", ".midi"))
    if is_midi:
        # forceSource: music21's parse cache does not key on `quantizePost`, so a cached parse can
        # silently return differently timed notes (observed: a stale cache at half tempo).
        parsed = m21.converter.parse(path, quantizePost=False, forceSource=True)
    else:
        parsed = m21.converter.parse(path)
    if isinstance(parsed, m21.stream.Score):
        sc = parsed
    else:
        sc = m21.stream.Score()
        sc.insert(0.0, parsed)
    if is_midi:
        _cluster_performed_chord_onsets(sc)
    return sc


MIDI_CHORD_WINDOW_SEC = 0.035


def _cluster_performed_chord_onsets(score: m21.stream.Score, window_sec: float = MIDI_CHORD_WINDOW_SEC) -> int:
    """Snap near-simultaneous attacks of performed MIDI onto one chord onset.

    Human pianists spread the notes of a chord over ~5-30 ms. Unquantized, each spread note would
    become its own event, which the planner must play as a sequence of separate clusters. Within
    each part, notes starting within `window_sec` of a cluster's first attack are moved to that
    attack (their release time is kept). Returns the number of notes moved.
    """
    tempo = _build_tempo_map(score)
    moved = 0
    for part in score.parts:
        elems = []
        for el in part.recurse().notes:
            try:
                off = float(el.getOffsetInHierarchy(part))
            except Exception:
                continue
            elems.append((_offset_to_seconds(off, tempo), off, el))
        elems.sort(key=lambda x: (x[0], x[1]))
        start_sec, start_off = None, None
        for sec, off, el in elems:
            if start_sec is None or sec - start_sec > window_sec:
                start_sec, start_off = sec, off
                continue
            delta = off - start_off
            site = el.activeSite
            if delta <= 0.0 or site is None:
                continue
            local = float(el.offset) - delta
            if local < 0.0:
                continue  # cluster start lies in an earlier measure; leave this note alone
            site.setElementOffset(el, local)
            el.duration.quarterLength = float(el.duration.quarterLength) + delta
            moved += 1
    return moved


def musicxml_to_events_json(musicxml_path: str, out_json_path: str) -> None:
    score = parse_score(musicxml_path)
    print(f"Parsing: {musicxml_path}")
    note_table = extract_note_table(score)
    events = notes_to_events(note_table)

    payload = {
        "source": musicxml_path,
        "num_notes": len(note_table),
        "num_events": len(events),
        "events": [asdict(e) for e in events],
    }

    with open(out_json_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_json_path} with {len(events)} events.")

def debug_print_events(events: List[Event], k: int = 20) -> None:
    for e in events[:k]:
        print(f"onset={e.onset:.3f} staff={e.staff} type={e.event_type} pitches={e.pitches} "
              f"measures={[n.get('measure') for n in e.notes]}")

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--infile", required=True, help="Path to .musicxml or .mxl")
    parser.add_argument("--outjson", required=True, help="Output JSON path")
    parser.add_argument("--print_k", type=int, default=20, help="Print first k events")
    args = parser.parse_args()

    score = parse_score(args.infile)
    note_table = extract_note_table(score)
    events = notes_to_events(note_table)

    debug_print_events(events, k=args.print_k)

    payload = {
        "source": args.infile,
        "num_notes": len(note_table),
        "num_events": len(events),
        "events": [asdict(e) for e in events],
    }

    with open(args.outjson, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Wrote {args.outjson} with {len(events)} events.")
