"""Interactive Web Demo for RoboPianist.

Drop any MusicXML (`.mxl`, `.musicxml`), Standard MIDI (`.mid`), or Layer C plan `.json`
score—or pick a built-in conservatory piece—to automatically run:
  1. Expressive score parsing, bimanual hand-sharing & Viterbi DP fingering
  2. Full-gravity MuJoCo simulation (Gantry Shadow Hands or 62-DOF Dual-Arm Robot)
  3. Concert-grand FluidSynth/physical-modeling stereo audio + H.264 `.mp4` HUD video
  4. Official 20 Hz Frame F1, physical CC64 pedal F1, ±50ms Onset F1 & fingering report

Backends:
  - `gradio`: launches a HuggingFace Spaces-ready Gradio Blocks app if `gradio` is installed.
  - `http`: zero-dependency built-in Python web server + modern dark UI (works out of the box!).

Usage:
    robopianist demo
    robopianist demo --port 7860 --backend http
"""

from __future__ import annotations

import argparse
import html
import json
import math
import mimetypes
import os
import re
import sys
import tempfile
import time
import urllib.parse
import uuid
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Dict, List, Optional, Tuple

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))

from scripts.render_video import render_plan_video
from src.paths import resolve_repo_path


BUILTIN_EXAMPLES: List[Tuple[str, str]] = [
    ("Bach Minuet in G (BWV Anh. 114)", "data/raw/bach-minuet-in-g-major-bwv-anh-114.mxl"),
    ("RoboPianist Official: Twinkle (Rousseau)", "data/raw/repertoire/robopianist_twinkle_rousseau.mid"),
    ("RoboPianist Official: Nocturne Op. 9/2", "data/raw/repertoire/robopianist_nocturne_rousseau.mid"),
    ("Bach WTC I Prelude No. 1 (BWV 846)", "data/raw/repertoire/bach_wtc_prelude1_bwv846.mxl"),
    ("Mozart Sonata in C (K. 545, mvt 1)", "data/raw/repertoire/mozart_sonata_k545_mvt1.mxl"),
    ("Beethoven Fur Elise (WoO 59)", "data/raw/repertoire/beethoven_fur_elise.mxl"),
    ("Chopin Revolutionary Etude (Op. 10/12)", "data/raw/chopin-etude-op10-no12-in-c-minor-revolutionary.mxl"),
]


def available_examples() -> List[Dict[str, str]]:
    """Return built-in conservatory scores present on disk."""
    out = []
    for idx, (label, path) in enumerate(BUILTIN_EXAMPLES):
        path = resolve_repo_path(path)
        if os.path.exists(path):
            out.append({"id": str(idx), "label": label, "path": path})
    return out


VALID_HANDS = ("both", "right", "left")
VALID_POLICIES = ("nominal", "flow")
MIN_CLIP_SEC = 2.0
MAX_CLIP_SEC = 45.0
DEFAULT_CLIP_SEC = 10.0
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def _clamp_clip_seconds(value: Any) -> float:
    """Parse a requested clip length; blank, non-finite or non-numeric values give the default."""
    try:
        sec = float(value)
    except (TypeError, ValueError):
        return DEFAULT_CLIP_SEC
    if not math.isfinite(sec):
        return DEFAULT_CLIP_SEC
    return float(min(MAX_CLIP_SEC, max(MIN_CLIP_SEC, sec)))


def run_concert_demo(
    score_path: str,
    hands: str = "both",
    dual_arm: bool = False,
    hinged: bool = False,
    policy: str = "nominal",
    neural_fingering: bool = False,
    max_seconds: float = 10.0,
    fps: int = 24,
    width: int = 800,
    height: int = 450,
    out_dir: Optional[str] = None,
) -> Dict[str, Any]:
    """Run end-to-end score -> fingering -> MuJoCo -> synced video + official 20 Hz F1 metrics.

    `max_seconds` is clamped to [MIN_CLIP_SEC, MAX_CLIP_SEC]: every frame is held in memory,
    so an unbounded clip from an untrusted request could exhaust RAM.
    """
    if not os.path.exists(score_path):
        raise FileNotFoundError(f"Score file not found: {score_path}")
    if hands not in VALID_HANDS:
        raise ValueError(f"hands must be one of {VALID_HANDS}, got {hands!r}")
    if policy not in VALID_POLICIES:
        raise ValueError(f"policy must be one of {VALID_POLICIES}, got {policy!r}")
    max_seconds = _clamp_clip_seconds(max_seconds)

    target_dir = out_dir or os.path.join("outputs", "demo_runs")
    os.makedirs(target_dir, exist_ok=True)
    run_id = uuid.uuid4().hex[:10]
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", os.path.splitext(os.path.basename(score_path))[0])[:36]
    out_video = os.path.join(target_dir, f"{safe_stem}_{run_id}.mp4")

    nf_ckpt = resolve_repo_path("outputs/neural_fingering.pt")
    flow_ckpt = resolve_repo_path("outputs/flow_mirror_v2.pt")
    nf_path = nf_ckpt if (neural_fingering and os.path.exists(nf_ckpt)) else None
    flow_path = flow_ckpt if (policy == "flow" and os.path.exists(flow_ckpt)) else None
    eff_policy = "flow" if flow_path else "nominal"

    t0 = time.perf_counter()
    res = render_plan_video(
        score_path,
        out_video,
        hands=hands,
        fps=int(fps),
        width=int(width),
        height=int(height),
        max_seconds=max_seconds,
        dual_arm=bool(dual_arm),
        hinged=bool(hinged),
        compute_metrics=True,
        neural_model=nf_path,
        policy=eff_policy,
        policy_path=flow_path,
    )
    wall = round(time.perf_counter() - t0, 2)
    metrics = dict(res.get("metrics") or {})
    metrics["wall_sec"] = wall
    metrics["score_name"] = os.path.basename(score_path)
    return {
        "run_id": run_id,
        "video": str(res["video"]),
        "wav": str(res["wav"]),
        "frame_png": str(res["frame_png"]),
        "metrics": metrics,
    }


def _format_metrics_markdown(metrics: Dict[str, Any]) -> str:
    return (
        f"### Performance Report — `{metrics.get('score_name', 'score')}`\n"
        f"- **Robot:** {metrics.get('robot_mode', 'Shadow Hands')}\n"
        f"- **Notes Hit:** **{metrics.get('matched', 0)}/{metrics.get('planned', 0)}** "
        f"({metrics.get('hit_pct', 0.0):.1f}%, strays: {metrics.get('strays', 0)}, omitted: {metrics.get('omitted', 0)})\n"
        f"- **Official 20 Hz Frame F1 (Finger):** **{metrics.get('frame_f1_20hz', 0.0):.3f}**\n"
        f"- **Physical CC64 Pedal 20 Hz F1:** **{metrics.get('pedal_f1_20hz', 0.0):.3f}**\n"
        f"- **Strict ±50ms Onset F1:** **{metrics.get('onset_f1_50ms', 0.0):.3f}**\n"
        f"- **Median Onset Latency:** {metrics.get('median_latency_ms', 0.0):.1f} ms | "
        f"**Fingering Legality:** {metrics.get('fingering_legal_pct', 100.0):.1f}% | "
        f"**Palm Collisions:** {metrics.get('hand_collisions', 0)}\n"
        f"- **Clip Duration:** {metrics.get('duration_sec', 0.0):.2f}s | **Render Wall Time:** {metrics.get('wall_sec', 0.0):.2f}s\n"
    )


def _render_html_page(examples: List[Dict[str, str]]) -> str:
    opts = "\n".join(
        f'<option value="{html.escape(ex["path"])}">{html.escape(ex["label"])}</option>'
        for ex in examples
    )
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width,initial-scale=1"/>
  <title>RoboPianist — Interactive MuJoCo Piano Studio</title>
  <style>
    :root {{ --bg: #0b1018; --card: #131c29; --border: #24344a; --accent: #ffd15c; --cyan: #5ec8ff; --text: #e6edf5; --muted: #98aec8; }}
    * {{ box-sizing: border-box; }}
    body {{ margin: 0; padding: 28px 20px 56px; background: var(--bg); color: var(--text);
           font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; }}
    .wrap {{ max-width: 1080px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; color: var(--accent); font-size: 1.9rem; }}
    p.sub {{ margin: 0 0 22px; color: var(--muted); line-height: 1.5; }}
    .grid {{ display: grid; grid-template-columns: 360px 1fr; gap: 20px; align-items: start; }}
    @media (max-width: 860px) {{ .grid {{ grid-template-columns: 1fr; }} }}
    .panel {{ background: var(--card); border: 1px solid var(--border); border-radius: 14px; padding: 20px; }}
    label {{ display: block; font-size: 0.85rem; color: var(--cyan); margin: 12px 0 6px; font-weight: 600; }}
    select, input[type=file], input[type=number] {{
      width: 100%; padding: 9px 11px; border-radius: 8px; border: 1px solid #2e425e;
      background: #0e1622; color: var(--text); font-size: 0.92rem;
    }}
    .row {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .check {{ display: flex; align-items: center; gap: 8px; margin-top: 14px; color: var(--text); font-size: 0.92rem; cursor: pointer; }}
    button {{
      margin-top: 18px; width: 100%; padding: 12px 16px; border: 0; border-radius: 10px;
      background: linear-gradient(135deg, #ffd15c, #ff9f43); color: #101620;
      font-weight: 700; font-size: 0.98rem; cursor: pointer;
    }}
    button:disabled {{ opacity: 0.55; cursor: wait; }}
    .status {{ margin-top: 12px; font-size: 0.86rem; color: var(--muted); min-height: 20px; }}
    video, img.preview {{ width: 100%; border-radius: 10px; background: #000; border: 1px solid var(--border); }}
    .kpis {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(135px, 1fr)); gap: 10px; margin-top: 14px; }}
    .kpi {{ background: #0e1622; border: 1px solid var(--border); border-radius: 10px; padding: 10px 12px; }}
    .kpi .lbl {{ font-size: 0.74rem; color: var(--muted); text-transform: uppercase; letter-spacing: 0.04em; }}
    .kpi .val {{ font-size: 1.25rem; font-weight: 700; color: var(--accent); margin-top: 3px; }}
    .empty {{ padding: 64px 20px; text-align: center; color: var(--muted); border: 1px dashed var(--border); border-radius: 10px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>RoboPianist — Interactive MuJoCo Piano Studio</h1>
    <p class="sub">
      Upload any MusicXML (<code>.mxl</code>, <code>.musicxml</code>) or MIDI (<code>.mid</code>) score—or pick a conservatory piece—to run bimanual Viterbi DP fingering, full-gravity MuJoCo physics (Gantry Shadow Hands or 62-DOF Dual-Arm Robot), Salamander Grand audio, and official 20 Hz F1 evaluation.
    </p>
    <div class="grid">
      <div class="panel">
        <label for="example">Built-in Conservatory Score</label>
        <select id="example">{opts}</select>

        <label for="file">Or Upload Your Own (.mxl / .musicxml / .mid / .json)</label>
        <input id="file" type="file" accept=".mxl,.musicxml,.xml,.mid,.midi,.json"/>

        <div class="row">
          <div>
            <label for="hands">Hands</label>
            <select id="hands">
              <option value="both" selected>Both Hands</option>
              <option value="right">Right Hand</option>
              <option value="left">Left Hand</option>
            </select>
          </div>
          <div>
            <label for="max_seconds">Clip Limit (sec)</label>
            <input id="max_seconds" type="number" min="2" max="45" step="1" value="10"/>
          </div>
        </div>

        <label class="check">
          <input id="dual_arm" type="checkbox"/>
          <span>Use True 62-DOF Dual 7-DOF Arm + Shadow Hand Robot</span>
        </label>
        <label class="check">
          <input id="hinged" type="checkbox"/>
          <span>Back-Pivoted Hinged Piano Keys</span>
        </label>
        <label class="check">
          <input id="use_flow" type="checkbox"/>
          <span>Use Z2 Flow Transformer v2 Policy (if checkpoint present)</span>
        </label>

        <button id="runBtn" onclick="runDemo()">Perform in MuJoCo &amp; Render Video</button>
        <div id="status" class="status">Ready.</div>
      </div>

      <div class="panel">
        <div id="stage" class="empty">
          Choose a piece on the left and click <strong>Perform in MuJoCo</strong> to generate a synced concert video + 20 Hz F1 telemetry.
        </div>
        <div id="kpis" class="kpis" style="display:none;"></div>
      </div>
    </div>
  </div>
<script>
async function runDemo() {{
  const btn = document.getElementById('runBtn');
  const status = document.getElementById('status');
  const fileEl = document.getElementById('file');
  const examplePath = document.getElementById('example').value;
  const hands = document.getElementById('hands').value;
  const maxSeconds = document.getElementById('max_seconds').value;
  const dualArm = document.getElementById('dual_arm').checked;
  const hinged = document.getElementById('hinged').checked;
  const policy = document.getElementById('use_flow').checked ? 'flow' : 'nominal';

  btn.disabled = true;
  status.textContent = 'Planning fingering, simulating MuJoCo physics & rendering video...';

  try {{
    let resp;
    if (fileEl.files.length > 0) {{
      const f = fileEl.files[0];
      const buf = await f.arrayBuffer();
      const qs = new URLSearchParams({{
        filename: f.name, hands, max_seconds: maxSeconds,
        dual_arm: dualArm ? '1' : '0', hinged: hinged ? '1' : '0', policy
      }});
      resp = await fetch('/api/run_upload?' + qs.toString(), {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/octet-stream' }},
        body: buf
      }});
    }} else {{
      resp = await fetch('/api/run_example', {{
        method: 'POST',
        headers: {{ 'Content-Type': 'application/json' }},
        body: JSON.stringify({{
          path: examplePath, hands, max_seconds: parseFloat(maxSeconds),
          dual_arm: dualArm, hinged, policy
        }})
      }});
    }}
    const data = await resp.json();
    if (!resp.ok || data.error) throw new Error(data.error || 'Simulation failed');

    const stage = document.getElementById('stage');
    stage.className = '';
    if (data.video_url.endsWith('.mp4')) {{
      stage.innerHTML = `<video controls autoplay playsinline src="${{data.video_url}}" poster="${{data.frame_url}}"></video>`;
    }} else {{
      stage.innerHTML = `<img class="preview" src="${{data.video_url}}"/><audio controls autoplay src="${{data.wav_url}}" style="width:100%;margin-top:8px;"></audio>`;
    }}

    const m = data.metrics;
    const kpis = document.getElementById('kpis');
    kpis.style.display = 'grid';
    kpis.innerHTML = `
      <div class="kpi"><div class="lbl">Notes Hit</div><div class="val">${{m.matched}}/${{m.planned}} (${{m.hit_pct}}%)</div></div>
      <div class="kpi"><div class="lbl">20 Hz F1 (Finger)</div><div class="val">${{m.frame_f1_20hz.toFixed(3)}}</div></div>
      <div class="kpi"><div class="lbl">CC64 Pedal F1</div><div class="val">${{m.pedal_f1_20hz.toFixed(3)}}</div></div>
      <div class="kpi"><div class="lbl">&plusmn;50ms Onset F1</div><div class="val">${{m.onset_f1_50ms.toFixed(3)}}</div></div>
      <div class="kpi"><div class="lbl">Strays / Collisions</div><div class="val">${{m.strays}} / ${{m.hand_collisions}}</div></div>
      <div class="kpi"><div class="lbl">Median Latency</div><div class="val">${{m.median_latency_ms}} ms</div></div>
    `;
    status.textContent = `Done in ${{m.wall_sec}}s (${{m.robot_mode}}).`;
  }} catch (err) {{
    status.textContent = 'Error: ' + err.message;
  }} finally {{
    btn.disabled = false;
  }}
}}
</script>
</body>
</html>
"""


def launch_http_demo(host: str = "127.0.0.1", port: int = 7860, out_dir: str = "outputs/demo_runs") -> None:
    os.makedirs(out_dir, exist_ok=True)
    examples = available_examples()
    page_bytes = _render_html_page(examples).encode("utf-8")
    abs_out = os.path.abspath(out_dir)

    class DemoHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            print(f"[demo] {self.address_string()} - {fmt % args}")

        def _send_json(self, payload: Dict[str, Any], status: int = 200) -> None:
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path in ("/", "/index.html"):
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(page_bytes)))
                self.end_headers()
                self.wfile.write(page_bytes)
                return

            if parsed.path.startswith("/media/"):
                rel = os.path.basename(urllib.parse.unquote(parsed.path[len("/media/"):]))
                fpath = os.path.abspath(os.path.join(abs_out, rel))
                if not fpath.startswith(abs_out) or not os.path.isfile(fpath):
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                ctype = mimetypes.guess_type(fpath)[0] or "application/octet-stream"
                with open(fpath, "rb") as fh:
                    blob = fh.read()
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(blob)))
                self.end_headers()
                self.wfile.write(blob)
                return

            self.send_error(HTTPStatus.NOT_FOUND)

        def _reject_request(self, path: str) -> Optional[Tuple[int, str]]:
            """Refuse cross-site and oversized requests before reading the body.

            Browsers send any site's "simple" POSTs (text/plain, no preflight) to localhost, so
            the server requires the exact content type its own page sends and a same-host Origin.
            """
            expected = {"/api/run_example": "application/json", "/api/run_upload": "application/octet-stream"}
            if path not in expected:
                return HTTPStatus.NOT_FOUND, "Not found"
            ctype = (self.headers.get("Content-Type") or "").split(";")[0].strip().lower()
            if ctype != expected[path]:
                return HTTPStatus.UNSUPPORTED_MEDIA_TYPE, f"Content-Type must be {expected[path]}"
            origin = self.headers.get("Origin")
            if origin is not None:
                host = (self.headers.get("Host") or "").lower()
                if urllib.parse.urlparse(origin).netloc.lower() != host:
                    return HTTPStatus.FORBIDDEN, "Cross-origin requests are not allowed"
            try:
                clen = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                return HTTPStatus.BAD_REQUEST, "Invalid Content-Length"
            if clen < 0 or clen > MAX_UPLOAD_BYTES:
                return HTTPStatus.REQUEST_ENTITY_TOO_LARGE, f"Body must be at most {MAX_UPLOAD_BYTES} bytes"
            return None

        def do_POST(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            rejected = self._reject_request(parsed.path)
            if rejected is not None:
                status, msg = rejected
                self._send_json({"error": msg}, status=int(status))
                return
            clen = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(clen) if clen > 0 else b""

            try:
                if parsed.path == "/api/run_example":
                    req = json.loads(body.decode("utf-8"))
                    score_path = str(req.get("path", ""))
                    allowed = {os.path.abspath(e["path"]) for e in examples}
                    if os.path.abspath(score_path) not in allowed:
                        self._send_json({"error": "Invalid example path"}, status=400)
                        return
                    res = run_concert_demo(
                        score_path,
                        hands=str(req.get("hands", "both")),
                        dual_arm=bool(req.get("dual_arm", False)),
                        hinged=bool(req.get("hinged", False)),
                        policy=str(req.get("policy", "nominal")),
                        max_seconds=req.get("max_seconds", DEFAULT_CLIP_SEC),
                        out_dir=abs_out,
                    )
                elif parsed.path == "/api/run_upload":
                    qs = urllib.parse.parse_qs(parsed.query)
                    fname = os.path.basename((qs.get("filename") or ["score.mxl"])[0])
                    ext = os.path.splitext(fname)[1].lower()
                    if ext not in (".mxl", ".musicxml", ".xml", ".mid", ".midi", ".json"):
                        self._send_json({"error": f"Unsupported score extension: {ext}"}, status=400)
                        return
                    hands = (qs.get("hands") or ["both"])[0]
                    dual_arm = (qs.get("dual_arm") or ["0"])[0] == "1"
                    hinged = (qs.get("hinged") or ["0"])[0] == "1"
                    policy = (qs.get("policy") or ["nominal"])[0]
                    max_sec = (qs.get("max_seconds") or [DEFAULT_CLIP_SEC])[0]
                    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tf:
                        tf.write(body)
                        tmp_score = tf.name
                    try:
                        res = run_concert_demo(
                            tmp_score,
                            hands=hands,
                            dual_arm=dual_arm,
                            hinged=hinged,
                            policy=policy,
                            max_seconds=max_sec,
                            out_dir=abs_out,
                        )
                        res["metrics"]["score_name"] = fname
                    finally:
                        if os.path.exists(tmp_score):
                            os.remove(tmp_score)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

                self._send_json(
                    {
                        "video_url": "/media/" + urllib.parse.quote(os.path.basename(res["video"])),
                        "wav_url": "/media/" + urllib.parse.quote(os.path.basename(res["wav"])),
                        "frame_url": "/media/" + urllib.parse.quote(os.path.basename(res["frame_png"])),
                        "metrics": res["metrics"],
                    }
                )
            except (ValueError, FileNotFoundError, RuntimeError) as exc:
                # Bad parameters, unparsable scores and "no notes to play" are client errors
                self._send_json({"error": str(exc)}, status=400)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)

    server = ThreadingHTTPServer((host, port), DemoHandler)
    print(f"[RoboPianist Studio] Listening on http://{host}:{port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def launch_gradio_demo(host: str = "127.0.0.1", port: int = 7860, share: bool = False) -> None:
    import gradio as gr  # type: ignore

    examples = available_examples()
    ex_map = {e["label"]: e["path"] for e in examples}

    def _run(upload_file, example_label, hands, dual_arm, max_seconds):
        score_path = upload_file if upload_file else ex_map.get(example_label)
        if not score_path:
            raise gr.Error("Please upload a score file or select a built-in piece.")
        res = run_concert_demo(
            score_path,
            hands=hands,
            dual_arm=dual_arm,
            max_seconds=max_seconds,
        )
        return res["video"], _format_metrics_markdown(res["metrics"])

    with gr.Blocks(title="RoboPianist — Interactive MuJoCo Piano Studio") as demo:
        gr.Markdown("# RoboPianist — Interactive MuJoCo Piano Studio")
        gr.Markdown(
            "Drop any `.mxl` / `.musicxml` / `.mid` score to run bimanual Viterbi DP fingering, "
            "full-gravity MuJoCo simulation (Gantry Shadow Hands or 62-DOF Dual-Arm Robot), "
            "Salamander Grand audio, and official 20 Hz F1 telemetry."
        )
        with gr.Row():
            with gr.Column(scale=1):
                example_dd = gr.Dropdown(
                    choices=list(ex_map.keys()),
                    value=list(ex_map.keys())[0] if ex_map else None,
                    label="Built-in Conservatory Score",
                )
                upload = gr.File(label="Or Upload Score (.mxl / .musicxml / .mid / .json)", type="filepath")
                hands = gr.Radio(["both", "right", "left"], value="both", label="Hands")
                dual_arm = gr.Checkbox(value=False, label="True 62-DOF Dual 7-DOF Arm + Shadow Hand Robot")
                max_sec = gr.Slider(3, 30, value=10, step=1, label="Clip Length Limit (seconds)")
                run_btn = gr.Button("Perform in MuJoCo & Render Video", variant="primary")
            with gr.Column(scale=2):
                video_out = gr.Video(label="Synced 3D MuJoCo Performance")
                report_out = gr.Markdown()

        run_btn.click(
            fn=_run,
            inputs=[upload, example_dd, hands, dual_arm, max_sec],
            outputs=[video_out, report_out],
        )

    demo.launch(server_name=host, server_port=port, share=share)


def main(argv: Optional[List[str]] = None) -> None:
    parser = argparse.ArgumentParser(description="Launch the RoboPianist interactive web demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7860)
    parser.add_argument("--backend", choices=("auto", "gradio", "http"), default="auto")
    parser.add_argument("--share", action="store_true", help="Enable public Gradio share link.")
    args = parser.parse_args(argv)

    use_gradio = False
    if args.backend in ("auto", "gradio"):
        try:
            import gradio  # noqa: F401
            use_gradio = True
        except ImportError:
            if args.backend == "gradio":
                raise RuntimeError("Gradio is not installed. Run `pip install -e '.[demo]'` or use `--backend http`.")
            use_gradio = False

    if use_gradio:
        launch_gradio_demo(host=args.host, port=args.port, share=args.share)
    else:
        launch_http_demo(host=args.host, port=args.port)


if __name__ == "__main__":
    main()
