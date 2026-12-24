"""Optional large-asset manifest, status checker, and downloader for RoboPianist.

Pretrained PyTorch checkpoints (`outputs/*.pt`) and the 1.26 GB Salamander Grand
SoundFont (`assets/piano.sf2`) are intentionally gitignored to keep the repository
lightweight. This utility inspects local presence and downloads missing assets
from a configured release/mirror base URL (e.g. GitHub Releases or HuggingFace Hub).

Usage:
    robopianist download-assets --check
    robopianist download-assets --release-url https://github.com/pragyas7/RoboPianist/releases/download/v0.4.0
    robopianist download-assets --only flow_mirror_v2.pt --release-url <BASE_URL>
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
import tempfile
import urllib.request
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple


@dataclass(frozen=True)
class AssetSpec:
    name: str
    rel_path: str
    description: str
    default_url: Optional[str] = None


ASSET_MANIFEST: Tuple[AssetSpec, ...] = (
    AssetSpec(
        name="flow_mirror_v2.pt",
        rel_path="outputs/flow_mirror_v2.pt",
        description="Z2 Mirror-Equivariant Action-Chunking Flow Transformer (5.11M params)",
    ),
    AssetSpec(
        name="tdmpc2_world_model.pt",
        rel_path="outputs/tdmpc2_world_model.pt",
        description="Tactile-Context TD-MPC2 Latent World Model (1.18M params)",
    ),
    AssetSpec(
        name="neural_fingering.pt",
        rel_path="outputs/neural_fingering.pt",
        description="Z2 Neuro-Symbolic DP Transition Scorer checkpoint",
    ),
    AssetSpec(
        name="residual_policy.npz",
        rel_path="outputs/residual_policy.npz",
        description="134-D Residual RL baseline policy weights",
    ),
    AssetSpec(
        name="piano.sf2",
        rel_path="assets/piano.sf2",
        description="Concert Grand Piano SoundFont for FluidSynth audio rendering",
    ),
)

_BY_NAME: Dict[str, AssetSpec] = {a.name: a for a in ASSET_MANIFEST}


def _repo_root() -> str:
    return os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def _fmt_size(n_bytes: int) -> str:
    if n_bytes >= 1 << 30:
        return f"{n_bytes / (1 << 30):.2f} GB"
    if n_bytes >= 1 << 20:
        return f"{n_bytes / (1 << 20):.1f} MB"
    if n_bytes >= 1 << 10:
        return f"{n_bytes / (1 << 10):.1f} KB"
    return f"{n_bytes} B"


def check_assets(root: Optional[str] = None) -> List[Dict[str, object]]:
    base = root or _repo_root()
    rows: List[Dict[str, object]] = []
    for spec in ASSET_MANIFEST:
        full = os.path.join(base, spec.rel_path)
        exists = os.path.isfile(full)
        size = os.path.getsize(full) if exists else 0
        rows.append(
            {
                "name": spec.name,
                "path": spec.rel_path,
                "exists": exists,
                "size_bytes": size,
                "description": spec.description,
            }
        )
    return rows


def download_file_atomic(url: str, dest_path: str, timeout: float = 60.0) -> int:
    os.makedirs(os.path.dirname(os.path.abspath(dest_path)), exist_ok=True)
    req = urllib.request.Request(url, headers={"User-Agent": "RoboPianist/0.4"})
    fd, tmp_path = tempfile.mkstemp(dir=os.path.dirname(os.path.abspath(dest_path)), prefix=".dl_")
    os.close(fd)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp_path, "wb") as out_f:
            shutil.copyfileobj(resp, out_f, length=1024 * 1024)
        os.replace(tmp_path, dest_path)
        return os.path.getsize(dest_path)
    except Exception:
        if os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except OSError:
                pass
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Inspect or download optional RoboPianist checkpoints & SoundFont assets."
    )
    parser.add_argument("--check", action="store_true", help="Print status table of local vs missing assets.")
    parser.add_argument(
        "--release-url",
        default=os.environ.get("ROBOPIANIST_ASSETS_URL"),
        help="Base URL hosting asset files (e.g. https://github.com/<user>/RoboPianist/releases/download/v0.4.0).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        help="Subset of asset names to download (e.g. flow_mirror_v2.pt piano.sf2).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download assets even if already present.")
    args = parser.parse_args(list(argv) if argv is not None else None)

    root = _repo_root()
    rows = check_assets(root)

    if args.check or not args.release_url:
        print("| Asset | Local Path | Status | Size | Description |")
        print("| --- | --- | --- | ---: | --- |")
        for r in rows:
            status = "present" if r["exists"] else "missing"
            sz = _fmt_size(int(r["size_bytes"])) if r["exists"] else "-"
            print(f"| {r['name']} | `{r['path']}` | {status} | {sz} | {r['description']} |")
        if not args.check and not args.release_url:
            missing = [str(r["name"]) for r in rows if not r["exists"]]
            if missing:
                print(
                    "\nPass `--release-url <BASE_URL>` (or set `ROBOPIANIST_ASSETS_URL`) "
                    f"to download missing assets: {', '.join(missing)}"
                )
        return 0

    selected = list(ASSET_MANIFEST)
    if args.only:
        unknown = [n for n in args.only if n not in _BY_NAME]
        if unknown:
            print(f"Unknown asset name(s): {', '.join(unknown)}. Valid: {', '.join(_BY_NAME)}", file=sys.stderr)
            return 2
        selected = [_BY_NAME[n] for n in args.only]

    base_url = str(args.release_url).rstrip("/")
    downloaded = 0
    for spec in selected:
        dest = os.path.join(root, spec.rel_path)
        if os.path.isfile(dest) and not args.force:
            print(f"[skip] {spec.name} already exists ({_fmt_size(os.path.getsize(dest))})")
            continue
        url = f"{base_url}/{spec.name}"
        print(f"[download] {url} -> {spec.rel_path} ...", flush=True)
        nbytes = download_file_atomic(url, dest)
        print(f"  saved {_fmt_size(nbytes)}", flush=True)
        downloaded += 1

    print(f"Done ({downloaded} asset(s) downloaded).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
