"""Repository-relative path resolution.

Scores, scenes and default outputs are referenced by repo-relative paths (e.g.
`data/raw/...`) so that datasets and result JSONs stay portable. `resolve_repo_path`
lets those paths work no matter which directory the `robopianist` CLI is run from.
"""

from __future__ import annotations

import os

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))


def resolve_repo_path(path: str) -> str:
    """Return `path` if it exists as given, else the same relative path under the repo root."""
    if not path or os.path.isabs(path) or os.path.exists(path):
        return path
    candidate = os.path.join(REPO_ROOT, path)
    return candidate if os.path.exists(candidate) else path
