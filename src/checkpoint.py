"""Safe checkpoint loading.

Checkpoints may come from `robopianist download-assets --release-url <any URL>`, so they are
loaded with `torch.load(weights_only=True)`, which refuses arbitrary pickled code. The only
non-tensor objects our checkpoints contain are numpy arrays/scalars (normalization statistics)
and plain dicts/lists, so exactly the numpy reconstruction globals are allow-listed.
"""

from __future__ import annotations

from typing import Any, List

import numpy as np


def _numpy_safe_globals() -> List[Any]:
    allowed: List[Any] = [np.ndarray, np.dtype]
    for mod_name in ("numpy._core.multiarray", "numpy.core.multiarray"):
        try:
            mod = __import__(mod_name, fromlist=["_reconstruct"])
        except ImportError:
            continue
        for name in ("_reconstruct", "scalar"):  # arrays and numpy scalars (np.float64(...))
            fn = getattr(mod, name, None)
            if fn is not None and fn not in allowed:
                allowed.append(fn)
    dtypes = getattr(np, "dtypes", None)  # numpy >= 1.25: concrete dtype classes
    if dtypes is not None:
        allowed.extend(
            getattr(dtypes, n) for n in dir(dtypes) if n.endswith("DType") and isinstance(getattr(dtypes, n), type)
        )
    return allowed


def safe_torch_load(path: str, map_location: str = "cpu") -> Any:
    """`torch.load` with `weights_only=True`, allowing only the numpy types our checkpoints use."""
    import torch

    torch.serialization.add_safe_globals(_numpy_safe_globals())
    return torch.load(path, map_location=map_location, weights_only=True)
