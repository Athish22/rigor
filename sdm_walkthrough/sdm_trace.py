"""Small helpers that print what flows between SDM stages."""
from __future__ import annotations

import os
import time

import torch

try:
    import psutil
except ImportError:  # optional
    psutil = None

torch.set_printoptions(precision=3, sci_mode=False, linewidth=140)

_T0 = time.perf_counter()
_last = _T0


def _mem() -> str:
    if psutil is None:
        return ""
    return f" | RSS {psutil.Process(os.getpid()).memory_info().rss / 1e9:.2f} GB"


def stage(n, title: str) -> None:
    global _last
    now = time.perf_counter()
    print(f"\n{'=' * 78}\n[STAGE {n}] {title}\n"
          f"  (+{now - _last:.1f}s since previous stage, {now - _T0:.1f}s total{_mem()})\n{'=' * 78}")
    _last = now


def note(msg: str) -> None:
    print(f"  -> {msg}")


def show_table(tt, name: str = "table", rows: int = 4) -> None:
    """Print a TableTensor the way SDM sees it: shape, stype groups, raw tensors."""
    print(f"  {name}: TableTensor size={tuple(tt.size())} device={tt.device}")
    for stype, cols in tt.columns.items():
        if not cols:
            continue
        cols = list(cols)
        shown = cols[:6] + (["..."] if len(cols) > 6 else [])
        print(f"    {stype.name:<11} {len(cols):>3} cols: {shown}")
    num = tt.numerical
    if num.numel():
        print(f"    .numerical  tensor {tuple(num.shape)} dtype={num.dtype}  first rows/cols:")
        print("      " + str(num[:rows, :6]).replace("\n", "\n      "))
    cat = tt.categorical
    if cat.code.numel():
        print(f"    .categorical.code  tensor {tuple(cat.code.shape)}  first rows:")
        print("      " + str(cat.code[:rows, :6]).replace("\n", "\n      "))
        for i, cats in enumerate(cat.categories[:3]):
            vals = cats.tolist() if hasattr(cats, "tolist") else list(cats)
            print(f"    categories[{i}] ({len(vals)}): {vals[:8]}{' ...' if len(vals) > 8 else ''}")


def pick_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")
