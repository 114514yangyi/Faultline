#!/usr/bin/env python
"""Backwards-compatible alias for faultline.adapters.hf.HFAdapter.

The implementation moved into the package so the adapter layer is the only place that knows
about transformers; this shim keeps older commands working.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from faultline.adapters.hf import HFAdapter  # noqa: E402

LocalClient = HFAdapter

__all__ = ["LocalClient", "HFAdapter"]
