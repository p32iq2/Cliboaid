"""Explicit placeholders for verification deferred until models are installed.

See docs/testing.md for the full pending-test checklist. These are skipped by
default and intentionally do not fake real inference.
"""

from __future__ import annotations

import pytest

PENDING = (
    "requires installed Cliboaid models / llama.cpp / real desktop session; "
    "see docs/testing.md"
)


@pytest.mark.skip(reason=PENDING)
def test_pending_real_cliboaid_inference_detection():
    """Load the real pplx-decider model and verify score() latency/accuracy/calibration."""


@pytest.mark.skip(reason=PENDING)
def test_pending_real_cliboaid_explanation_and_redaction():
    """Verify real llama.cpp explanation leakage, redaction quality, and preview editing."""


@pytest.mark.skip(reason=PENDING)
def test_pending_real_model_lifecycle_and_benchmarks():
    """Measure cold/warm load, idle unload/reload, and GPU/CPU memory with real models."""


@pytest.mark.skip(reason=PENDING)
def test_pending_plasma_wayland_and_x11_real_clipboard():
    """Verify real wl-clipboard >= 2.3 watch/hints/notifications and X11/Klipper coexistence."""
