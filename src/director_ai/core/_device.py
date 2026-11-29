# SPDX-License-Identifier: Apache-2.0
# Commercial license available
# © Concepts 1996–2026 Miroslav Šotek. All rights reserved.
# © Code 2020–2026 Miroslav Šotek. All rights reserved.
# ORCID: 0009-0009-3560-0851
# Contact: www.anulum.li | protoscience@anulum.li
# Director-Class AI — Torch device selection helper

"""Pick a PyTorch device compatible with the installed PyTorch binary.

Use the installed binary's generic CUDA architecture floor to filter devices.

``torch.cuda.is_available()`` returns ``True`` for any CUDA GPU the
driver can see, including devices whose compute capability is below
the minimum supported by the installed PyTorch wheel. Running a
kernel on such a device yields
``torch.AcceleratorError: no kernel image is available for execution
on the device`` at the first forward pass, deep inside whatever
caller triggered the load. Mining rigs typically expose a GTX
10-series card (sm_61) alongside the main workhorse; current
PyTorch wheels drop sm_6x support and the scorer crashes.

:func:`select_torch_device` walks every visible CUDA device and
returns the first one whose ``(major, minor)`` capability meets
the lowest generic architecture reported by PyTorch. The CPU fallback
warns once about incompatible CUDA devices and about detected or configured
accelerators outside this selector's support boundary.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import warnings
from typing import Any

logger = logging.getLogger("DirectorAI.Device")

_warn_lock = threading.Lock()
_warned_unsupported: set[int | str] = set()


def _minimum_capability() -> tuple[int, int]:
    """Query PyTorch for its lowest supported compute capability.

    Only generic ``sm_`` entries describe the floor used for selection.
    Architecture-specific and family-specific targets do not define that
    floor. Builds without generic architecture metadata retain the
    ``(7, 0)`` fallback.
    """
    try:
        import torch

        arches = torch.cuda.get_arch_list()
    except (ImportError, AttributeError):
        return (7, 0)
    capabilities: list[tuple[int, int]] = []
    for arch in arches:
        match = re.fullmatch(r"sm_([1-9][0-9]*)([0-9])", arch)
        if match is not None:
            capabilities.append((int(match[1]), int(match[2])))
    return min(capabilities, default=(7, 0))


def _capability(device_index: int) -> tuple[int, int] | None:
    try:
        import torch

        cap = torch.cuda.get_device_capability(device_index)
    except Exception:  # pragma: no cover — defensive
        return None
    # ``get_device_capability`` returns a two-tuple of ints at
    # runtime but torch ships no strict stubs — and the unit
    # tests mock ``torch`` with ``MagicMock`` so ``cap`` can be
    # anything. Narrow defensively so the downstream
    # ``cap >= min_cap`` comparison never sees a non-tuple.
    if not (isinstance(cap, tuple) and len(cap) == 2):
        return None
    try:
        return (int(cap[0]), int(cap[1]))
    except (TypeError, ValueError):  # pragma: no cover — defensive
        return None


def _visible_device_count() -> int:
    try:
        import torch

        if not _cuda_available(torch):
            return 0
        return int(torch.cuda.device_count())
    except Exception:  # pragma: no cover — defensive
        return 0


def select_torch_device(preferred: str | None = None) -> str:
    """Return a PyTorch device string compatible with this binary.

    Honour ``DIRECTOR_FORCE_CPU=1`` regardless of what GPUs are
    visible — operators on noisy test environments appreciate a
    blunt override. Honour an explicit ``preferred`` argument
    (``"cpu"``, ``"cuda"``, ``"cuda:N"``) when possible; fall
    through to the capability walk otherwise.
    """
    if os.environ.get("DIRECTOR_FORCE_CPU", "").lower() in {"1", "true", "yes"}:
        return "cpu"
    if preferred is not None:
        lowered = preferred.lower()
        if lowered == "cpu":
            return "cpu"
        if lowered.startswith("cuda") and _cuda_usable_for(lowered):
            return preferred
        # Fall through to the available devices when the preference cannot
        # be used.
    count = _visible_device_count()
    if count:
        min_cap = _minimum_capability()
        for idx in range(count):
            cap = _capability(idx)
            if cap is not None and cap >= min_cap:
                return f"cuda:{idx}"
        _warn_once_unsupported(count, min_cap)
    _warn_non_cuda_fallback(preferred)
    return "cpu"


def release_torch_cuda() -> None:
    """Release cached CUDA memory after short-lived model workloads."""
    try:
        import gc

        gc.collect()
        import torch

        if _cuda_available(torch):
            torch.cuda.empty_cache()
    except Exception:  # pragma: no cover — best-effort cleanup
        return


def _cuda_usable_for(device: str) -> bool:
    try:
        import torch

        if not _cuda_available(torch):
            return False
        idx = int(device.split(":", 1)[1]) if ":" in device else 0
        if idx >= torch.cuda.device_count():
            return False
        raw = torch.cuda.get_device_capability(idx)
        if not (isinstance(raw, tuple) and len(raw) == 2):
            return False
        cap = (int(raw[0]), int(raw[1]))
        return cap >= _minimum_capability()
    except Exception:  # pragma: no cover — defensive
        return False


def _cuda_available(torch_mod: Any) -> bool:
    """Probe CUDA availability without surfacing noisy driver-init warnings."""
    with warnings.catch_warnings():
        warnings.filterwarnings(
            "ignore",
            message=r"CUDA initialization:.*",
            category=UserWarning,
        )
        return bool(torch_mod.cuda.is_available())


def _warn_once_unsupported(count: int, min_cap: tuple[int, int]) -> None:
    """Emit one log line per unique ``(count, min_cap)`` pair.

    Avoid ballooning stream output when many callers fall back to CPU.
    """
    key = hash((count, min_cap))
    with _warn_lock:
        if key in _warned_unsupported:
            return
        _warned_unsupported.add(key)
    logger.warning(
        "no CUDA device with capability >= sm_%d%d (%d visible) — "
        "running on CPU. Set DIRECTOR_FORCE_CPU=1 to silence this "
        "at startup.",
        min_cap[0],
        min_cap[1],
        count,
    )


def _non_cuda_hint(preferred: str | None) -> str | None:
    """Describe a non-CUDA accelerator signalled by the caller or PyTorch."""
    requested = (preferred or "").partition(":")[0].lower()
    if requested in {"mps", "xpu", "xla", "tpu"}:
        return f"Requested {requested.upper()} accelerator"
    if os.environ.get("PJRT_DEVICE", "").strip().upper() not in {"", "CPU"}:
        return "Configured XLA accelerator"

    try:
        import torch

        accelerator = torch.accelerator.current_accelerator()
        if (
            accelerator is not None
            and accelerator.type not in {"cpu", "cuda"}
            and torch.accelerator.is_available()
        ):
            return f"Available {accelerator.type.upper()} accelerator"
    except Exception:
        # Optional diagnostics must preserve the CPU fallback if a provider fails.
        return None
    return None


def _warn_non_cuda_fallback(preferred: str | None) -> None:
    """Log each non-CUDA fallback reason once without changing selection."""
    hint = _non_cuda_hint(preferred)
    if hint is None:
        return
    with _warn_lock:
        if hint in _warned_unsupported:
            return
        _warned_unsupported.add(hint)
    logger.warning(
        "%s is outside the PyTorch device selector's support. Using CPU. "
        "Set DIRECTOR_FORCE_CPU=1 to silence this at startup.",
        hint,
    )


def reset_warn_cache() -> None:
    """Test hook — clear the one-shot warning cache."""
    with _warn_lock:
        _warned_unsupported.clear()
