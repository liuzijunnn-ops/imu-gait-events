"""Method registry and shared detection result type."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.floating]


@dataclass(frozen=True)
class DetectionResult:
    """Detected initial-contact (IC) and final-contact (FC) times in seconds."""

    ic_times: Array
    fc_times: Array
    method: str
    info: dict[str, float | int | str] = field(default_factory=dict)


Detector = Callable[[Array, float], DetectionResult]


def detect(acc_xyz: Array, fs: float, method: str) -> DetectionResult:
    """Run a named detector on an (n, 3) accelerometer trial in units of g."""
    from imu_gait_events.gurchiek import detect_gurchiek
    from imu_gait_events.tkeo import detect_tkeo

    methods: dict[str, Detector] = {
        "gurchiek2020": detect_gurchiek,
        "tkeo_lozano2024": detect_tkeo,
    }
    if method not in methods:
        known = ", ".join(sorted(methods))
        raise ValueError(f"Unknown method {method!r}. Choose one of: {known}")
    return methods[method](np.asarray(acc_xyz, dtype=float), float(fs))


METHOD_LABELS = {
    "gurchiek2020": "Gurchiek et al. (2020)",
    "tkeo_lozano2024": "TKEO (Lozano-García et al., 2024)",
}

METHOD_ORDER = ("gurchiek2020", "tkeo_lozano2024")
