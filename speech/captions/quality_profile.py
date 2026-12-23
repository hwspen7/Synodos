"""Opt-in, reversible ASR coverage and probabilistic speaker quality candidates.

This is not an accuracy claim. It changes how verified voice is retained,
decoded, retried, or attributed, so every promotion requires frozen-reference scoring.
"""
from __future__ import annotations

import os


def quality_candidate_enabled() -> bool:
    """Read the process-wide quality candidate once per invocation.

    The default remains the frozen reference path. Explicit opt-in jointly
    enables loss-resistant word handling, gap retries, and buffered voice
    retention in the corresponding processing layers.
    """
    return os.getenv("MEETING_ASR_QUALITY_CANDIDATE", "0").strip().lower() in (
        "1", "true", "yes"
    )


def speaker_candidate_enabled() -> bool:
    """Opt in to short-probe corroboration and experimental reclustering."""
    return os.getenv("MEETING_SPEAKER_QUALITY_CANDIDATE", "0").strip().lower() in (
        "1", "true", "yes"
    )


def probabilistic_speaker_engine_enabled() -> bool:
    """Opt in to the unified Calibrated LLR + Dirichlet VBx-HMM speaker engine.

    Controlled by `MEETING_SPEAKER_ENGINE=probabilistic` (default `legacy`).
    """
    return os.getenv("MEETING_SPEAKER_ENGINE", "legacy").strip().lower() == "probabilistic"


def speaker_calibration_path() -> str:
    """Optional path to a fitted per-backend CalibrationProfile JSON."""
    return os.getenv("MEETING_SPEAKER_CALIBRATION_PATH", "").strip()


def speaker_cohort_path() -> str:
    """Optional path to a background imposter cohort (.json or .npy) for Adaptive S-Norm."""
    return os.getenv("MEETING_SPEAKER_COHORT_PATH", "").strip()
