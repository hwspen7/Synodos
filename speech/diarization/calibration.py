"""Score calibration (Cosine -> LLR, PLDA) and session-level Adaptive S-Norm.

Decouples embedding-scale constants from speaker state machines by storing
calibration profiles per embedding backend (e.g., camplus, ecapa_tdnn),
converting raw cosine or Adaptive S-Norm scores into duration-attenuated
log-likelihood ratios (LLRs). Pure Python + NumPy.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np


def l2_normalize(vector: Any) -> np.ndarray | None:
    """Validate and unit-normalize a 1D speaker embedding."""
    if vector is None:
        return None
    try:
        arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError, OverflowError):
        return None
    if arr.size < 2 or not np.isfinite(arr).all():
        return None
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-8:
        return None
    return arr / norm


@dataclass(frozen=True)
class PLDAParameters:
    """Two-covariance diagonalized Gaussian PLDA in whitened embedding space."""

    mean: tuple[float, ...]
    transform: tuple[tuple[float, ...], ...]
    phi: tuple[float, ...]

    def project(self, unit_vec: np.ndarray) -> np.ndarray:
        mu = np.asarray(self.mean, dtype=np.float64)
        proj = np.asarray(self.transform, dtype=np.float64)
        return (unit_vec - mu) @ proj

    def llr(self, u: np.ndarray, v: np.ndarray) -> float:
        """Exact closed-form two-covariance PLDA log-likelihood ratio."""
        phi = np.asarray(self.phi, dtype=np.float64)
        pu = self.project(u)
        pv = self.project(v)
        a = phi + 1.0
        denom_same = np.maximum(a * a - phi * phi, 1e-12)
        c1 = (phi / denom_same) * (pu * pv)
        c2 = -0.5 * (phi * phi / (a * denom_same)) * (pu * pu + pv * pv)
        log_det_term = -0.5 * np.log(denom_same / (a * a))
        return float(np.sum(c1 + c2 + log_det_term))


@dataclass(frozen=True)
class CalibrationProfile:
    """Per-backend calibration parameters mapping acoustic similarity to LLR."""

    embedding_model: str = "camplus"
    slope: float = 12.0
    intercept: float = -5.76
    duration_tau_s: float = 0.85
    min_duration_reliability: float = 0.35
    snorm_enabled: bool = True
    snorm_top_k: int = 24
    snorm_blend: float = 0.50
    min_cohort_size: int = 8
    plda: PLDAParameters | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def duration_reliability(self, duration_s: float) -> float:
        d = max(0.0, float(duration_s))
        if self.duration_tau_s <= 1e-6:
            return 1.0
        frac = 1.0 - math.exp(-d / self.duration_tau_s)
        return self.min_duration_reliability + (1.0 - self.min_duration_reliability) * frac

    def score_to_llr(
        self,
        raw_score: float,
        *,
        duration_s: float = 1.5,
        quality_factor: float = 1.0,
    ) -> float:
        """Map scalar similarity (cosine or S-Norm) to duration-attenuated LLR."""
        if not math.isfinite(raw_score):
            return 0.0
        base_llr = self.slope * float(raw_score) + self.intercept
        rel = self.duration_reliability(duration_s) * max(0.1, min(1.0, float(quality_factor)))
        return float(np.clip(base_llr * rel, -25.0, 25.0))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def save(self, path: str | Path) -> None:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(self.to_dict(), indent=2, sort_keys=True), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationProfile":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        plda_raw = data.get("plda")
        plda = None
        if isinstance(plda_raw, dict):
            plda = PLDAParameters(
                mean=tuple(float(x) for x in plda_raw["mean"]),
                transform=tuple(tuple(float(y) for y in row) for row in plda_raw["transform"]),
                phi=tuple(float(x) for x in plda_raw["phi"]),
            )
        return cls(
            embedding_model=str(data.get("embedding_model", "camplus")),
            slope=float(data["slope"]),
            intercept=float(data["intercept"]),
            duration_tau_s=float(data.get("duration_tau_s", 0.85)),
            min_duration_reliability=float(data.get("min_duration_reliability", 0.35)),
            snorm_enabled=bool(data.get("snorm_enabled", True)),
            snorm_top_k=int(data.get("snorm_top_k", 24)),
            snorm_blend=float(data.get("snorm_blend", 0.50)),
            min_cohort_size=int(data.get("min_cohort_size", 8)),
            plda=plda,
            metadata=dict(data.get("metadata") or {}),
        )


_DEFAULT_PROFILES: dict[str, CalibrationProfile] = {
    "camplus": CalibrationProfile(embedding_model="camplus", slope=12.0, intercept=-5.76),
    "ecapa_tdnn": CalibrationProfile(embedding_model="ecapa_tdnn", slope=11.0, intercept=-5.0),
}


def load_calibration_profile(
    embedding_model: str = "camplus",
    path: str | Path | None = None,
) -> CalibrationProfile:
    """Load a fitted profile JSON when provided, else return per-backend default prior."""
    if path is not None and str(path).strip():
        candidate = Path(path)
        if candidate.is_file():
            loaded = CalibrationProfile.load(candidate)
            if loaded.embedding_model == embedding_model or not embedding_model:
                return loaded
    return _DEFAULT_PROFILES.get(embedding_model, CalibrationProfile(embedding_model=embedding_model))


def load_background_cohort(path: str | Path | None) -> list[np.ndarray]:
    """Load optional background imposter cohort vectors from JSON or .npy."""
    if path is None or not str(path).strip():
        return []
    target = Path(path)
    if not target.is_file():
        return []
    if target.suffix == ".npy":
        raw = np.load(target)
        rows = raw if raw.ndim == 2 else [raw]
    else:
        payload = json.loads(target.read_text(encoding="utf-8"))
        rows = payload.get("vectors", payload) if isinstance(payload, dict) else payload
    out: list[np.ndarray] = []
    for row in rows:
        vec = l2_normalize(row)
        if vec is not None:
            out.append(vec)
    return out


class AdaptiveSessionNormalizer:
    """Adaptive Symmetric Normalization (AS-Norm) to counter room/mic domain shift."""

    def __init__(
        self,
        *,
        top_k: int = 24,
        min_cohort_size: int = 8,
        max_cohort_size: int = 256,
        min_std: float = 0.05,
        background_cohort: Sequence[np.ndarray] | None = None,
    ) -> None:
        self.top_k = max(4, int(top_k))
        self.min_cohort_size = max(4, int(min_cohort_size))
        self.max_cohort_size = max(self.min_cohort_size, int(max_cohort_size))
        self.min_std = max(1e-3, float(min_std))
        self._cohort: list[np.ndarray] = []
        if background_cohort:
            for vec in background_cohort:
                self.add_cohort_vector(vec)

    @property
    def size(self) -> int:
        return len(self._cohort)

    def add_cohort_vector(self, vector: np.ndarray, *, dedup_cosine: float = 0.96) -> bool:
        unit = l2_normalize(vector)
        if unit is None:
            return False
        if self._cohort:
            mat = np.vstack(self._cohort)
            if mat.shape[1] != unit.shape[0]:
                return False
            if float(np.max(mat @ unit)) >= dedup_cosine:
                return False
        self._cohort.append(unit)
        if len(self._cohort) > self.max_cohort_size:
            del self._cohort[0]
        return True

    def _top_k_stats(self, vec: np.ndarray, mat: np.ndarray, *, exclude_self: float = 0.985) -> tuple[float, float] | None:
        sims = mat @ vec
        imposters = sims[sims < exclude_self]
        if imposters.size < self.min_cohort_size:
            return None
        k = min(self.top_k, imposters.size)
        top = np.partition(imposters, imposters.size - k)[-k:] if k < imposters.size else imposters
        return float(np.mean(top)), max(self.min_std, float(np.std(top)))

    def normalize_cosine(self, u: np.ndarray, v: np.ndarray, *, blend: float = 0.5) -> float:
        raw = float(np.clip(np.dot(u, v), -1.0, 1.0))
        if len(self._cohort) < self.min_cohort_size or blend <= 0.0:
            return raw
        mat = np.vstack(self._cohort)
        if mat.shape[1] != u.shape[0]:
            return raw
        stats_u = self._top_k_stats(u, mat)
        stats_v = self._top_k_stats(v, mat)
        if stats_u is None or stats_v is None:
            return raw
        mu_u, sig_u = stats_u
        mu_v, sig_v = stats_v
        z_score = 0.5 * ((raw - mu_u) / sig_u + (raw - mu_v) / sig_v)
        snorm_mapped = math.tanh(0.35 * z_score)
        alpha = max(0.0, min(1.0, float(blend)))
        return float((1.0 - alpha) * raw + alpha * snorm_mapped)


def compute_cllr(llrs: np.ndarray, labels: np.ndarray) -> float:
    """Compute NIST/Bosaris C_llr (lower is better; 1.0 = uninformative)."""
    llrs = np.asarray(llrs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.bool_)
    pos, neg = llrs[labels], llrs[~labels]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    pos_loss = float(np.mean(np.logaddexp(0.0, -pos) / math.log(2.0)))
    neg_loss = float(np.mean(np.logaddexp(0.0, neg) / math.log(2.0)))
    return 0.5 * (pos_loss + neg_loss)


def compute_eer(scores: np.ndarray, labels: np.ndarray) -> float:
    """Compute Equal Error Rate (EER)."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.bool_)
    n_pos = int(np.sum(labels))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(scores)
    sorted_labels = labels[order]
    fnr = np.cumsum(sorted_labels) / n_pos
    fpr = 1.0 - np.cumsum(~sorted_labels) / n_neg
    idx = int(np.argmin(np.abs(fnr - fpr)))
    return float(0.5 * (fnr[idx] + fpr[idx]))


def compute_ece(llrs: np.ndarray, labels: np.ndarray, *, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error under equal priors."""
    llrs = np.asarray(llrs, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    probs = 1.0 / (1.0 + np.exp(-np.clip(llrs, -30.0, 30.0)))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (probs >= lo) & (probs <= hi if hi == 1.0 else probs < hi)
        if np.any(mask):
            ece += float(np.mean(mask)) * abs(float(np.mean(probs[mask])) - float(np.mean(labels[mask])))
    return float(ece)


def fit_logistic_calibration_from_trials(
    trials: Sequence[Mapping[str, Any]],
    *,
    embedding_model: str = "camplus",
    l2_reg: float = 1e-3,
    max_iter: int = 60,
    tol: float = 1e-8,
) -> CalibrationProfile:
    """Fit prior-balanced logistic calibration directly from Synodos trial JSON."""
    scores_list: list[float] = []
    labels_list: list[float] = []
    for row in trials:
        if row.get("embedding_model", embedding_model) != embedding_model:
            continue
        score = row.get("cosine")
        same = row.get("same_person")
        if isinstance(same, bool) and isinstance(score, (int, float)) and math.isfinite(float(score)):
            scores_list.append(float(score))
            labels_list.append(1.0 if same else 0.0)

    if len(scores_list) < 20:
        raise ValueError(f"Need at least 20 valid trials for {embedding_model!r}, got {len(scores_list)}")
    x = np.asarray(scores_list, dtype=np.float64)
    y = np.asarray(labels_list, dtype=np.float64)
    n_pos = float(np.sum(y == 1.0))
    n_neg = float(np.sum(y == 0.0))
    if n_pos < 5 or n_neg < 5:
        raise ValueError("Calibration requires both target and non-target trials (>= 5 each)")

    w = np.where(y == 1.0, 0.5 / n_pos, 0.5 / n_neg)
    X = np.column_stack([x, np.ones_like(x)])
    theta = np.array([10.0, -5.0], dtype=np.float64)
    reg = np.diag([l2_reg, l2_reg * 0.1])

    for _ in range(max_iter):
        logits = np.clip(X @ theta, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-logits))
        grad = X.T @ (w * (p - y)) + reg @ theta
        hess = (X.T * (w * p * (1.0 - p))) @ X + reg
        try:
            step = np.linalg.solve(hess, grad)
        except np.linalg.LinAlgError:
            break
        theta -= step
        if float(np.linalg.norm(step)) < tol:
            break

    slope, intercept = float(theta[0]), float(theta[1])
    if slope <= 0.0:
        raise ValueError("Degenerate calibration fit: non-positive slope")

    llrs = slope * x + intercept
    bool_y = y == 1.0
    return CalibrationProfile(
        embedding_model=embedding_model,
        slope=round(slope, 6),
        intercept=round(intercept, 6),
        metadata={
            "method": "prior_balanced_logistic_irls",
            "n_trials": int(len(x)),
            "n_positive": int(n_pos),
            "n_negative": int(n_neg),
            "dev_cllr": round(compute_cllr(llrs, bool_y), 6),
            "dev_eer": round(compute_eer(x, bool_y), 6),
            "dev_ece": round(compute_ece(llrs, bool_y), 6),
        },
    )


def fit_plda_from_embeddings(
    embeddings: np.ndarray,
    speaker_ids: Sequence[Any],
    *,
    rank: int | None = None,
    shrinkage: float = 0.05,
) -> PLDAParameters:
    """Fit closed-form two-covariance Gaussian PLDA via simultaneous diagonalization."""
    raw = np.asarray(embeddings, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[0] < 6 or raw.shape[1] < 4:
        raise ValueError("PLDA requires [N>=6, D>=4] embeddings")
    if len(speaker_ids) != raw.shape[0]:
        raise ValueError("speaker_ids length must match embeddings")

    norms = np.linalg.norm(raw, axis=1, keepdims=True)
    if np.any(~np.isfinite(norms)) or np.any(norms <= 1e-8):
        raise ValueError("Invalid zero or non-finite embedding in PLDA fit")
    X = raw / norms
    _, d = X.shape
    mean = np.mean(X, axis=0)
    Xc = X - mean

    groups: dict[Any, list[int]] = {}
    for idx, sid in enumerate(speaker_ids):
        groups.setdefault(sid, []).append(idx)
    valid_groups = [idxs for idxs in groups.values() if len(idxs) >= 2]
    if len(valid_groups) < 2:
        raise ValueError("PLDA requires at least 2 speakers with >= 2 embeddings each")

    Sw = np.zeros((d, d), dtype=np.float64)
    Sb = np.zeros((d, d), dtype=np.float64)
    total_w = 0
    for idxs in valid_groups:
        G = Xc[idxs]
        g_mean = np.mean(G, axis=0)
        diff = G - g_mean
        Sw += diff.T @ diff
        Sb += len(idxs) * np.outer(g_mean, g_mean)
        total_w += len(idxs) - 1

    Sw /= max(1, total_w)
    Sb /= max(1, len(valid_groups))
    trace_w = float(np.trace(Sw)) / d
    Sw_reg = (1.0 - shrinkage) * Sw + shrinkage * max(trace_w, 1e-4) * np.eye(d)

    eig_w, vec_w = np.linalg.eigh(Sw_reg)
    eig_w = np.maximum(eig_w, 1e-6)
    whitener = vec_w / np.sqrt(eig_w)[None, :]

    Sb_white = whitener.T @ Sb @ whitener
    Sb_white = 0.5 * (Sb_white + Sb_white.T)
    eig_b, vec_b = np.linalg.eigh(Sb_white)
    order = np.argsort(eig_b)[::-1]
    eig_b = np.maximum(eig_b[order], 0.0)
    vec_b = vec_b[:, order]

    out_rank = d if rank is None else max(2, min(int(rank), d))
    transform = whitener @ vec_b[:, :out_rank]
    phi = eig_b[:out_rank]

    return PLDAParameters(
        mean=tuple(float(v) for v in mean),
        transform=tuple(tuple(float(v) for v in row) for row in transform),
        phi=tuple(float(v) for v in phi),
    )
